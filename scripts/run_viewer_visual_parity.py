"""Compare the browser renderers with gsplat on the committed Chair fixture (tests/data/SyntheticNeRF-Chair-8k)."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchmetrics.functional.image import structural_similarity_index_measure

from ffsplat.cli import convert as convert_cli
from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.containers import load_archive_container
from ffsplat.html_viewer import ViewerScene, write_html_viewer
from ffsplat.reports.evaluation import rasterize_splats
from ffsplat.reports.html_template import build_visual_parity_document

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/data/SyntheticNeRF-Chair-8k"
CAMERAS_PATH = ROOT / "html_viewer_gpu/e2e/visual-parity-cameras.json"
GENERATED = ROOT / "html_viewer_gpu/e2e/.generated/visual-parity"
PSNR_MIN = 27.5
SSIM_MIN = 0.97
BACKEND_PSNR_MIN = 32.0
BACKEND_SSIM_MIN = 0.99


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/visual-parity-chair-8k"))
    return parser.parse_args()


def _load_cameras() -> dict[str, Any]:
    return json.loads(CAMERAS_PATH.read_text(encoding="utf-8"))


def _convert_scene(destination: Path) -> None:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    shutil.rmtree(destination, ignore_errors=True)
    cfg = convert_cli._build_parser().parse_args([
        "--input",
        str(SOURCE),
        "--input-format",
        "SOG-XT",
        "--output",
        str(destination),
        "--output-format",
        "SOG-XT",
        "--device",
        "cuda",
        "--quiet",
    ])
    convert_cli._run(cfg)


def _write_page(archive: Path, camera: dict[str, Any]) -> None:
    shutil.rmtree(GENERATED, ignore_errors=True)
    settings = {
        "camera": {
            "fov": camera["fovDegrees"],
            "position": camera["position"],
            "target": camera["target"],
        },
        "background": {"color": [0.0, 0.0, 0.0]},
        "scene": {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0]},
    }
    write_html_viewer(destination=GENERATED / "index.html", scenes=[ViewerScene("visual-parity", archive, settings)])


def _look_at_gl(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    forward = eye - target
    forward /= np.linalg.norm(forward)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    camera_up = np.cross(forward, right)
    view = np.eye(4)
    view[0, :3] = right
    view[1, :3] = camera_up
    view[2, :3] = forward
    view[:3, 3] = -view[:3, :3] @ eye
    return view


def _render_gsplat(archive: Path, cameras: dict[str, Any], output: Path) -> None:
    gaussians = decode_gaussians(load_archive_container(archive), "SOG-XT", verbose=False)
    device = gaussians.device
    up = np.asarray(cameras["up"], dtype=np.float64)
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    for camera in cameras["cameras"]:
        width = camera["width"]
        height = camera["height"]
        focal = height / (2 * math.tan(math.radians(camera["fovDegrees"]) / 2))
        intrinsics = torch.tensor(
            [[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]],
            dtype=torch.float32,
            device=device,
        )
        view_gl = _look_at_gl(
            np.asarray(camera["position"], dtype=np.float64),
            np.asarray(camera["target"], dtype=np.float64),
            up,
        )
        view_cv = gl_to_cv @ view_gl
        camtoworld = torch.from_numpy(np.linalg.inv(view_cv)).to(dtype=torch.float32, device=device)
        colors, _, _ = rasterize_splats(
            gaussians,
            camtoworld[None],
            intrinsics[None],
            width,
            height,
        )
        pixels = (colors[0, ..., :3].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(pixels).save(output / f"gsplat-{camera['name']}.png")


def _psnr(actual: np.ndarray, expected: np.ndarray) -> float:
    mse = np.mean((actual.astype(np.float64) - expected.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def _ssim(actual: np.ndarray, expected: np.ndarray) -> float:
    actual_tensor = torch.from_numpy(actual.astype(np.float32) / 255).permute(2, 0, 1)[None]
    expected_tensor = torch.from_numpy(expected.astype(np.float32) / 255).permute(2, 0, 1)[None]
    return float(structural_similarity_index_measure(actual_tensor, expected_tensor, data_range=1.0))


def _compare(cameras: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    rows = []
    for camera in cameras["cameras"]:
        expected = np.asarray(Image.open(output / f"gsplat-{camera['name']}.png").convert("RGB"))
        browser_images = {}
        for backend in ("webgpu", "webgl2"):
            image_path = output / f"{backend}-{camera['name']}.png"
            actual = np.asarray(Image.open(image_path).convert("RGB"))
            browser_images[backend] = actual
            psnr = _psnr(actual, expected)
            ssim = _ssim(actual, expected)
            passed = psnr >= PSNR_MIN and ssim >= SSIM_MIN
            rows.append({
                "camera": camera["name"],
                "backend": backend,
                "reference": "gsplat",
                "psnr": psnr,
                "ssim": ssim,
                "meanChannel": float(actual.mean()),
                "nonBlackPixels": int(np.any(actual != 0, axis=2).sum()),
                "passed": passed,
            })
            difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
            Image.fromarray(np.minimum(difference * 4, 255).astype(np.uint8)).save(
                output / f"diff-{backend}-{camera['name']}.png"
            )
        webgpu = browser_images["webgpu"]
        webgl2 = browser_images["webgl2"]
        psnr = _psnr(webgpu, webgl2)
        ssim = _ssim(webgpu, webgl2)
        rows.append({
            "camera": camera["name"],
            "backend": "webgpu",
            "reference": "webgl2",
            "psnr": psnr,
            "ssim": ssim,
            "meanChannel": float(webgpu.mean()),
            "nonBlackPixels": int(np.any(webgpu != 0, axis=2).sum()),
            "passed": psnr >= BACKEND_PSNR_MIN and ssim >= BACKEND_SSIM_MIN,
        })
    return rows


def _write_report(report: dict[str, Any], cameras: dict[str, Any], output: Path) -> None:
    cards = []
    for camera in cameras["cameras"]:
        name = camera["name"]
        cards.append({
            "name": name,
            "width": camera["width"],
            "height": camera["height"],
            "webgpu": f"webgpu-{name}.png",
            "overlays": [
                {"variant": "gsplat", "label": "gsplat", "path": f"gsplat-{name}.png"},
                {"variant": "webgl2", "label": "WebGL2", "path": f"webgl2-{name}.png"},
                {
                    "variant": "diff_webgpu",
                    "label": "4x diff: WebGPU vs gsplat",
                    "path": f"diff-webgpu-{name}.png",
                },
                {
                    "variant": "diff_webgl2",
                    "label": "4x diff: WebGL2 vs gsplat",
                    "path": f"diff-webgl2-{name}.png",
                },
            ],
            "metrics": [row for row in report["rows"] if row["camera"] == name],
        })
    document = build_visual_parity_document({
        "scene": report["scene"],
        "generated_at": report["generatedAt"],
        "thresholds": report["thresholds"],
        "all_passed": all(row["passed"] for row in report["rows"]),
        "cards": cards,
    })
    (output / "index.html").write_text(document, encoding="utf-8")


def main() -> None:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for visual parity acceptance")
    args.output.mkdir(parents=True, exist_ok=True)
    cameras = _load_cameras()
    archive = args.output / "scene.sog-xt"
    _convert_scene(archive)
    _write_page(archive, cameras["cameras"][0])
    _render_gsplat(archive, cameras, args.output)
    node = shutil.which("node") or "/usr/bin/node"
    subprocess.run(  # noqa: S603
        [
            node,
            str(ROOT / "html_viewer_gpu/e2e/visual-parity.mjs"),
            str(CAMERAS_PATH),
            str(args.output),
        ],
        cwd=ROOT,
        check=True,
    )
    rows = _compare(cameras, args.output)
    report = {
        "generatedAt": datetime.now(UTC).isoformat(),
        "scene": cameras["scene"],
        "thresholds": {
            "gsplat": {"psnr": PSNR_MIN, "ssim": SSIM_MIN},
            "backend": {"psnr": BACKEND_PSNR_MIN, "ssim": BACKEND_SSIM_MIN},
        },
        "rows": rows,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_report(report, cameras, args.output)
    for row in rows:
        status = "PASS" if row["passed"] else "FAIL"
        print(
            f"{row['camera']:20} {row['backend']:6} vs {row['reference']:6} "
            f"PSNR {row['psnr']:6.2f} SSIM {row['ssim']:.4f} {status}"
        )
    print(f"Artifacts: {args.output}")
    if not all(row["passed"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
