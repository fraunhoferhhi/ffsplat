"""Render test views and zoomed crops of several scenes for the paper's LaTeX figures: a .tex fragment and a manifest.

    python scripts/kiss_gs/view_comparisons.py --dataset-path DIR --output DIR --display-longest-side PX
        --crop-width PX --offset-x X --offset-y Y (--input PATH | --rendered-input DIR) [scene options] ...

A row label that starts with a method name of the paper (HAC++, POPSpa, INRIA) is set on two lines. `--help` lists
the scene options and gives an example.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ffsplat.cli.dataset_args import add_dataset_args
from ffsplat.cli.eval import get_directory_size
from ffsplat.cli.input_format_infer import resolve_input_format
from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.datasets.dataset import Dataset
from ffsplat.reports.evaluation import (
    EvaluationConfig,
    EvaluationRun,
    ViewSample,
    evaluate_gaussians,
    evaluate_rendered_images,
    load_dataset,
)
from ffsplat.utils.device import default_device

ZOOM_LEVELS = (1, 4, 8, 12)
DISPLAY_JPEG_QUALITY = 85


@dataclass(slots=True)
class PendingSource:
    kind: str
    path: Path
    input_format: str | None = None
    label: str | None = None
    group: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class SourceSpec:
    kind: str
    path: Path
    input_format: str | None
    label: str
    group: str | None
    size_bytes: int | None


@dataclass(frozen=True, slots=True)
class SourceResult:
    spec: SourceSpec
    size_bytes: int
    run: EvaluationRun
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DisplayAssets:
    full_relpath: str
    zoom_relpaths: dict[int, str]
    crop_boxes: dict[int, tuple[int, int, int, int]]


def _sanitize_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._") or "item"


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _latex_label(text: str) -> str:
    return " ".join(_latex_escape(token).replace("-", r"\mbox{-}") for token in text.split())


def _split_display_label(text: str) -> tuple[str, str]:
    if text == "Ground truth":
        return text, ""
    if text.startswith("HAC++ "):
        return "HAC++", text.removeprefix("HAC++ ").strip()
    if text.startswith("POPSpa + "):
        return "POPSpa", "+ " + text.removeprefix("POPSpa + ").strip()
    if text == "POPSpa":
        return "POPSpa", ""
    if text.startswith("INRIA "):
        return "INRIA", text.removeprefix("INRIA ").strip()
    return text, ""


def _format_metric_value(*, metrics: dict[str, float], size_bytes: int) -> dict[str, str]:
    size_mb = size_bytes / 1_000_000.0
    psnr = metrics.get("psnr", float("nan"))
    lpips = metrics.get("lpips", float("nan"))
    return {
        "PSNR": f"{psnr:.4f}",
        "LPIPS": f"{lpips:.5f}",
        "Size [MB]": f"{size_mb:.3f}",
    }


def _parse_eval_img_indices(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    indices: list[int] = []
    for chunk in raw.split(","):
        value = chunk.strip()
        if not value:
            continue
        parsed = int(value)
        if parsed < 0:
            raise ValueError("--eval-img-indices must contain non-negative integers.")
        indices.append(parsed)
    if not indices:
        raise ValueError("--eval-img-indices did not contain any usable integers.")
    return indices


_SCENES_HELP = """\
scenes, one block per row of the figure, in order; the options after --input or --rendered-input belong to it:
  --input PATH           a scene to render (3DGS-INRIA.ply, SOG-XT or smurfx)
  --rendered-input DIR   a folder of .png renders of the test views, one per view in name order, from another method
  --input-format FORMAT  format of the --input before it; inferred when omitted
  --label TEXT           row name (default: the file or folder name); give it for every scene or for none
  --group TEXT           group name, written to the manifest; give it for every scene or for none
  --size-bytes N         size shown in the row (default: the size of the file or folder)

example:
  python scripts/kiss_gs/view_comparisons.py --dataset-path tandt/truck --output figures \\
      --display-longest-side 800 --crop-width 200 --offset-x 400 --offset-y 300 \\
      --input compact/ply/point_cloud_10000.ply --label "INRIA 10k" \\
      --input ft/scene.sog-xt --label "SOG-XT"
"""


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate grouped LaTeX view-comparison fragments.",
        usage=(
            "%(prog)s --dataset-path DIR --output DIR --display-longest-side PX --crop-width PX --offset-x X "
            "--offset-y Y [options] (--input PATH | --rendered-input DIR) [scene options] ..."
        ),
        epilog=_SCENES_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_dataset_args(parser)
    parser.add_argument(
        "--eval-img-indices",
        type=str,
        default=None,
        help="Comma-separated 0-based indices into the eval split. Defaults to all eval views.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Output directory for assets, manifest, and .tex.")
    parser.add_argument(
        "--display-longest-side",
        type=int,
        required=True,
        help="Longest-side target in pixels for display-only appendix assets.",
    )
    parser.add_argument("--crop-width", type=int, required=True, help="Crop width in original render pixels.")
    parser.add_argument("--offset-x", type=int, required=True, help="Crop top-left x coordinate.")
    parser.add_argument("--offset-y", type=int, required=True, help="Crop top-left y coordinate.")
    parser.add_argument("--scene-label", type=str, default=None, help="Optional scene label used for output naming.")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help=(
            "Device, e.g. cuda:1 (default: cuda if torch finds a GPU, else cpu). Scenes given with --input are "
            "rendered with gsplat, which needs a GPU; --rendered-input is only measured and works on the CPU too."
        ),
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars during dataset loading.")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help=(
            "Hide the dataset reader's messages, the warnings about --rendered-input images and the path of the "
            "written fragment."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logs.")
    return parser


def _parse_source_specs(
    tokens: list[str],
    *,
    verbose: bool,
    quiet: bool,
) -> list[SourceSpec]:
    sources: list[PendingSource] = []
    current: PendingSource | None = None
    index = 0

    def finalize() -> None:
        nonlocal current
        if current is None:
            return
        sources.append(current)
        current = None

    while index < len(tokens):
        arg = tokens[index]
        if arg in {
            "--input",
            "--rendered-input",
            "--input-format",
            "--label",
            "--group",
            "--size-bytes",
        } and index + 1 >= len(tokens):
            raise ValueError(f"Missing value after {arg}.")

        if arg == "--input":
            finalize()
            current = PendingSource(kind="renderable", path=Path(tokens[index + 1]))
            index += 2
            continue
        if arg == "--rendered-input":
            finalize()
            current = PendingSource(kind="rendered", path=Path(tokens[index + 1]))
            index += 2
            continue
        if current is None:
            raise ValueError(f"Unexpected source option {arg} before any --input/--rendered-input.")
        if arg == "--input-format":
            if current.kind != "renderable":
                raise ValueError("--input-format only applies to --input sources.")
            current.input_format = tokens[index + 1]
            index += 2
            continue
        if arg == "--label":
            current.label = tokens[index + 1]
            index += 2
            continue
        if arg == "--group":
            current.group = tokens[index + 1]
            index += 2
            continue
        if arg == "--size-bytes":
            current.size_bytes = int(tokens[index + 1])
            index += 2
            continue
        raise ValueError(f"Unknown source argument: {arg}")

    finalize()
    if not sources:
        raise ValueError("At least one source must be provided via --input or --rendered-input.")

    any_labels = any(source.label is not None for source in sources)
    if any_labels and any(source.label is None for source in sources):
        raise ValueError("If any source specifies --label, every source must specify --label.")

    any_groups = any(source.group is not None for source in sources)
    if any_groups and any(source.group is None for source in sources):
        raise ValueError("If any source specifies --group, every source must specify --group.")

    resolved: list[SourceSpec] = []
    seen_labels: set[str] = set()
    for source in sources:
        label = source.label
        if label is None:
            label = source.path.stem if source.path.suffix else source.path.name
        if label in seen_labels:
            raise ValueError(f"Duplicate source label: {label}")
        seen_labels.add(label)

        input_format = source.input_format
        if source.kind == "renderable":
            input_format = resolve_input_format(
                input_path=source.path,
                input_format=input_format,
                verbose=verbose,
                quiet=quiet,
            )
            if input_format is None:
                raise ValueError(
                    f"--input-format is required when it cannot be inferred for renderable source {source.path}."
                )

        resolved.append(
            SourceSpec(
                kind=source.kind,
                path=source.path,
                input_format=input_format,
                label=label,
                group=source.group,
                size_bytes=source.size_bytes,
            )
        )
    return resolved


def _select_eval_views(dataset: Dataset, requested_indices: list[int] | None) -> list[int]:
    eval_indices = np.array(dataset.parser.test_indices, copy=True)
    if requested_indices is None:
        dataset.indices = eval_indices
        return list(range(len(eval_indices)))
    if any(index >= len(eval_indices) for index in requested_indices):
        raise ValueError(
            f"Requested eval image index out of range. Eval split has {len(eval_indices)} images, "
            f"received {requested_indices}."
        )
    dataset.indices = eval_indices[np.array(requested_indices, dtype=int)]
    return requested_indices


def _build_ground_truth_samples(dataset: Dataset) -> list[ViewSample]:
    samples: list[ViewSample] = []
    for i, dataset_index in enumerate(dataset.indices):
        dataset_path = Path(dataset.parser.image_paths[int(dataset_index)])
        samples.append(
            ViewSample(
                index=i,
                name=dataset_path.stem,
                dataset_path=dataset_path,
                metrics={},
                render_path=dataset_path,
                elapsed_seconds=0.0,
            )
        )
    return samples


def _zoom_crop_width(*, image_width: int, zoom: int) -> int:
    if zoom <= 1:
        return image_width
    return max(1, round(image_width / float(zoom)))


def _crop_box_from_center(
    *,
    image_width: int,
    image_height: int,
    crop_width: int,
    center_x: float,
    center_y: float,
) -> tuple[int, int, int, int]:
    crop_w = max(1, min(crop_width, image_width))
    crop_h = max(1, min(image_height, round(crop_w * image_height / float(image_width))))
    x0 = max(0, min(round(center_x - crop_w / 2.0), image_width - crop_w))
    y0 = max(0, min(round(center_y - crop_h / 2.0), image_height - crop_h))
    return x0, y0, x0 + crop_w, y0 + crop_h


def _resize_to_longest_side(image: Image.Image, *, longest_side: int, upsample: bool, resample: int) -> Image.Image:
    width, height = image.size
    current_longest = max(width, height)
    if current_longest == longest_side:
        return image.copy()
    if current_longest < longest_side and not upsample:
        return image.copy()
    scale = longest_side / float(current_longest)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return image.resize((new_width, new_height), resample=resample)


def _save_jpeg(image: Image.Image, path: Path) -> None:
    image.save(
        path,
        format="JPEG",
        quality=DISPLAY_JPEG_QUALITY,
        optimize=True,
        progressive=True,
    )


def _save_png_with_oxipng(image: Image.Image, path: Path) -> None:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    path.write_bytes(buffer.getvalue())


def _save_display_assets(
    *,
    source_image: Path,
    output_dir: Path,
    display_longest_side: int,
    crop_width: int,
    offset_x: int,
    offset_y: int,
) -> DisplayAssets:
    output_dir.mkdir(parents=True, exist_ok=True)
    legacy_source = output_dir / "source.png"
    if legacy_source.exists():
        legacy_source.unlink()
    with Image.open(source_image) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        center_x = offset_x + min(crop_width, width) / 2.0
        center_y = offset_y + min(round(crop_width * height / float(width)), height) / 2.0
        crop_boxes: dict[int, tuple[int, int, int, int]] = {}
        zoom_relpaths: dict[int, str] = {}

        full_image = _resize_to_longest_side(
            rgb,
            longest_side=display_longest_side,
            upsample=False,
            resample=Image.Resampling.BICUBIC,
        )
        full_path = output_dir / "full.jpg"
        _save_jpeg(full_image, full_path)

        for zoom in ZOOM_LEVELS:
            if zoom == 1:
                continue
            zoom_crop_width = _zoom_crop_width(image_width=width, zoom=zoom)
            crop_box = _crop_box_from_center(
                image_width=width,
                image_height=height,
                crop_width=zoom_crop_width,
                center_x=center_x,
                center_y=center_y,
            )
            crop_boxes[zoom] = crop_box
            crop_image = rgb.crop(crop_box)
            upsample_crop = max(crop_image.size) < display_longest_side
            crop_resample = Image.Resampling.NEAREST if upsample_crop else Image.Resampling.BICUBIC
            crop_display = _resize_to_longest_side(
                crop_image,
                longest_side=display_longest_side,
                upsample=True,
                resample=crop_resample,
            )
            crop_path = output_dir / f"zoom_{zoom}x.png"
            _save_png_with_oxipng(crop_display, crop_path)
            zoom_relpaths[zoom] = crop_path.as_posix()

    return DisplayAssets(
        full_relpath=full_path.as_posix(),
        zoom_relpaths=zoom_relpaths,
        crop_boxes=crop_boxes,
    )


def _resolve_input_size_bytes(spec: SourceSpec) -> int:
    if spec.size_bytes is not None:
        return int(spec.size_bytes)
    return int(get_directory_size(spec.path, container=None))


def _evaluate_renderable_source(
    *,
    spec: SourceSpec,
    dataset: Dataset,
    output_dir: Path,
    device: str,
    quiet: bool,
    verbose: bool,
) -> SourceResult:
    gaussians = decode_gaussians(
        path=spec.path,
        input_format=str(spec.input_format),
        verbose=verbose and not quiet,
    ).to(device)

    run = evaluate_gaussians(
        gaussians=gaussians,
        dataset=dataset,
        config=EvaluationConfig(
            device=device,
            compute_lpips=True,
            compute_dreamsim=False,
            save_images=True,
            image_dir=output_dir,
            image_name_prefix=f"{_sanitize_name(spec.label)}_",
            image_layout="render",
            quiet=quiet,
        ),
    )
    return SourceResult(
        spec=spec,
        size_bytes=_resolve_input_size_bytes(spec),
        run=run,
        warnings=(),
    )


def _evaluate_rendered_source(
    *,
    spec: SourceSpec,
    dataset: Dataset,
    selected_eval_indices: list[int],
    output_dir: Path,
    device: str,
    quiet: bool,
) -> SourceResult:
    image_paths = sorted(path for path in spec.path.iterdir() if path.is_file() and path.suffix.lower() == ".png")
    if any(index >= len(image_paths) for index in selected_eval_indices):
        raise ValueError(
            f"Rendered input {spec.path} has {len(image_paths)} .png files, "
            f"which does not cover requested eval indices {selected_eval_indices}."
        )
    selected_image_paths = [image_paths[index] for index in selected_eval_indices]
    expected = len(dataset)
    if len(selected_image_paths) != expected:
        raise ValueError(
            f"Rendered input selection for {spec.path} produced {len(selected_image_paths)} files, "
            f"but {expected} selected eval views are required."
        )
    warnings: list[str] = []
    run = evaluate_rendered_images(
        image_paths=selected_image_paths,
        dataset=dataset,
        config=EvaluationConfig(
            device=device,
            compute_lpips=True,
            compute_dreamsim=False,
            save_images=True,
            image_dir=output_dir,
            image_name_prefix=f"{_sanitize_name(spec.label)}_",
            image_layout="render",
            quiet=quiet,
            strict_image_size=True,
        ),
        warnings=warnings,
    )
    size_bytes = (
        int(spec.size_bytes) if spec.size_bytes is not None else int(get_directory_size(spec.path, container=None))
    )
    return SourceResult(
        spec=spec,
        size_bytes=size_bytes,
        run=run,
        warnings=tuple(warnings),
    )


def _metric_rows_latex(*, metrics: dict[str, float] | None, size_bytes: int | None) -> tuple[str, str, str]:
    if metrics is None or size_bytes is None:
        return "", "", ""
    formatted = _format_metric_value(metrics=metrics, size_bytes=size_bytes)
    return (
        rf"PSNR {formatted['PSNR']}",
        rf"LPIPS {formatted['LPIPS']}",
        rf"Size {formatted['Size [MB]']} MB",
    )


def _image_cell_latex(*, asset: DisplayAssets, zoom: int) -> str:
    if zoom == 1:
        return rf"\includegraphics[width=\linewidth]{{{asset.full_relpath}}}"
    return rf"\includegraphics[width=\linewidth]{{{asset.zoom_relpaths[zoom]}}}"


def _build_view_block_latex(
    *,
    scene_label: str,
    eval_view_index: int,
    view_index: int,
    view_name: str,
    ground_truth_assets: DisplayAssets,
    results: list[SourceResult],
    assets_by_label: dict[tuple[str, int], DisplayAssets],
) -> str:
    first_column_width = "2.6cm"
    second_column_width = "2.8cm"
    lines = [
        rf"\subsection*{{{_latex_escape(scene_label)} - eval view {eval_view_index} ({_latex_escape(view_name)})}}",
        r"\centering",
        r"\begin{tblr}{",
        r"width=\linewidth,",
        r"rows = {valign=t},",
        r"rowsep = 5pt,",
        r"colsep = 4pt,",
        r"stretch = 0,",
        r"vspan = even,",
        rf"colspec = {{Q[l,wd={first_column_width}] Q[l,wd={second_column_width}] X[c] X[c] X[c] X[c]}},",
        r"row{1} = {font=\bfseries,abovesep=2pt,belowsep=3pt},",
        r"}",
        r"\hline[1pt]",
        r"Method & Metrics & 1x & 4x & 8x & 12x \\",
        r"\hline[0.8pt]",
        _latex_label("Ground truth")
        + " & "
        + " & "
        + " & ".join(
            rf"\SetCell[r=3]{{c,m}} {_image_cell_latex(asset=ground_truth_assets, zoom=zoom)}" for zoom in ZOOM_LEVELS
        )
        + r" \\",
        r" &  &  &  &  &  \\",
        r" &  &  &  &  &  \\",
        r"\hline[0.6pt]",
    ]

    for result in results:
        label_main, label_sub = _split_display_label(result.spec.label)
        metric_rows = _metric_rows_latex(
            metrics=result.run.per_view[view_index].metrics,
            size_bytes=result.size_bytes,
        )
        asset = assets_by_label[(result.spec.label, view_index)]
        image_cells = " & ".join(
            rf"\SetCell[r=3]{{c,m}} {_image_cell_latex(asset=asset, zoom=zoom)}" for zoom in ZOOM_LEVELS
        )
        lines.extend([
            rf"{_latex_label(label_main)} & {metric_rows[0]} & {image_cells} \\",
            rf"{_latex_label(label_sub)} & {metric_rows[1]} &  &  &  &  \\",
            rf" & {metric_rows[2]} &  &  &  &  \\",
            r"\hline[0.6pt]",
        ])

    lines[-1] = r"\hline[1pt]"
    lines.extend([r"\end{tblr}", r"\clearpage", ""])
    return "\n".join(lines)


def _write_manifest(
    *,
    path: Path,
    scene_label: str,
    dataset_path: Path,
    eval_img_indices: list[int],
    results: list[SourceResult],
) -> None:
    payload: dict[str, Any] = {
        "scene_label": scene_label,
        "dataset_path": str(dataset_path),
        "eval_img_indices": eval_img_indices,
        "sources": [
            {
                "kind": result.spec.kind,
                "path": str(result.spec.path),
                "input_format": result.spec.input_format,
                "label": result.spec.label,
                "group": result.spec.group,
                "size_bytes": result.size_bytes,
                "mean_metrics": result.run.mean_metrics,
                "warnings": list(result.warnings),
            }
            for result in results
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run(cfg: argparse.Namespace, source_specs: list[SourceSpec]) -> Path:
    requested_eval_indices = _parse_eval_img_indices(cfg.eval_img_indices)
    dataset = load_dataset(
        cfg.dataset_path,
        quiet=cfg.quiet,
        factor=cfg.eval_data_factor,
        test_every=cfg.test_every,
        disable_progress=cfg.no_progress,
    )
    selected_eval_indices = _select_eval_views(dataset, requested_eval_indices)

    scene_label = cfg.scene_label or cfg.dataset_path.name
    safe_scene = _sanitize_name(scene_label)
    output_root = cfg.output
    output_root.mkdir(parents=True, exist_ok=True)

    raw_root = output_root / "raw" / safe_scene
    assets_root = output_root / "assets" / safe_scene
    manifest_path = output_root / f"{safe_scene}.manifest.json"
    fragment_path = output_root / f"{safe_scene}.tex"

    results: list[SourceResult] = []
    for spec in source_specs:
        source_dir = raw_root / _sanitize_name(spec.label)
        if spec.kind == "renderable":
            result = _evaluate_renderable_source(
                spec=spec,
                dataset=dataset,
                output_dir=source_dir,
                device=cfg.device,
                quiet=cfg.quiet,
                verbose=cfg.verbose,
            )
        else:
            result = _evaluate_rendered_source(
                spec=spec,
                dataset=dataset,
                selected_eval_indices=selected_eval_indices,
                output_dir=source_dir,
                device=cfg.device,
                quiet=cfg.quiet,
            )
        results.append(result)
        if result.warnings and not cfg.quiet:
            for warning in result.warnings:
                print(f"Warning: {warning}", file=sys.stderr)

    ground_truth_samples = _build_ground_truth_samples(dataset)
    assets_by_label: dict[tuple[str, int], DisplayAssets] = {}
    ground_truth_assets: dict[int, DisplayAssets] = {}
    for view_index, sample in enumerate(ground_truth_samples):
        if sample.dataset_path is None:
            raise ValueError(f"Ground-truth dataset path missing for selected view index {view_index}.")
        gt_assets = _save_display_assets(
            source_image=sample.dataset_path,
            output_dir=assets_root / f"view_{view_index:04d}" / "ground_truth",
            display_longest_side=cfg.display_longest_side,
            crop_width=cfg.crop_width,
            offset_x=cfg.offset_x,
            offset_y=cfg.offset_y,
        )
        ground_truth_assets[view_index] = DisplayAssets(
            full_relpath=gt_assets.full_relpath.replace(str(output_root) + "/", ""),
            zoom_relpaths={
                zoom: path.replace(str(output_root) + "/", "") for zoom, path in gt_assets.zoom_relpaths.items()
            },
            crop_boxes=gt_assets.crop_boxes,
        )

    for result in results:
        for view_index, sample in enumerate(result.run.per_view):
            if sample.render_path is None:
                raise ValueError(f"Source {result.spec.label} did not produce a render for view index {view_index}.")
            display_assets = _save_display_assets(
                source_image=Path(sample.render_path),
                output_dir=assets_root / f"view_{view_index:04d}" / _sanitize_name(result.spec.label),
                display_longest_side=cfg.display_longest_side,
                crop_width=cfg.crop_width,
                offset_x=cfg.offset_x,
                offset_y=cfg.offset_y,
            )
            assets_by_label[(result.spec.label, view_index)] = DisplayAssets(
                full_relpath=display_assets.full_relpath.replace(str(output_root) + "/", ""),
                zoom_relpaths={
                    zoom: path.replace(str(output_root) + "/", "")
                    for zoom, path in display_assets.zoom_relpaths.items()
                },
                crop_boxes=display_assets.crop_boxes,
            )

    blocks: list[str] = []
    for view_index, sample in enumerate(ground_truth_samples):
        blocks.append(
            _build_view_block_latex(
                scene_label=scene_label,
                eval_view_index=selected_eval_indices[view_index],
                view_index=view_index,
                view_name=sample.name,
                ground_truth_assets=ground_truth_assets[view_index],
                results=results,
                assets_by_label=assets_by_label,
            )
        )
    fragment_path.write_text("\n".join(blocks), encoding="utf-8")

    _write_manifest(
        path=manifest_path,
        scene_label=scene_label,
        dataset_path=cfg.dataset_path,
        eval_img_indices=selected_eval_indices,
        results=results,
    )
    return fragment_path


def main() -> None:
    parser = _build_parser()
    cfg, remaining = parser.parse_known_args()
    try:
        source_specs = _parse_source_specs(remaining, verbose=cfg.verbose, quiet=cfg.quiet)
        fragment_path = run(cfg, source_specs)
    except ValueError as exc:
        parser.error(str(exc))
        raise AssertionError("parser.error should exit") from exc

    if not cfg.quiet:
        print(f"Wrote LaTeX fragment: {fragment_path}")


if __name__ == "__main__":
    main()
