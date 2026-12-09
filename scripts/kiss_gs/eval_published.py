"""Download the published KISS-GS scenes and evaluate them with `ffsplat eval` under the paper protocol.

    python scripts/kiss_gs/eval_published.py --data-root DATA --output OUT [--dataset P ..] [--scene P ..] [--level P ..]
        [--base-url URL] [--download-only]

The scenes are the release assets of github.com/fraunhoferhhi/KISS-GS: SOG-XT after encoding-aware fine-tuning,
21 scenes at eight primitive budgets each (`scenes.json` lists them, one zip per scene and level). Filters as in
`reproduce.py`: by default the seven paper points; `--level '*'` adds the half-size level (`32k`, Synthetic NeRF
`8k`), which is not in the paper. `--base-url` may also be a local directory or a file:// URL holding `scenes.json`
and the zips. Size = published bytes (image planes + meta.json).

Writes OUT/assets/<name>.zip (checked against the sha256 in scenes.json; name = <Dataset>-<Scene>-<level>),
OUT/scenes/<name>/ (unpacked), OUT/results/<name>.json (evaluated scenes are skipped on a rerun), the tables of the
last `ffsplat eval` per dataset scene in OUT/results/<Dataset>-<Scene>/ and OUT/results.csv, the format of
`reproduce.py`'s results with stage `ft4000`, next to the paper's numbers (paper_metrics.csv) and the differences to
them.
"""

import argparse
import hashlib
import json
import shutil
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import reproduce

BASE_URL = "https://github.com/fraunhoferhhi/KISS-GS/releases/download/scenes-eccv2026"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(base_url: str, name: str, path: Path, sha: str | None = None) -> None:
    """Download base_url/name to path, checked against sha (sha256) before it replaces path.

    base_url may be a URL (also file://) or a local directory.
    """
    url = f"{base_url.rstrip('/')}/{name}" if "://" in base_url else Path(base_url, name).resolve().as_uri()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    print(f"download: {url}", flush=True)
    urllib.request.urlretrieve(url, part)  # noqa: S310
    if sha and sha256(part) != sha:
        raise RuntimeError(f"checksum mismatch: {url}")
    part.replace(path)


def download(base_url: str, name: str, sha: str, out: Path) -> Path:
    """Download and unpack one scene to OUT/scenes/<name>; skipped when the zip is present with the right checksum.

    The zip is unpacked into a temporary folder that is renamed when complete, so an interrupted extraction is redone.
    """
    asset, scene = out / "assets" / f"{name}.zip", out / "scenes" / name
    if not asset.exists() or sha256(asset) != sha:
        fetch(base_url, asset.name, asset, sha)
        shutil.rmtree(scene, ignore_errors=True)  # a changed asset is unpacked and evaluated again
        (out / "results" / f"{name}.json").unlink(missing_ok=True)
    if not scene.exists():
        part = scene.with_name(name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        with zipfile.ZipFile(asset) as z:
            z.extractall(part)  # strips absolute paths and '..' from member names
        (part / name).rename(scene)
        part.rmdir()
    return scene


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True, help="folder that holds the four datasets (reproduce.py)")
    ap.add_argument("--output", type=Path, required=True, help="folder for the downloads, scenes and results")
    ap.add_argument("--dataset", nargs="+", default=["*"], help="dataset name patterns (MipNeRF360, ...); default: all")
    ap.add_argument("--scene", nargs="+", default=["*"], help="scene name patterns (Garden, ...); default: all")
    ap.add_argument("--level", nargs="+", help="budget (256k, max) or paper point (1-7); default: the paper points")
    ap.add_argument("--base-url", default=BASE_URL, help="release download URL, or a local directory with the assets")
    ap.add_argument("--download-only", action="store_true", help="download and unpack the scenes, evaluate none")
    args = ap.parse_args()
    out = args.output.resolve()

    fetch(args.base_url, "scenes.json", out / "scenes.json")
    sha = {(e["dataset"], e["scene"], e["budget"]): e["sha256"] for e in json.loads((out / "scenes.json").read_text())}
    jobs = reproduce.select(args.dataset, args.scene, args.level)
    print(f"{len(jobs)} scenes selected", flush=True)
    todo = defaultdict(dict)  # (dataset, scene) -> {name: unpacked folder}
    for dataset, scene, level in jobs:
        name = f"{dataset}-{scene}-{level.name}"
        folder = download(args.base_url, name, sha[dataset, scene, level.name], out)
        if not (out / "results" / f"{name}.json").exists():
            todo[dataset, scene][name] = folder
    if args.download_only:
        return
    (out / "results").mkdir(exist_ok=True)
    for (dataset, scene), folders in todo.items():  # one ffsplat eval per dataset scene: its images load once
        dataset_dir = reproduce.scene_dir(args.data_root.resolve(), dataset, scene)
        for name, metrics in reproduce.ffsplat_eval(
            dataset_dir,
            reproduce.eval_factor(dataset),
            folders,
            out / "results" / f"{dataset}-{scene}",
            out / "logs" / f"{dataset}-{scene}.log",
        ).items():
            (out / "results" / f"{name}.json").write_text(json.dumps(metrics, indent=1) + "\n")
    rows = []
    for dataset, scene, level in jobs:
        metrics = json.loads((out / "results" / f"{dataset}-{scene}-{level.name}.json").read_text())
        rows.append({"dataset": dataset, "scene": scene, "level": level.name, "paper_point": level.point or "",
                     "alias": level.alias, "stage": "ft4000", **metrics, "seconds": ""})  # fmt: skip
    reproduce.write_results(rows, out / "results.csv")
    compared = [r for r in rows if r["d_psnr"] != ""]
    if compared:
        print("max |difference| per scene: " + ", ".join(
            f"{k} {max(abs(r[f'd_{k}']) for r in compared):g}" for k in ("psnr", "ssim", "lpips")))  # fmt: skip


if __name__ == "__main__":
    main()
