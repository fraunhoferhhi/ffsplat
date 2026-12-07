"""Generate deterministic, portable SOG-XT fixtures for browser tests."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Any

from ffsplat.html_camera_path import prepare_authored_camera_tour
from ffsplat.html_viewer import ViewerScene, write_html_viewer
from ffsplat.html_viewer_settings import default_viewer_settings_payload

_SOURCE = Path("tests/data/SyntheticNeRF-Chair-8k")  # SOG-XT planes + meta.json, see tests/data/README.md


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reuse-archives",
        action="store_true",
        help="Keep archives when they were generated from the current source fixture.",
    )
    return parser.parse_args()


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(_SOURCE.iterdir()):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _convert(destination: Path) -> None:
    """Pack the fixture's planes and meta.json into a stored ZIP, the SOG-XT archive layout `ffsplat convert` writes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED) as archive:
        for path in sorted(_SOURCE.iterdir()):
            archive.writestr(zipfile.ZipInfo(path.name), path.read_bytes())  # fixed 1980 timestamp


def _write_archives(output: Path, source_hash: str) -> tuple[Path, Path]:
    archives = output / "archives"
    primary = archives / "scene-one.sog-xt"
    secondary = archives / "scene-two.sog-xt"
    shutil.rmtree(archives, ignore_errors=True)
    _convert(primary)
    shutil.copyfile(primary, secondary)
    (archives / "fixture.sha256").write_text(source_hash + "\n", encoding="utf-8")
    return primary, secondary


def _archives(output: Path, reuse: bool) -> tuple[Path, Path]:
    archives = output / "archives"
    primary = archives / "scene-one.sog-xt"
    secondary = archives / "scene-two.sog-xt"
    source_hash = _source_hash()
    stamp = archives / "fixture.sha256"
    if reuse and stamp.exists() and stamp.read_text(encoding="utf-8").strip() == source_hash:
        return primary, secondary
    return _write_archives(output, source_hash)


def _replace_page(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)


def _tour_settings() -> dict[str, Any]:
    corners = [[2.0, 1.0, -2.0], [-2.0, 1.0, -2.0], [-2.0, 1.0, 2.0], [2.0, 1.0, 2.0]]
    camera = {
        "fov": 50.0,
        "position": corners[0],
        "target": [0.0, 0.0, 0.0],
    }
    track = {
        "duration": 4.0,
        "loopMode": "loop",
        "views": {
            "position": corners,
            "rotation": [[0.0, 0.0, 0.0, 1.0]] * len(corners),
            "fov": [50.0] * len(corners),
        },
    }
    return {
        "camera": camera,
        "background": {"color": [0.0, 0.0, 0.0]},
        "scene": {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0]},
        "authoredTour": prepare_authored_camera_tour(track, reset_pose=camera),
    }


def _write_pages(output: Path, primary: Path, secondary: Path) -> None:
    def single(name: str, settings: dict[str, Any], *, bundled: bool = False) -> None:
        _replace_page(output / name)
        write_html_viewer(
            destination=output / name / "index.html",
            scenes=[ViewerScene("scene-one", primary, settings)],
            bundled=bundled,
        )

    single("standalone", default_viewer_settings_payload())
    # background-color.spec.ts measures background in the frame's corners, which
    # the upright default framing fills with ground; the unrotated view leaves them open.
    unrotated = {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0]}
    single("white-background", {**default_viewer_settings_payload([1.0, 1.0, 1.0]), "scene": unrotated})
    single("oversized-background", {**default_viewer_settings_payload([255.0, 255.0, 255.0]), "scene": unrotated})
    single("standalone-tour", _tour_settings())
    single("bundled", default_viewer_settings_payload(), bundled=True)
    single("bundled-tour", _tour_settings(), bundled=True)

    multi_scene = output / "multi-scene"
    _replace_page(multi_scene)
    write_html_viewer(
        destination=multi_scene / "index.html",
        # Every real multi-scene page carries camera tours, and scene playback
        # refuses to start without one; a tourless fixture would hide the
        # showcase transport control from the e2e suite.
        scenes=[
            ViewerScene("First scene", primary, _tour_settings()),
            ViewerScene("Second scene", secondary, _tour_settings()),
        ],
        multi_scene=True,
    )

    # Exported the way the KISS-GS project page exports its embedded viewer:
    # size-tiered scene names, the page's chrome flags, and lazy authored tours.
    embed = output / "page-embed"
    _replace_page(embed)
    embed_names = [f"{size}/{scene}" for size in ("S", "M") for scene in ("scene-one", "scene-two")]
    write_html_viewer(
        destination=embed / "index.html",
        scenes=[
            ViewerScene(name, primary if name.endswith("one") else secondary, _tour_settings()) for name in embed_names
        ],
        multi_scene=True,
        features_payload={"showcase": False, "loadingIndicator": False},
        branding_payload={"mark": "KISS-GS"},
        ui_payload={"mode": "tour-step"},
        authored_tour_sidecars=True,
    )

    fixture_root = Path("html_viewer_gpu/e2e")
    for name in ("radix-sort", "image-decode"):
        page = output / name
        _replace_page(page)
        shutil.copyfile(fixture_root / f"{name}.fixture.html", page / "index.html")
        shutil.copyfile(fixture_root / f"{name}.fixture.js", page / "index.js")
        # The bundle these import is the minified one, which is the point: the
        # decode worker is a stringified function, so the fixture is also the
        # check that it survived the minifier.
        shutil.copyfile(Path("html_viewer_gpu/dist/index.js"), page / "viewer.js")


def main() -> None:
    args = _parse_args()
    primary, secondary = _archives(args.output, args.reuse_archives)
    _write_pages(args.output, primary, secondary)


if __name__ == "__main__":
    main()
