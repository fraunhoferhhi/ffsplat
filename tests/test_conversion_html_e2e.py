"""End-to-end: PLY conversion to SOG-XT and extracted viewer output."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from ffsplat.cli import convert as convert_cli
from ffsplat.html_viewer import ViewerScene, write_html_viewer
from ffsplat.html_viewer_settings import default_viewer_settings_payload

pytestmark = pytest.mark.gpu  # SOG-XT encoding (k-means)


def _convert(source: Path, destination: Path, output_format: str) -> Path:
    cfg = convert_cli._build_parser().parse_args([
        "--input",
        str(source),
        "--input-format",
        "3DGS-INRIA.ply",
        "--output",
        str(destination),
        "--output-format",
        output_format,
        "--device",
        "cpu",
        "--quiet",
    ])
    convert_cli._run(cfg)
    return destination


def _viewer_metadata(archive: Path, destination: Path) -> dict[str, object]:
    write_html_viewer(
        destination=destination, scenes=[ViewerScene("scene", archive, default_viewer_settings_payload())]
    )
    metadata = destination.parent / f"{destination.stem}.sog-xt.assets" / "meta.json"
    return json.loads(metadata.read_text(encoding="utf-8"))


def test_ply_conversion_to_extracted_viewer_end_to_end(tmp_path: Path, chair_ply: Path) -> None:
    archive = _convert(chair_ply, tmp_path / "scene.sog-xt", "SOG-XT")

    destination = tmp_path / "viewer" / "index.html"
    write_html_viewer(
        destination=destination, scenes=[ViewerScene("scene", archive, default_viewer_settings_payload())]
    )

    assets = destination.parent / "index.sog-xt.assets"
    manifest = json.loads((assets / "scene.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    for asset in [manifest["metadata"], *manifest["planes"].values()]:
        assert (assets / asset["url"]).stat().st_size == asset["bytes"]

    meta = json.loads((assets / "meta.json").read_text(encoding="utf-8"))
    assert meta["format"] == "sog-xt"
    assert meta["count"] == 8000
    assert destination.exists()
    assert (destination.parent / "index.js").exists()


def test_container_without_metadata_exports_the_metadata_its_format_would_have_written(
    tmp_path: Path, chair_ply: Path
) -> None:
    """SOG-XT-container-meta-yaml writes no ``meta.json``; its export must match the SOG-XT one."""
    legacy = _convert(chair_ply, tmp_path / "legacy", "SOG-XT-container-meta-yaml")
    current = _convert(chair_ply, tmp_path / "current", "SOG-XT")
    assert not (legacy / "meta.json").exists()
    assert "meta.json" in ZipFile(current).namelist()

    derived = _viewer_metadata(legacy, tmp_path / "legacy-viewer" / "index.html")
    written = _viewer_metadata(current, tmp_path / "current-viewer" / "index.html")

    assert derived["count"] == 8000
    assert derived == written
    assert [Path(name).stem for name in _file_names(derived)] == [
        "active_mask",
        "means_bytes_0",
        "means_bytes_1",
        "opacities",
        "scales",
        "quaternions",
        "f_dc",
        "f_rest_centroids",
        "f_rest_labels",
    ]


def _file_names(metadata: dict[str, object]) -> list[str]:
    return [name for value in metadata.values() if isinstance(value, dict) for name in value.get("files", [])]
