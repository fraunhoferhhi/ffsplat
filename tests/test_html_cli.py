"""Run `ffsplat html` for real on tiny archives and check the files it writes."""

from __future__ import annotations

import json
import shutil
import sys
from typing import Any

import pytest
from test_html_viewer import _archive

from ffsplat.cli import __main__ as root_cli


def _ffsplat_html(monkeypatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["ffsplat", "html", *args])
    root_cli.main()


def _config(document: str, prefix: str, suffix: str) -> Any:
    start = document.index(prefix) + len(prefix)
    return json.loads(document[start : document.index(suffix, start)])


def test_single_scene_is_extracted_next_to_the_archive_by_default(monkeypatch, tmp_path, capsys) -> None:
    archive_path, _ = _archive(tmp_path)

    _ffsplat_html(monkeypatch, "--input", str(archive_path))

    page = tmp_path / "scene.html"
    assert str(page) in capsys.readouterr().out
    assert (tmp_path / "index.js").exists()
    source = _config(page.read_text(encoding="utf-8"), "source: ", ",\n          features:")
    assert source["kind"] == "plane"
    assert (tmp_path / source["manifestUrl"]).exists()


def test_bundled_page_is_one_self_contained_file(monkeypatch, tmp_path, capsys) -> None:
    archive_path, _ = _archive(tmp_path / "input")
    page = tmp_path / "out" / "viewer.html"

    _ffsplat_html(monkeypatch, "--input", str(archive_path), "--output", str(page), "--bundled", "--quiet")

    assert capsys.readouterr().out == ""
    assert sorted(path.name for path in page.parent.iterdir()) == ["viewer.html"]
    source = _config(page.read_text(encoding="utf-8"), "source: ", ",\n          features:")
    assert source["kind"] == "embedded"


def test_multi_scene_export_with_the_project_page_flags(monkeypatch, tmp_path) -> None:
    archive_path, _ = _archive(tmp_path / "input")
    collection = tmp_path / "collection"
    names = ["M/MipNeRF360-Garden", "M/TanksAndTemples-Truck", "S/MipNeRF360-Garden", "S/TanksAndTemples-Truck"]
    for name in names:
        (collection / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_path, collection / f"{name}.sog-xt")
    page = tmp_path / "scenes" / "index.html"

    _ffsplat_html(
        monkeypatch,
        "--multi-scene",
        "--brand",
        "KISS-GS",
        "--no-showcase",
        "--authored-tour-sidecars",
        "--no-loading-indicator",
        "--ui-mode",
        "tour-step",
        "--input",
        str(collection),
        "--output",
        str(page),
        "--scene-order",
        "S/TanksAndTemples-Truck",
        "--dataset-background-lookup",
        "TanksAndTemples=0.4,0.5,0.6",
        "--quiet",
    )

    document = page.read_text(encoding="utf-8")
    scenes = _config(document, "scenes: ", ",\n          source:")
    assert [scene["name"] for scene in scenes] == ["S/TanksAndTemples-Truck", *sorted(set(names) - {names[3]})]
    for scene in scenes:
        assert scene["source"]["kind"] == "plane"
        assert f"/{scene['name']}/" in scene["source"]["manifestUrl"]
        assert (page.parent / scene["source"]["manifestUrl"]).exists()
        background = scene["settings"]["background"]["color"]
        assert background == ([0.4, 0.5, 0.6] if "TanksAndTemples" in scene["name"] else [0.0, 0.0, 0.0])
    assert (page.parent / "index.js").exists()
    assert '"showcase":false' in document
    assert '"loadingIndicator":false' in document
    assert 'branding: {"mark":"KISS-GS"}' in document
    assert 'ui: {"mode":"tour-step"}' in document


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--multi-scene", "--dataset-path", "data"], "--dataset-path-lookup"),
        (["--brand-subtitle", "subtitle"], "need --brand"),
        (["--scene-order", "scene"], "needs --multi-scene"),
    ],
)
def test_options_that_would_be_ignored_stop_the_parse(monkeypatch, tmp_path, capsys, args, message) -> None:
    with pytest.raises(SystemExit):
        _ffsplat_html(monkeypatch, "--input", str(tmp_path), *args)
    assert message in capsys.readouterr().err
