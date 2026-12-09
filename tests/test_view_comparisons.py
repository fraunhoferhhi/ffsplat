"""Scene options, view selection and crops of scripts/kiss_gs/view_comparisons.py (CPU, tiny images)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kiss_gs"))
import view_comparisons as vc_cli  # ty: ignore[unresolved-import]


def test_parse_source_specs_preserves_mixed_source_order(tmp_path: Path) -> None:
    inria = tmp_path / "scene.ply"
    inria.write_text("", encoding="utf-8")
    renders = tmp_path / "renders"
    renders.mkdir()

    specs = vc_cli._parse_source_specs(
        [
            "--input",
            str(inria),
            "--label",
            "INRIA 40k",
            "--group",
            "INRIA 40k",
            "--rendered-input",
            str(renders),
            "--label",
            "lowrate",
            "--group",
            "HAC++",
            "--size-bytes",
            "1234",
            "--input",
            str(inria),
            "--label",
            "POPSpa",
            "--group",
            "Ours",
        ],
        verbose=False,
        quiet=True,
    )

    assert [spec.kind for spec in specs] == ["renderable", "rendered", "renderable"]
    assert [spec.label for spec in specs] == ["INRIA 40k", "lowrate", "POPSpa"]
    assert specs[0].input_format == "3DGS-INRIA.ply"
    assert specs[1].size_bytes == 1234


def test_parse_source_specs_requires_labels_for_all_sources(tmp_path: Path) -> None:
    inria = tmp_path / "scene.ply"
    inria.write_text("", encoding="utf-8")
    renders = tmp_path / "renders"
    renders.mkdir()

    with pytest.raises(ValueError, match="every source must specify --label"):
        vc_cli._parse_source_specs(
            [
                "--input",
                str(inria),
                "--label",
                "INRIA 40k",
                "--rendered-input",
                str(renders),
            ],
            verbose=False,
            quiet=True,
        )


def test_select_eval_views_overrides_dataset_indices() -> None:
    dataset = SimpleNamespace(
        parser=SimpleNamespace(test_indices=np.array([10, 20, 30, 40])),
        indices=np.array([], dtype=int),
    )

    selected = vc_cli._select_eval_views(dataset, [1, 3])

    assert selected == [1, 3]
    assert dataset.indices.tolist() == [20, 40]


def test_save_display_assets_writes_display_sized_assets_and_records_crop_boxes(tmp_path: Path) -> None:
    image_path = tmp_path / "source.png"
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    image[..., 0] = 255
    from PIL import Image

    Image.fromarray(image).save(image_path)

    assets = vc_cli._save_display_assets(
        source_image=image_path,
        output_dir=tmp_path / "assets",
        display_longest_side=8,
        crop_width=4,
        offset_x=3,
        offset_y=1,
    )

    assert Path(assets.full_relpath).name == "full.jpg"
    assert assets.zoom_relpaths.keys() == {4, 8, 12}
    assert assets.crop_boxes[4] == (4, 2, 6, 3)
    assert assets.crop_boxes[8] == (4, 2, 5, 3)
    with Image.open(assets.full_relpath) as full_image:
        assert full_image.size == (8, 5)
    with Image.open(assets.zoom_relpaths[4]) as crop_image:
        assert crop_image.size == (8, 4)


def test_help_shows_how_to_pass_the_scenes() -> None:
    help_text = vc_cli._build_parser().format_help()
    for option in ("--input", "--rendered-input", "--input-format", "--label", "--group", "--size-bytes"):
        assert f"  {option} " in help_text
