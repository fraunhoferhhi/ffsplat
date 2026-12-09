"""`ffsplat eval --test-every` reaches the COLMAP parser that splits off the test views (no GPU, no dataset)."""

import sys
from pathlib import Path

import pytest

from ffsplat.cli import eval as eval_cli
from ffsplat.reports import evaluation

CHAIR_SOG_XT = Path(__file__).parent / "data" / "SyntheticNeRF-Chair-8k"


class _ParserCalled(Exception):
    pass


@pytest.mark.parametrize(("flag", "test_every"), [([], 8), (["--test-every", "30"], 30)])
def test_eval_passes_test_every_to_the_colmap_parser(
    flag: list[str], test_every: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sparse" / "0").mkdir(parents=True)  # what load_dataset takes for a COLMAP dataset

    def fake_parser(data_dir: str, **kwargs: object) -> None:
        raise _ParserCalled(kwargs)

    monkeypatch.setattr(evaluation, "ColmapParser", fake_parser)
    monkeypatch.setattr(
        sys, "argv", ["ffsplat eval", "--dataset-path", str(tmp_path), "--input", str(CHAIR_SOG_XT), *flag]
    )
    with pytest.raises(_ParserCalled) as called:
        eval_cli.main()
    assert called.value.args[0]["test_every"] == test_every


def test_a_blender_dataset_stops_on_another_image_factor(tmp_path: Path) -> None:
    (tmp_path / "transforms_train.json").write_text("{}", encoding="utf-8")  # what load_dataset takes for Blender
    with pytest.raises(ValueError, match="Blender dataset"):
        evaluation.load_dataset(tmp_path, factor=2)


def test_external_compression_reads_its_folders_as_ply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A folder of another method has no format to infer: --external-compression reads its ply."""
    (tmp_path / "sparse" / "0").mkdir(parents=True)
    (tmp_path / "method").mkdir()

    def fake_parser(data_dir: str, **kwargs: object) -> None:
        raise _ParserCalled(kwargs)

    monkeypatch.setattr(evaluation, "ColmapParser", fake_parser)
    args = ["--dataset-path", str(tmp_path), "--input", str(tmp_path / "method"), "--external-compression", "hac"]
    monkeypatch.setattr(sys, "argv", ["ffsplat eval", *args])
    with pytest.raises(_ParserCalled):  # past the format check, at the dataset
        eval_cli.main()
