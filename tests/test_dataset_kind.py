"""Training and evaluation classify a dataset folder alike and stop with the same messages (CPU, empty folders)."""

from pathlib import Path

import pytest

from ffsplat.compaction.compact import CompactConfig, CompactTrainer
from ffsplat.reports import evaluation


def compact(dataset: Path, train_data_factor: int | None = None, eval_data_factor: int = -1) -> None:
    cfg = CompactConfig(input="missing.ply", dataset_path=str(dataset), output=str(dataset / "out"), budget=1)
    cfg.train_data_factor, cfg.eval_data_factor = train_data_factor, eval_data_factor
    CompactTrainer(cfg)


def test_a_folder_that_is_no_dataset_stops_both_alike(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"found neither sparse/ \(COLMAP\) nor transforms_train.json") as evaluating:
        evaluation.load_dataset(tmp_path)
    with pytest.raises(ValueError) as training:
        compact(tmp_path)
    assert str(training.value) == str(evaluating.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("flag", ["train_data_factor", "eval_data_factor"])
def test_a_blender_dataset_takes_only_factors_1_and_minus_1(tmp_path: Path, flag: str) -> None:
    (tmp_path / "transforms_train.json").write_text("{}", encoding="utf-8")
    message = r"is a Blender dataset \(transforms_train.json\), whose images have one size: --{} must be 1 or -1, not 2"
    if flag == "eval_data_factor":
        with pytest.raises(ValueError, match=message.format("eval-data-factor")):
            evaluation.load_dataset(tmp_path, factor=2)
    with pytest.raises(ValueError, match=message.format(flag.replace("_", "-"))):
        compact(tmp_path, **{flag: 2})
    assert not (tmp_path / "out").exists()
