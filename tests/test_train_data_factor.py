"""An omitted --train-data-factor trains at full size, but stops on photos above 1600 px (CPU, tiny images)."""

from pathlib import Path

import pytest
from PIL import Image

from ffsplat.compaction.compact import CompactConfig, CompactTrainer
from ffsplat.finetuning.fine_tune import FinetuneConfig, FinetuneTrainer
from ffsplat.training.trainer import TrainConfig, train_data_factor


def dataset(tmp_path: Path, width: int) -> str:
    (tmp_path / "images").mkdir()
    Image.new("RGB", (width, 2)).save(tmp_path / "images" / "a.png")
    Image.new("RGB", (8, 2)).save(tmp_path / "images" / "b.png")  # only the first photo is measured
    return str(tmp_path)


def test_omitted_factor_is_full_size_for_small_photos(tmp_path: Path) -> None:
    assert train_data_factor(TrainConfig(dataset_path=dataset(tmp_path, 1600))) == 1
    assert train_data_factor(TrainConfig(dataset_path=str(tmp_path / "blender"))) == 1  # no images/


def test_omitted_factor_stops_on_large_photos(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"are 1601 px on the longest side, and --train-data-factor was not given"):
        train_data_factor(TrainConfig(dataset_path=dataset(tmp_path, 1601)))


def test_given_factor_is_used_as_is(tmp_path: Path) -> None:
    path = dataset(tmp_path, 5000)
    assert [train_data_factor(TrainConfig(dataset_path=path, train_data_factor=f)) for f in (1, 4, -1)] == [1, 4, -1]


@pytest.mark.parametrize(("command", "config"), [(CompactTrainer, CompactConfig), (FinetuneTrainer, FinetuneConfig)])
def test_commands_stop_before_writing_anything(tmp_path: Path, command: type, config: type) -> None:
    output = tmp_path / "out"
    cfg = config(input="missing.ply", dataset_path=dataset(tmp_path, 5000), output=str(output))
    if config is CompactConfig:
        cfg.budget = 1
    with pytest.raises(ValueError, match="Choose one: --train-data-factor 4"):
        command(cfg)
    assert not output.exists()
