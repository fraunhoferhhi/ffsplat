"""Which kind of dataset a folder holds: the one test that training and evaluation share."""

from pathlib import Path
from typing import Literal

from ..errors import UsageError


def dataset_kind(dataset_path: Path, **data_factors: int) -> Literal["colmap", "blender"]:
    """COLMAP if the folder has sparse/ (holding the model, or its subfolder 0/), else Blender if it has
    transforms_train.json. Stops on any other folder, and on a Blender dataset with a data factor other than 1 or -1:
    its images have one size. ``data_factors`` maps option names (eval_data_factor=...) to their values."""
    if (dataset_path / "sparse").exists():
        return "colmap"
    if (dataset_path / "transforms_train.json").exists():
        for name, factor in data_factors.items():
            if factor not in (1, -1):
                raise UsageError(
                    f"--dataset-path {dataset_path} is a Blender dataset (transforms_train.json), whose images have "
                    f"one size: --{name.replace('_', '-')} must be 1 or -1, not {factor}"
                )
        return "blender"
    raise UsageError(
        f"--dataset-path {dataset_path} is not a dataset: found neither sparse/ (COLMAP) nor transforms_train.json "
        "(Blender)"
    )
