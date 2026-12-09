"""The dataset and device options of the commands that measure a scene on the test views of a dataset."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

DATASET_KINDS = "a COLMAP scene (images/, sparse/) or a Blender scene (transforms_*.json)"
DATASET_PATH_HELP = f"Dataset whose test views are rendered and measured: {DATASET_KINDS}"
EVAL_DATA_FACTOR_HELP = (
    "Size of the test images (COLMAP; a Blender dataset has one size and takes only 1 or -1). "
    "-1 (default): longest side at most 1600 px, as in 3DGS. 1: images/ as they are. N > 1: images/ downscaled N times. "
    "A downscaled set is read from images_<N>_png/ (images_1600px_png/ for -1) or a JPEG-free images_<N>/ "
    "(images_1600px/), else resized from images/ into $FFSPLAT_IMAGE_CACHE_DIR or $TMPDIR/ffsplat_image_cache/."
)
TEST_EVERY_HELP = (
    "Every N-th image (0, N, 2N, ...) is a test image, as in compact and finetune; give the value the scene was "
    "trained with (default: 8). COLMAP only: a Blender dataset has its own test split."
)

GPU_DEVICE_HELP = (
    "GPU to work on, e.g. cuda:1 (default: cuda). The test views are rendered with gsplat, which needs a GPU."
)


def add_dataset_args(
    parser: ArgumentParser, *, required: bool = True, dataset_path_help: str = DATASET_PATH_HELP
) -> None:
    """Add --dataset-path, --eval-data-factor and --test-every, the arguments of ``reports.load_dataset``."""
    parser.add_argument("--dataset-path", type=Path, required=required, help=dataset_path_help)
    parser.add_argument("--eval-data-factor", type=int, default=-1, help=EVAL_DATA_FACTOR_HELP)
    parser.add_argument("--test-every", type=int, default=8, help=TEST_EVERY_HELP)
