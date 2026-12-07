"""The Blender (NeRF synthetic) parser on a two-frame scene written here: cameras, intrinsics, split, background."""

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ffsplat.datasets.blenderparser import BlenderParser
from ffsplat.datasets.dataset import Dataset

ANGLE_X = 0.8


def _c2w_opengl(angle: float, distance: float) -> np.ndarray:
    """An OpenGL camera (looks along -z, y up) on a circle around the origin in the x/z plane, facing it."""
    c, s = math.cos(angle), math.sin(angle)
    c2w = np.eye(4)
    c2w[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    c2w[:3, 3] = [distance * s, 0, distance * c]
    return c2w


def _write_scene(root: Path) -> dict[str, np.ndarray]:
    rgba = np.zeros((4, 6, 4), dtype=np.uint8)
    rgba[0, 0] = [255, 0, 0, 255]  # opaque red
    rgba[0, 1] = [0, 0, 255, 0]  # transparent: the colour is ignored
    rgba[0, 2] = [0, 0, 0, 102]  # 40 % black
    poses = {"train": _c2w_opengl(0.3, 4.0), "test": _c2w_opengl(-1.2, 3.0)}
    for split, c2w in poses.items():
        (root / split).mkdir()
        Image.fromarray(rgba, "RGBA").save(root / split / "r_0.png")
        frames = [{"file_path": f"./{split}/r_0", "transform_matrix": c2w.tolist()}]
        (root / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": ANGLE_X, "frames": frames}))
    return poses


def test_blender_parser_cameras_and_alpha(tmp_path: Path) -> None:
    poses = _write_scene(tmp_path)
    parser = BlenderParser(str(tmp_path), quiet=True)

    assert (list(parser.train_indices), list(parser.test_indices)) == ([0], [1])
    for index, split in enumerate(("train", "test")):
        expected = poses[split].copy()
        expected[:3, 1:3] *= -1  # OpenCV axes: y down, looking along +z
        np.testing.assert_allclose(parser.camtoworlds[index], expected, atol=1e-6)
        focal = 0.5 * 6 / math.tan(0.5 * ANGLE_X)
        np.testing.assert_allclose(parser.Ks_dict[index], [[focal, 0, 3], [0, focal, 2], [0, 0, 1]], rtol=1e-6)
        assert parser.imsize_dict[index] == (6, 4)

    sample = Dataset(parser, split="test")[0]
    np.testing.assert_allclose(sample["camtoworld"].numpy(), parser.camtoworlds[1], atol=1e-6)
    image = sample["image"].numpy()
    assert image.shape == (4, 6, 3)
    np.testing.assert_allclose(image[0, :3], [[1, 0, 0], [1, 1, 1], [0.6, 0.6, 0.6]], atol=1e-6)
    np.testing.assert_allclose(image[1:], 1.0)  # alpha 0 composites to the white background
