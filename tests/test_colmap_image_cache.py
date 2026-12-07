"""The downscaled image cache appears only when complete, so a retry after an interruption redoes it (CPU)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ffsplat.datasets.colmapparser import _resize_image_folder


def test_interrupted_resize_leaves_no_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for i in range(5):
        Image.fromarray(np.full((8, 12, 3), 50 * i, np.uint8)).save(images / f"{i}.jpg")
    resized = tmp_path / "cache" / "images_4_png"
    resized.parent.mkdir()

    save = Image.Image.save
    calls = []

    def failing_save(self: Image.Image, fp: str) -> None:
        calls.append(1)
        if len(calls) == 3:
            raise OSError("disk full")
        save(self, fp)

    monkeypatch.setattr(Image.Image, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        _resize_image_folder(str(images), str(resized), factor=4, log=print)
    assert not resized.exists()  # the loader resizes again only when the folder is missing

    monkeypatch.setattr(Image.Image, "save", save)
    assert _resize_image_folder(str(images), str(resized), factor=4, log=print) == str(resized)
    assert sorted(p.name for p in resized.iterdir()) == [f"{i}.png" for i in range(5)]
    assert all(Image.open(resized / f"{i}.png").size == (3, 2) for i in range(5))
