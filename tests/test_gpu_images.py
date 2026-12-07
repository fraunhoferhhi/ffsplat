"""GpuImages: shuffled epochs from its own seed, pixels as the Dataset gives them (CPU)."""

import numpy as np
import pytest
import torch
from torch.utils.data import Dataset

from ffsplat.training.gpu_images import GpuImages

N, B = 161, 8


class Images(Dataset):
    def __len__(self) -> int:
        return N

    def __getitem__(self, index: int) -> dict:
        k = np.random.default_rng(index).integers(0, 256, (5, 6, 3))
        return {"image": torch.from_numpy(k / 255.0).float(), "K": torch.eye(3), "image_id": index}


def test_gpu_images_epochs_and_pixels() -> None:
    per_epoch = (N + B - 1) // B  # 21: 20 full batches and one of a single image
    images = GpuImages(Images(), device="cpu")
    assert images.exact_u8

    batches = images.batches(B, seed=42)
    got = [next(batches) for _ in range(3 * per_epoch)]
    for epoch in range(3):
        epoch_batches = got[epoch * per_epoch : (epoch + 1) * per_epoch]
        assert [len(b["image_id"]) for b in epoch_batches] == [B] * (per_epoch - 1) + [1]
        assert sorted(torch.cat([b["image_id"] for b in epoch_batches]).tolist()) == list(range(N))
    for b in got[:per_epoch]:
        for i, image in zip(b["image_id"].tolist(), b["image"], strict=True):
            assert torch.equal(image, Images()[i]["image"])
            assert torch.equal(b["K"][0], torch.eye(3))

    # draws from the global RNG between batches (evaluations do that) leave the order alone
    again = images.batches(B, seed=42)
    for b in got:
        torch.rand(3)
        assert torch.equal(next(again)["image_id"], b["image_id"])
    assert not torch.equal(next(images.batches(B, seed=43))["image_id"], got[0]["image_id"])


class MixedImages(Images):
    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        if index % 2:  # e.g. undistorted: not an 8-bit value
            item["image"] = item["image"] * 0.999
        return item


def test_gpu_images_keep_float_when_not_exact() -> None:
    images = GpuImages(MixedImages(), device="cpu")
    assert not images.exact_u8
    assert all(torch.equal(images.data["image"][i], MixedImages()[i]["image"]) for i in range(N))


class Cameras(Dataset):
    """Two cameras with different image sizes, only the second one with a mask (e.g. fisheye)."""

    def __len__(self) -> int:
        return 6

    def __getitem__(self, index: int) -> dict:
        h, w = (4, 6) if index % 2 else (5, 7)
        item = {"image": torch.full((h, w, 3), index / 255.0), "K": torch.eye(3), "image_id": index}
        if index % 2:
            item["mask"] = torch.arange(h * w).reshape(h, w) % 3 > 0
        return item


def test_gpu_images_mixed_sizes_and_masks() -> None:
    images = GpuImages(Cameras(), device="cpu")
    batches = images.batches(1, seed=0)
    for _ in range(12):
        b = next(batches)
        expected = Cameras()[int(b["image_id"])]
        assert torch.equal(b["image"][0], expected["image"])
        assert torch.equal(
            b["mask"][0], expected.get("mask", torch.ones(expected["image"].shape[:2], dtype=torch.bool))
        )
        assert b["K"].shape == (1, 3, 3)
    with pytest.raises(ValueError, match="batch size 2"):
        next(images.batches(2, seed=0))
