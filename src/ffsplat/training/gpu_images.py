"""Training images decoded once and kept on the GPU, served in shuffled batches.

A DataLoader decodes every PNG again in each epoch and copies each batch to the GPU (fine-tuning at batch size 8:
about 100 MB per step), which left the GPU waiting for data. The images never change, so they are decoded once
(uint8 on the GPU when that is exact, float32 otherwise) and batches are gathered by index.

GPU memory of the store (train split): Mip-NeRF 360 outdoor at factor 4 0.31-0.49 GiB, indoor at factor 2
0.95-1.23 GiB, Garden at factor 1 7.8 GiB; Synthetic-NeRF 0.72 GiB (float32, alpha-composited); Tanks and Temples
and Deep Blending about 0.4-0.8 GiB (estimated). Host peak while loading: Garden at factor 2 4.8 GiB (12.5 GiB with
float32 images in between).
"""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import BatchSampler, Dataset, RandomSampler


class GpuImages:
    def __init__(self, dataset: Dataset, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.num_images = n = len(dataset)  # ty: ignore[invalid-argument-type]
        # k / 255 in float64, rounded to float32: the values Dataset produces for an 8-bit image
        self.lut = torch.from_numpy(np.arange(256, dtype=np.float64) / 255.0).float()

        def load(index: int) -> dict:
            # uint8 where that is exact (plain 8-bit images), so the host does not hold all images as float32
            item = dataset[index]
            code = (item["image"] * 255.0).round().clamp(0, 255).to(torch.uint8)
            if torch.equal(self.lut[code.long()], item["image"]):
                item["image"] = code
            return item

        with ThreadPoolExecutor(8) as pool:  # PIL releases the GIL while decoding
            items = list(pool.map(load, range(n)))
        # undistorted or alpha-composited images stay float32, and then all of them do
        self.exact_u8 = all(item["image"].dtype == torch.uint8 for item in items)
        for item in items:
            if not self.exact_u8 and item["image"].dtype == torch.uint8:
                item["image"] = self.lut[item["image"].long()]
        # e.g. fisheye and pinhole cameras in one scene: views without a mask get an all-valid one
        if any("mask" in item for item in items):
            for item in items:
                item.setdefault("mask", torch.ones(item["image"].shape[:2], dtype=torch.bool))
        # images of different sizes (several cameras) do not stack: kept as lists and served one at a time
        self.same_size = len({item["image"].shape for item in items}) == 1
        self.data: dict[str, Tensor | list[Tensor]] = {}
        for key in items[0]:
            values = [item[key] for item in items]
            if not torch.is_tensor(values[0]):
                self.data[key] = torch.as_tensor(values).to(self.device)
            elif self.same_size:
                self.data[key] = torch.stack(values).to(self.device)
            else:
                self.data[key] = [value.to(self.device) for value in values]
        self.lut = self.lut.to(self.device)

    def batches(self, batch_size: int, seed: int) -> Iterator[dict[str, Tensor]]:
        """Endless batches: each epoch a new permutation, the last batch of an epoch may be smaller.

        The order comes from a private generator, so it depends on `seed` only, not on other draws from torch's global
        RNG (evaluations build models and DataLoaders between batches).
        """
        if batch_size > 1 and not self.same_size:
            raise ValueError(
                f"batch size {batch_size} needs training images of one size; these differ, use batch size 1"
            )
        generator = torch.Generator().manual_seed(seed)
        sampler = BatchSampler(RandomSampler(range(self.num_images), generator=generator), batch_size, drop_last=False)
        while True:
            for indices in sampler:
                index = torch.as_tensor(indices, device=self.device)
                batch = {
                    key: value[index] if isinstance(value, Tensor) else value[indices[0]][None]
                    for key, value in self.data.items()
                }
                if self.exact_u8:
                    batch["image"] = self.lut[batch["image"].int()]  # int32 index: half the temporary of int64
                yield batch
