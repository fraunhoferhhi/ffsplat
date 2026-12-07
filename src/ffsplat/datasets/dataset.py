# SPDX-FileCopyrightText: 2025 Nerfstudio Team
# SPDX-FileCopyrightText: 2025-2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors
# SPDX-License-Identifier: Apache-2.0
#
# This class builds on https://github.com/nerfstudio-project/gsplat/blob/0880d2b471e6650d458aa09fe2b2834531f6e93b/examples/datasets/colmap.py
# Modified by Fraunhofer HHI, 2025-2026: takes any ffsplat DataParser (COLMAP or Blender), composites RGBA images
# onto a white background for Blender scenes, no patch sampling or depth loading.


from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .dataparser import DataParser


class Dataset(torch.utils.data.Dataset[dict[str, Any]]):
    """A simple dataset class."""

    def __init__(
        self,
        parser: DataParser,
        split: str = "eval",
    ) -> None:
        self.parser = parser

        self.split = split
        if split == "train":
            self.indices = self.parser.train_indices
        else:
            self.indices = self.parser.test_indices
        if parser.datatype == "blender":
            self.white_background = True
        elif parser.datatype == "colmap":
            self.white_background = False

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        parser_index = self.indices[index]
        camera_id = self.parser.camera_ids[parser_index]
        image = Image.open(self.parser.image_paths[parser_index])
        camtoworlds = self.parser.camtoworlds[parser_index]
        K = self.parser.Ks_dict[camera_id].copy()
        params = self.parser.params_dict[camera_id]
        mask = self.parser.mask_dict[camera_id]

        image = np.array(image) / 255.0
        bg = np.array([1.0, 1.0, 1.0]) if self.white_background else np.array([0.0, 0.0, 0.0])

        if self.white_background and image.shape[2] != 4:
            raise ValueError(
                "Blender datasets must provide RGBA images so we can composite onto a white background. "
                f"Got image shape={image.shape} for path={self.parser.image_paths[parser_index]!s}."
            )

        if image.shape[2] == 4:
            image = image[:, :, :3] * image[:, :, 3:4] + bg * (1 - image[:, :, 3:4])

        image = image[..., :3]

        if len(params) > 0:
            # Images are distorted. Undistort them.
            mapx, mapy = (
                self.parser.mapx_dict[camera_id],
                self.parser.mapy_dict[camera_id],
            )
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y : y + h, x : x + w]

        data = {
            "K": torch.from_numpy(K).float(),
            "camtoworld": torch.from_numpy(camtoworlds).float(),
            "image": torch.from_numpy(image).float(),
            "image_id": index,  # the index of the image in the dataset
        }

        if mask is not None:
            data["mask"] = torch.from_numpy(mask).bool()

        return data
