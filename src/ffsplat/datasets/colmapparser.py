# SPDX-FileCopyrightText: 2025 Nerfstudio Team
# SPDX-FileCopyrightText: 2025-2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors
# SPDX-License-Identifier: Apache-2.0
#
# Derived from the Parser in https://github.com/nerfstudio-project/gsplat/blob/0880d2b471e6650d458aa09fe2b2834531f6e93b/examples/datasets/colmap.py
# Modified by Fraunhofer HHI, 2025-2026: loads the cameras through Camorph, caches downscaled images as PNG (renamed
# into place when complete), downscales to a longest side of 1600 px for factor -1, and scales the intrinsics by the
# actual image size (gsplat's K optional).

import os
import tempfile
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any

import camorph.camorph as camorph
import camorph.lib.utils.math_utils as math_utils
import cv2
import numpy as np
from jaxtyping import Float
from PIL import Image
from tqdm import tqdm

from .dataparser import DataParser


def _noop(*_: Any, **__: Any) -> None:
    """No-op logger."""


def _get_rel_paths(path_dir: str) -> list[str]:
    """Recursively get relative paths of files in a directory."""
    paths: list[str] = []
    for dp, _, fn in os.walk(path_dir):
        for f in fn:
            paths.append(os.path.relpath(os.path.join(dp, f), path_dir))
    return paths


def _sorted_paths_ignoring_extension(path_dir: str) -> list[str]:
    paths = _get_rel_paths(path_dir)
    return sorted(paths, key=lambda p: str(Path(p).with_suffix("")))


def _has_jpeg_files(path_dir: str) -> bool:
    for rel in _get_rel_paths(path_dir):
        ext = Path(rel).suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            return True
    return False


def _resize_image_folder(
    image_dir: str,
    resized_dir: str,
    factor: float,
    *,
    disable_progress: bool = False,
    log: Callable[..., None] = print,
) -> str:
    """Resize image folder."""
    log(f"Downscaling images by {factor}x from {image_dir} to {resized_dir}.")
    # written next to resized_dir and renamed when complete: an interrupted run leaves no folder that looks complete
    partial_dir = resized_dir + ".partial"
    os.makedirs(partial_dir, exist_ok=True)

    image_files = _get_rel_paths(image_dir)
    for image_file in tqdm(image_files, disable=disable_progress):
        image_path = os.path.join(image_dir, image_file)
        resized_path = os.path.join(partial_dir, os.path.splitext(image_file)[0] + ".png")
        img = Image.open(image_path)
        resized_size = (
            round(img.size[0] / factor),
            round(img.size[1] / factor),
        )
        resized_image = img.resize(resized_size, Image.Resampling.BICUBIC)
        resized_image.save(resized_path)
    os.rename(partial_dir, resized_dir)
    return resized_dir


def _resolve_image_cache_dir(data_dir: str) -> str:
    cache_root = os.environ.get("FFSPLAT_IMAGE_CACHE_DIR") or os.path.join(tempfile.gettempdir(), "ffsplat_image_cache")
    key = sha256(os.path.abspath(data_dir).encode("utf-8")).hexdigest()[:12]
    path = os.path.join(cache_root, key)
    os.makedirs(path, exist_ok=True)
    return path


class ColmapParser(DataParser):
    """COLMAP parser."""

    def __init__(
        self,
        data_dir: str,
        factor: int = -1,
        test_every: int = 8,
        *,
        disable_progress: bool = False,
        quiet: bool | None = None,
        use_gsplat_K: bool = False,
    ) -> None:
        if quiet is None:
            quiet = disable_progress
        log: Callable[..., None] = print if not quiet else _noop
        self._log: Callable[..., None] = log
        self._disable_progress = disable_progress
        log(
            """Warning: The DataParser uses Camorph to load the data. Camorph corrects the rotational part of the camera to world matrices. This might have an influence on the results.
            Camorph prints a warning if the sum of the differences between the original rotation and the corrected rotation is larger than 1e-5. If you don't see this warning, their still might be a correction."""
        )
        self.data_dir: str = data_dir
        self.datatype: str = "colmap"
        if use_gsplat_K and factor == -1:
            raise ValueError(
                "Gsplat scaling for K not available for factor -1. Gsplats dataparser does not implement downscaling to max side length of 1600 px. Setting use_gsplat_K to False."
            )

        colmap_dir: str = os.path.join(data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(data_dir, "sparse")
        if not os.path.exists(colmap_dir):
            raise ValueError(f"COLMAP directory {colmap_dir} does not exist.")

        cams = camorph.read_cameras("COLMAP", colmap_dir)
        camera_ids: list[int] = []
        c2w_mats: list[Float[np.ndarray, "4 4"]] = []
        image_names: list[str] = []
        Ks_dict: dict[int, Float[np.ndarray, "3 3"]] = {}
        params_dict: dict[int, Float[np.ndarray, " 4"] | Float[np.ndarray, " 0"]] = {}
        camtypes: dict[int, str] = {}
        imsize_dict: dict[int, tuple[int, int]] = {}
        mask_dict: dict[int, Float[np.ndarray, "N M"] | None] = {}
        bottom: Float[np.ndarray, "1 4"] = np.array([0, 0, 0, 1]).reshape(1, 4)
        for idx, cam in enumerate(cams):
            trans, rot = math_utils.convert_coordinate_systems(
                ["-y", "-z", "x"], cam.t, cam.r, tdir=[0, 0, 1], tup=[0, -1, 0], transpose=True
            )

            trans = trans.reshape(3, 1)
            rot = rot.rotation_matrix

            c2w: Float[np.ndarray, "4 4"] = np.concatenate([np.concatenate([rot, trans], 1), bottom], axis=0)
            c2w_mats.append(c2w)

            # support different camera intrinsics
            camera_id: int = idx
            camera_ids.append(camera_id)

            # camera intrinsics
            fx, fy, cx, cy = (
                cam.focal_length_px[0],
                cam.focal_length_px[1],
                cam.principal_point[0],
                cam.principal_point[1],
            )
            K: Float[np.ndarray, "3 3"] = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            Ks_dict[camera_id] = K

            # Get distortion parameters.
            model = cam.model
            params, camtype = self._get_distortion_params(model, cam)

            params_dict[camera_id] = params
            camtypes[camera_id] = camtype
            imsize_dict[camera_id] = (cam.resolution[0], cam.resolution[1])
            mask_dict[camera_id] = None
            image_names.append(Path(cam.source_image).name)
        log(f"[Parser] {len(image_names)} images, taken by {len(set(camera_ids))} cameras.")

        if len(image_names) == 0:
            raise ValueError("No images found in COLMAP.")

        camtoworlds: Float[np.ndarray, "N 4 4"] = np.stack(c2w_mats, axis=0)

        # Previous Nerf results were generated with images sorted by filename,
        # ensure metrics are reported on the same test set.
        inds = np.argsort(image_names)
        image_names = [image_names[i] for i in inds]
        camtoworlds = camtoworlds[inds]
        camera_ids = [camera_ids[i] for i in inds]

        # Load images.
        colmap_image_dir: str = os.path.join(data_dir, "images")
        if not os.path.exists(colmap_image_dir):
            raise ValueError(f"Image folder {colmap_image_dir} does not exist.")
        cache_dir = _resolve_image_cache_dir(data_dir)
        if factor > 1:
            requested_png_dir = os.path.join(data_dir, f"images_{factor}_png")
            requested_dir = os.path.join(data_dir, f"images_{factor}")
            image_dir = (
                requested_png_dir
                if os.path.exists(requested_png_dir)
                else requested_dir
                if os.path.exists(requested_dir) and not _has_jpeg_files(requested_dir)
                else os.path.join(cache_dir, f"images_{factor}_png")
            )
            if not os.path.exists(image_dir):
                image_dir = _resize_image_folder(
                    colmap_image_dir,
                    image_dir,
                    factor=factor,
                    disable_progress=disable_progress,
                    log=log,
                )
        else:
            image_dir = colmap_image_dir

        # Downsampled images may have different names vs images used for COLMAP,
        # so we need to map between the two sorted lists of files.
        colmap_files: list[str] = _sorted_paths_ignoring_extension(colmap_image_dir)
        image_files: list[str] = _sorted_paths_ignoring_extension(image_dir)

        colmap_to_image: dict[str, str] = dict(zip(colmap_files, image_files, strict=False))
        image_paths: list[str] = [os.path.join(image_dir, colmap_to_image[f]) for f in image_names]

        # load one image to check the size.
        actual_image: Float[np.ndarray, "H W 3"] = np.array(Image.open(image_paths[0]))[..., :3]
        actual_height, actual_width = actual_image.shape[:2]

        # Downscale to a longest side of 1600 px, the same default as 3DGS (graphdeco-inria/gaussian-splatting).
        max_side: int = max(actual_width, actual_height)
        global_down: float = max(max_side / 1600.0, 1.0)

        if factor == -1 and max_side > 1600:
            log(f"Longest image side is {max_side} px: using images with a longest side of 1600 px.")
            requested_1600 = os.path.join(data_dir, "images_1600px")
            requested_1600_png = os.path.join(data_dir, "images_1600px_png")
            image_dir = (
                requested_1600_png
                if os.path.exists(requested_1600_png)
                else requested_1600
                if os.path.exists(requested_1600) and not _has_jpeg_files(requested_1600)
                else os.path.join(cache_dir, "images_1600px_png")
            )
            if not os.path.exists(image_dir):
                image_dir = _resize_image_folder(
                    colmap_image_dir,
                    image_dir,
                    factor=global_down,
                    disable_progress=disable_progress,
                    log=log,
                )

        image_files = _sorted_paths_ignoring_extension(image_dir)
        colmap_to_image = dict(zip(colmap_files, image_files, strict=False))
        image_paths = [os.path.join(image_dir, colmap_to_image[f]) for f in image_names]

        self.camtoworlds: Float[np.ndarray, "N 4 4"] = camtoworlds

        self.image_names: list[str] = image_names
        self.image_paths: list[str] = image_paths
        self.camera_ids: list[int] = camera_ids
        self.Ks_dict: dict[int, Float[np.ndarray, "3 3"]] = Ks_dict
        self.params_dict: dict[int, Float[np.ndarray, " 4"] | Float[np.ndarray, " 0"]] = params_dict
        self.imsize_dict: dict[int, tuple[int, int]] = imsize_dict
        self.mask_dict: dict[int, Float[np.ndarray, "N M"] | None] = mask_dict

        # gsplat modifies the imsize_dict and K slightly different
        if use_gsplat_K:
            for camera_id, K in self.Ks_dict.items():
                K[:2, :] /= factor
                self.Ks_dict[camera_id] = K
                width, height = self.imsize_dict[camera_id]
                self.imsize_dict[camera_id] = (
                    width // factor,
                    height // factor,
                )

        # load one image to check the size.
        actual_image: Float[np.ndarray, "H W 3"] = np.array(Image.open(image_paths[0]))[..., :3]
        actual_height, actual_width = actual_image.shape[:2]
        colmap_width, colmap_height = self.imsize_dict[self.camera_ids[0]]
        s_height, s_width = actual_height / colmap_height, actual_width / colmap_width

        for camera_id, K in self.Ks_dict.items():
            K[0, :] *= s_width
            K[1, :] *= s_height
            self.Ks_dict[camera_id] = K
            width, height = self.imsize_dict[camera_id]
            self.imsize_dict[camera_id] = (
                int(width * s_width),
                int(height * s_height),
            )

        # undistortion
        self.mapx_dict: dict[int, Float[np.ndarray, " N M"]] = {}
        self.mapy_dict: dict[int, Float[np.ndarray, " N M"]] = {}
        self.roi_undist_dict: dict[int, Sequence[int]] = {}
        self._undistort(camtypes)

        # size of the scene measured by cameras
        camera_locations: Float[np.ndarray, "N 3"] = camtoworlds[:, :3, 3]
        scene_center: Float[np.ndarray, " 3"] = np.mean(camera_locations, axis=0)
        dists: Float[np.ndarray, " N"] = np.linalg.norm(camera_locations - scene_center, axis=1)
        self.scene_scale: float = np.max(dists)
        indices = np.arange(len(self.image_names))
        self.train_indices = indices[indices % test_every != 0]
        self.test_indices = indices[indices % test_every == 0]

    def _undistort(self, camtypes: dict[int, str]) -> None:
        for camera_id in self.params_dict:
            params = self.params_dict[camera_id]
            camtype = camtypes[camera_id]
            if len(params) == 0:
                continue  # no distortion
            if camera_id not in self.Ks_dict:
                raise ValueError(f"Missing K for camera {camera_id}")
            if camera_id not in self.params_dict:
                raise ValueError(f"Missing params for camera {camera_id}")
            K = self.Ks_dict[camera_id]
            width, height = self.imsize_dict[camera_id]

            if camtype == "perspective":
                K_undist, roi_undist = cv2.getOptimalNewCameraMatrix(K, params, (width, height), 0)
                mapx, mapy = cv2.initUndistortRectifyMap(K, params, None, K_undist, (width, height), cv2.CV_32FC1)
                mask = None
            else:  # fisheye
                fx = K[0, 0]
                fy = K[1, 1]
                cx = K[0, 2]
                cy = K[1, 2]
                grid_x, grid_y = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                    indexing="xy",
                )
                x1 = (grid_x - cx) / fx
                y1 = (grid_y - cy) / fy
                theta = np.sqrt(x1**2 + y1**2)
                r = 1.0 + params[0] * theta**2 + params[1] * theta**4 + params[2] * theta**6 + params[3] * theta**8
                mapx = (fx * x1 * r + width // 2).astype(np.float32)
                mapy = (fy * y1 * r + height // 2).astype(np.float32)

                # Use mask to define ROI
                mask = np.logical_and(
                    np.logical_and(mapx > 0, mapy > 0),
                    np.logical_and(mapx < width - 1, mapy < height - 1),
                )
                y_indices, x_indices = np.nonzero(mask)
                y_min, y_max = y_indices.min(), y_indices.max() + 1
                x_min, x_max = x_indices.min(), x_indices.max() + 1
                mask = mask[y_min:y_max, x_min:x_max]
                K_undist = K.copy()
                K_undist[0, 2] -= x_min
                K_undist[1, 2] -= y_min
                roi_undist = [x_min, y_min, x_max - x_min, y_max - y_min]

            self.mapx_dict[camera_id] = mapx
            self.mapy_dict[camera_id] = mapy
            self.Ks_dict[camera_id] = K_undist
            self.roi_undist_dict[camera_id] = roi_undist
            self.imsize_dict[camera_id] = (roi_undist[2], roi_undist[3])
            self.mask_dict[camera_id] = mask

    # WARN: this is untested for everything but pinhole
    def _get_distortion_params(self, type_: int | str, cam: Any) -> tuple[Float[np.ndarray, " 4"], str]:
        if type_ == "pinhole":
            params = np.empty(0, dtype=np.float32)
            camtype = "perspective"
        elif type_ == "brown":
            params = np.zeros(4, dtype=np.float32)
            if cam.radial_distortion is not None:
                if len(cam.radial_distortion) > 2:
                    raise ValueError(
                        "Only SIMPLE_RADIAL, RADIAL and OPENCV are supported. Camtype is probably FULL_OPENCV"
                    )
                params[: len(cam.radial_distortion)] = cam.radial_distortion
            if cam.tangential_distortion is not None:
                params[2 : 2 + len(cam.tangential_distortion)] = cam.tangential_distortion
            camtype = "perspective"
        elif type_ == "opencv_fisheye4":
            params = np.zeros(4, dtype=np.float32)
            if cam.radial_distortion is not None:
                params[: len(cam.radial_distortion)] = cam.radial_distortion
            camtype = "fisheye"
        else:
            raise ValueError(f"Only perspective and fisheye cameras are supported, got {type_}")
        if type_ != "pinhole":
            self._log("Warning: COLMAP Camera is not PINHOLE. Images have distortion.")
        return params, camtype
