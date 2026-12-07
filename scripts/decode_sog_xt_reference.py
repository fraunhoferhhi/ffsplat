#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pillow",
# ]
# ///

"""Decode a SOG-XT scene folder (WebP planes + meta.json) into a 3DGS-INRIA `.ply`, without ffsplat.

    python scripts/decode_sog_xt_reference.py --input SCENE_DIR --output point_cloud.ply

Reference decoder for the SOG-XT format of the KISS-GS paper: numpy and Pillow only. Every plane is normalised by the
observed range of its codes and mapped to the [min, max] range stored in meta.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# ============================================================================
# Helpers
# ============================================================================


def read_image_uint8(path: Path) -> np.ndarray:
    image = np.array(Image.open(path))
    if image.ndim == 2:
        image = image[..., None]
    return image.astype(np.uint8, copy=False)


def normalize_to_01(values: np.ndarray) -> np.ndarray:
    values_f32 = values.astype(np.float32, copy=False)
    return (values_f32 - values_f32.min()) / (values_f32.max() - values_f32.min() + 1e-8)


def dequantize(quantized: np.ndarray, min_values: object, max_values: object) -> np.ndarray:
    min_values = np.asarray(min_values, dtype=np.float32)
    max_values = np.asarray(max_values, dtype=np.float32)
    return normalize_to_01(quantized) * (max_values - min_values) + min_values


def untile_feature_grid(tiled_hw3: np.ndarray, tile_rows: int, tile_cols: int) -> np.ndarray:
    total_height, total_width, channels = tiled_hw3.shape
    height = total_height // tile_rows
    width = total_width // tile_cols
    tiles = tiled_hw3.reshape(tile_rows, height, tile_cols, width, channels)
    return tiles.transpose(1, 3, 4, 0, 2).reshape(height, width, channels * tile_rows * tile_cols)


# ============================================================================
# Main Decoding Path
# ============================================================================


def decode_container_to_columns(container_dir: Path) -> list[tuple[str, np.ndarray]]:
    meta = json.loads((container_dir / "meta.json").read_text())
    if meta.get("format") == "sog-xt" and meta.get("version") == 3:
        raise ValueError(
            'meta.json has "version": 3: a SOG-XT file from before the release; change it to "version": 1 '
            "(docs/sog-xt.md, Versions)"
        )
    if meta.get("format") != "sog-xt" or meta.get("version") != 1:
        raise ValueError(
            f"meta.json is not SOG-XT version 1: format {meta.get('format')!r}, version {meta.get('version')!r}"
        )
    grid_side = int(meta["gridSide"])
    sh_meta = meta["shN"]
    centroid_side = int(sh_meta["centroidSide"])
    coeffs = int(sh_meta["coeffs"])
    num = grid_side * grid_side

    def plane(group: str, index: int = 0) -> np.ndarray:
        return read_image_uint8(container_dir / meta[group]["files"][index])

    active_mask = plane("mask")[..., 0].reshape(-1) > 0

    opacities = dequantize(plane("opacities")[..., 0], meta["opacities"]["mins"], meta["opacities"]["maxs"])
    opacities = (1.0 / (1.0 + np.exp(-opacities))).reshape(num, 1)

    scales = np.exp(dequantize(plane("scales"), meta["scales"]["mins"], meta["scales"]["maxs"])).reshape(num, 3)

    means_low = plane("means", 0).astype(np.float32)
    means_high = plane("means", 1).astype(np.float32)
    means_signed_log = dequantize(means_low + 256.0 * means_high, meta["means"]["mins"], meta["means"]["maxs"])
    means = (np.sign(means_signed_log) * np.expm1(np.abs(means_signed_log))).reshape(num, 3)

    quaternions = dequantize(plane("quats"), meta["quats"]["mins"], meta["quats"]["maxs"]).reshape(num, 4)

    f_dc = dequantize(plane("sh0"), meta["sh0"]["mins"], meta["sh0"]["maxs"]).reshape(num, 3)

    labels_uv = plane("shN", 1).astype(np.int64, copy=False)
    centroid_indices = (labels_uv[..., 1] * centroid_side + labels_uv[..., 0]).reshape(-1)

    centroid_grid = untile_feature_grid(
        normalize_to_01(plane("shN", 0)), int(sh_meta["tileRows"]), int(sh_meta["tileCols"])
    )
    centroids = dequantize(
        centroid_grid.reshape(centroid_side, centroid_side, 3 * coeffs),
        sh_meta["centroidsMins"],
        sh_meta["centroidsMaxs"],
    ).reshape(centroid_side * centroid_side, 3 * coeffs)

    f_rest = centroids[centroid_indices].reshape(num, 3, coeffs).transpose(0, 2, 1)
    sh = np.concatenate([f_dc[:, None, :], f_rest], axis=1)

    means = means[active_mask]
    scales = scales[active_mask]
    opacities = opacities[active_mask]
    quaternions = quaternions[active_mask]
    sh = sh[active_mask]

    normals = np.zeros_like(means, dtype=np.float32)
    scales_log = np.log(scales)
    opacities_logit = np.log(opacities) - np.log1p(-opacities)
    f_rest_flat = sh[:, 1:, :].transpose(0, 2, 1).reshape(sh.shape[0], 3 * coeffs)

    return [
        ("x", means[:, 0]),
        ("y", means[:, 1]),
        ("z", means[:, 2]),
        ("nx", normals[:, 0]),
        ("ny", normals[:, 1]),
        ("nz", normals[:, 2]),
        ("f_dc_0", sh[:, 0, 0]),
        ("f_dc_1", sh[:, 0, 1]),
        ("f_dc_2", sh[:, 0, 2]),
        *[(f"f_rest_{i}", f_rest_flat[:, i]) for i in range(3 * coeffs)],
        ("opacity", opacities_logit[:, 0]),
        ("scale_0", scales_log[:, 0]),
        ("scale_1", scales_log[:, 1]),
        ("scale_2", scales_log[:, 2]),
        ("rot_0", quaternions[:, 0]),
        ("rot_1", quaternions[:, 1]),
        ("rot_2", quaternions[:, 2]),
        ("rot_3", quaternions[:, 3]),
    ]


# ============================================================================
# PLY Writer and CLI Entry Point
# ============================================================================


def write_ply(path: Path, *, columns: list[tuple[str, np.ndarray]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    num_vertices = int(columns[0][1].shape[0])
    matrix = np.empty((num_vertices, len(columns)), dtype="<f4")
    for column_index, (_name, values) in enumerate(columns):
        matrix[:, column_index] = values.astype(np.float32, copy=False).reshape(num_vertices)

    header = "\n".join([
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {num_vertices}",
        *[f"property float {name}" for name, _ in columns],
        "end_header",
        "",
    ]).encode("ascii")

    with path.open("wb") as f:
        f.write(header)
        f.write(matrix.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="SOG-XT scene folder (planes + meta.json).")
    parser.add_argument("--output", type=Path, required=True, help="Output 3DGS-INRIA `.ply` path.")
    args = parser.parse_args()
    write_ply(args.output, columns=decode_container_to_columns(args.input))


if __name__ == "__main__":
    main()
