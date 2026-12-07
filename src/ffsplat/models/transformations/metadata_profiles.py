from __future__ import annotations

import json
from typing import Any

import torch

from ..fields import Field


def build_sog_xt_metadata(input_fields: dict[str, Field], decoding_ops: list[dict[str, Any]]) -> bytes:
    """The SOG-XT meta.json of the planes *input_fields*, with the file names and value ranges of *decoding_ops*."""
    active_mask = _mask_2d(input_fields["active_mask"].data)
    grid_side = int(active_mask.shape[0])
    shn_centroids = input_fields["f_rest_centroids"].data
    tile_rows = 3
    tile_cols = 5
    centroid_side = int(shn_centroids.shape[0] // tile_rows)

    means_quant = _find_simple_quantize(decoding_ops, "means")
    opacities_quant = _find_simple_quantize(decoding_ops, "opacities")
    scales_quant = _find_simple_quantize(decoding_ops, "scales")
    quats_quant = _find_simple_quantize(decoding_ops, "quaternions")
    sh0_quant = _find_simple_quantize(decoding_ops, "f_dc")
    shn_quant = _find_simple_quantize(decoding_ops, "f_rest_centroids")

    payload = {
        "version": 1,
        "format": "sog-xt",
        "profile": "SOG-XT",
        "count": int((active_mask > 0).sum().item()),
        "gridSide": grid_side,
        "mask": {
            "files": [_read_file_path(decoding_ops, "active_mask")],
        },
        "means": {
            "mins": means_quant["min_values"],
            "maxs": means_quant["max_values"],
            "files": [
                _read_file_path(decoding_ops, "means_bytes_0"),
                _read_file_path(decoding_ops, "means_bytes_1"),
            ],
        },
        "opacities": {
            "mins": opacities_quant["min_values"],
            "maxs": opacities_quant["max_values"],
            "files": [_read_file_path(decoding_ops, "opacities")],
            "normalize": "observed-minmax",
        },
        "scales": {
            "mins": scales_quant["min_values"],
            "maxs": scales_quant["max_values"],
            "files": [_read_file_path(decoding_ops, "scales")],
            "normalize": "observed-minmax",
        },
        "quats": {
            "mins": quats_quant["min_values"],
            "maxs": quats_quant["max_values"],
            "files": [_read_file_path(decoding_ops, "quaternions")],
            "encoding": "direct",
            "normalize": "observed-minmax",
        },
        "sh0": {
            "mins": sh0_quant["min_values"],
            "maxs": sh0_quant["max_values"],
            "files": [_read_file_path(decoding_ops, "f_dc")],
            "normalize": "observed-minmax",
        },
        "shN": {
            "layout": "uv-codebook",
            "coeffs": tile_rows * tile_cols,
            "centroidSide": centroid_side,
            "tileRows": tile_rows,
            "tileCols": tile_cols,
            "centroidsMins": shn_quant["min_values"],
            "centroidsMaxs": shn_quant["max_values"],
            "files": [
                _read_file_path(decoding_ops, "f_rest_centroids"),
                _read_file_path(decoding_ops, "f_rest_labels"),
            ],
            "normalize": "observed-minmax",
        },
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def _find_simple_quantize(decoding_ops: list[dict[str, Any]], field_name: str) -> dict[str, Any]:
    match: dict[str, Any] | None = None
    for op in decoding_ops:
        input_fields = op.get("input_fields", [])
        if input_fields != [field_name]:
            continue
        for transform in op.get("transforms", []):
            params = transform.get("simple_quantize")
            if params is not None and "min_values" in params and "max_values" in params:
                match = params
    if match is None:
        raise ValueError(f"Missing simple_quantize decode metadata for field: {field_name}")
    return match


def _read_file_path(decoding_ops: list[dict[str, Any]], field_name: str) -> str:
    for op in decoding_ops:
        for transform in op.get("transforms", []):
            params = transform.get("read_file")
            if params is not None and params.get("field_name") == field_name:
                return str(params["file_path"])
    raise ValueError(f"Missing read_file decode metadata for field: {field_name}")


def _mask_2d(mask: torch.Tensor) -> torch.Tensor:
    cpu = mask.detach().to("cpu", copy=True)
    if cpu.ndim == 3 and cpu.shape[-1] == 1:
        return cpu.squeeze(-1)
    return cpu
