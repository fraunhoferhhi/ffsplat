"""SOG-XT metadata and semantic plane names."""

from __future__ import annotations

import copy
import json
from typing import Any, cast

import torch

from ..models.fields import Field
from ..models.transformations.metadata_profiles import build_sog_xt_metadata
from ..storage import SceneContainer, tensor_to_bytes

SOG_XT_METADATA_FILE = "meta.json"
SOG_XT_FORMAT = "SOG-XT"
SOG_XT_SCENE = {"primitives": "3DGS-INRIA", "params": ["means", "scales", "opacities", "quaternions", "sh"]}


def sog_xt_metadata_from_template(
    ops: list[dict[str, Any]], active_mask: torch.Tensor, shn_centroids: torch.Tensor
) -> dict[str, Any]:
    """``meta.json`` of a container described by a decoding template.

    Fine-tuning writes its meta.json this way, and the viewer derives it for old containers that have only a
    ``container_meta.yaml``; the published scenes' meta.json were made by the same function. ``active_mask`` and
    ``shn_centroids`` are the two planes (H, W, C) whose shapes the metadata needs.
    """
    planes = {"active_mask": Field.from_tensor(active_mask), "f_rest_centroids": Field.from_tensor(shn_centroids)}
    payload = build_sog_xt_metadata(planes, ops)
    return cast(dict[str, Any], json.loads(payload))


def read_sog_xt_metadata(container: SceneContainer) -> dict[str, Any]:
    """Read the SOG-XT metadata payload from a scene container."""
    payload = tensor_to_bytes(container.get(SOG_XT_METADATA_FILE))
    meta = cast(dict[str, Any], json.loads(payload.decode("utf-8")))
    if meta.get("format") == "sog-xt" and meta.get("version") == 3:
        raise ValueError(
            'meta.json has "version": 3: a SOG-XT file from before the release; change it to "version": 1 '
            "(docs/sog-xt.md, Versions)"
        )
    if meta.get("format") != "sog-xt" or meta.get("version") != 1:
        raise ValueError(
            f"meta.json is not SOG-XT version 1: format {meta.get('format')!r}, version {meta.get('version')!r}"
        )
    return meta


def write_sog_xt_metadata(container: SceneContainer, metadata: dict[str, Any]) -> None:
    """Write SOG-XT metadata using the canonical archive member name."""
    payload = json.dumps(metadata, indent=2).encode("utf-8")
    container.set(SOG_XT_METADATA_FILE, torch.tensor(list(payload), dtype=torch.uint8))


def sog_xt_plane_paths(metadata: dict[str, Any]) -> dict[str, str]:
    """Map future viewer semantic plane names to SOG-XT archive members."""
    return {
        "mask": metadata["mask"]["files"][0],
        "positionCoarse": metadata["means"]["files"][1],
        "positionDetail": metadata["means"]["files"][0],
        "baseColor": metadata["sh0"]["files"][0],
        "opacity": metadata["opacities"]["files"][0],
        "scales": metadata["scales"]["files"][0],
        "rotations": metadata["quats"]["files"][0],
        "shCentroids": metadata["shN"]["files"][0],
        "shLabels": metadata["shN"]["files"][1],
    }


def _quantize(mins: Any, maxs: Any, dim: int) -> dict[str, Any]:
    return {
        "simple_quantize": {
            "min_values": mins,
            "max_values": maxs,
            "dim": dim,
            "dtype": "float32",
            "round_to_int": False,
        }
    }


_FLATTEN = {"flatten": {"start_dim": 0, "end_dim": 1}}


def sog_xt_decoding_ops(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Decoding ops of a SOG-XT container, built from its ``meta.json``.

    The file names come from ``meta.json``. Ranges may be scalars (fine-tuning: means, opacities) or per channel.
    """
    sh = meta["shN"]
    coeffs = sh["coeffs"]
    side = sh["centroidSide"]
    planes = [  # field name, file, channels
        ("active_mask", meta["mask"]["files"][0], 1),
        ("opacities", meta["opacities"]["files"][0], 1),
        ("scales", meta["scales"]["files"][0], 3),
        ("means_bytes_0", meta["means"]["files"][0], 3),
        ("means_bytes_1", meta["means"]["files"][1], 3),
        ("quaternions", meta["quats"]["files"][0], 4),
        ("f_dc", meta["sh0"]["files"][0], 3),
        ("f_rest_labels", sh["files"][1], 3),
        ("f_rest_centroids", sh["files"][0], 3),
    ]
    reads = [
        {
            "read_file": {
                "file_path": file,
                "type": "image",
                "image_codec": file.rsplit(".", 1)[-1],
                "field_name": field,
                "channels": channels,
            }
        }
        for field, file, channels in planes
    ]
    ops = [
        ([], reads),
        (
            ["opacities"],
            [
                _quantize(meta["opacities"]["mins"], meta["opacities"]["maxs"], 2),
                {"remapping": {"method": "sigmoid"}},
                _FLATTEN,
            ],
        ),
        (
            ["scales"],
            [_quantize(meta["scales"]["mins"], meta["scales"]["maxs"], 2), {"remapping": {"method": "exp"}}, _FLATTEN],
        ),
        (["quaternions"], [_quantize(meta["quats"]["mins"], meta["quats"]["maxs"], 2), _FLATTEN]),
        (["f_rest_labels"], [{"to_dtype": {"dtype": "int64"}}, _FLATTEN]),
        (
            ["f_rest_centroids"],
            [
                {
                    "untile_feature_grid": {
                        "tile_rows": sh["tileRows"],
                        "tile_cols": sh["tileCols"],
                        "height_dim": 0,
                        "width_dim": 1,
                        "channels_dim": 2,
                        "feature_dim": 3,
                    }
                },
                {"reshape": {"shape": [side, side, 3 * coeffs]}},
                _quantize(sh["centroidsMins"], sh["centroidsMaxs"], 2),
                _FLATTEN,
            ],
        ),
        (
            ["f_rest_labels", "f_rest_centroids"],
            [{"lookup": {"labels": "f_rest_labels", "table": "f_rest_centroids", "to_field": "f_rest"}}],
        ),
        (["f_rest"], [{"reshape": {"start_dim": 1, "shape": [3, coeffs]}}, {"permute": {"dims": [0, 2, 1]}}]),
        (
            ["f_dc"],
            [
                _FLATTEN,
                _quantize(meta["sh0"]["mins"], meta["sh0"]["maxs"], 1),
                {"reshape": {"start_dim": 1, "shape": [1, 3]}},
            ],
        ),
        (["means_bytes_1"], [_FLATTEN]),
        (["means_bytes_0"], [_FLATTEN]),
        (["active_mask"], [_FLATTEN]),
        (["means_bytes_0", "means_bytes_1"], [{"combine": {"method": "bytes", "to_field": "means"}}]),
        (
            ["means"],
            [_quantize(meta["means"]["mins"], meta["means"]["maxs"], 1), {"remapping": {"method": "signed-exp"}}],
        ),
        (["f_dc", "f_rest"], [{"combine": {"method": "concat", "dim": 1, "to_field": "sh"}}]),
        (
            ["means", "scales", "opacities", "quaternions", "sh", "active_mask"],
            [{"prune_active_mask": {"mask_field": "active_mask", "fields": SOG_XT_SCENE["params"]}}],
        ),
    ]
    return copy.deepcopy([{"input_fields": fields, "transforms": transforms} for fields, transforms in ops])
