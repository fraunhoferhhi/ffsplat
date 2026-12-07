"""Viewer metadata derived from containers written before ``meta.json`` existed."""

from __future__ import annotations

import torch
import yaml

from ffsplat.containers import read_sog_xt_metadata, write_sog_xt_metadata
from ffsplat.html_viewer_metadata import ensure_sog_xt_metadata
from ffsplat.io.images import encode_image_bytes
from ffsplat.storage import SceneContainer, TensorByteStorage

GRID_SIDE = 4
CENTROID_SIDE = 2

# Plane names, their channel counts, and the shapes the fixture encodes.
_PLANES = {
    "active_mask": 1,
    "opacities": 1,
    "scales": 3,
    "means_bytes_0": 3,
    "means_bytes_1": 3,
    "quaternions": 4,
    "f_dc": 3,
    "f_rest_labels": 3,
    "f_rest_centroids": 3,
}
_QUANTIZED = {
    "means": {"min_values": -1.5, "max_values": 2.5},
    "opacities": {"min_values": -3.0, "max_values": 3.0},
    "scales": {"min_values": [-4.0, -5.0, -6.0], "max_values": [1.0, 2.0, 3.0]},
    "quaternions": {"min_values": [-1.0] * 4, "max_values": [1.0] * 4},
    "f_dc": {"min_values": [-2.0] * 3, "max_values": [2.0] * 3},
    "f_rest_centroids": {"min_values": [-0.5] * 15, "max_values": [0.5] * 15},
}


def _plane_image(name: str, channels: int) -> torch.Tensor:
    if name == "active_mask":
        return torch.tensor([[1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.uint8).unsqueeze(-1)
    if name == "f_rest_centroids":
        return torch.full((CENTROID_SIDE * 3, CENTROID_SIDE * 5, channels), 7, dtype=torch.uint8)
    return torch.full((GRID_SIDE, GRID_SIDE, channels), 3, dtype=torch.uint8)


def _container_meta_yaml() -> bytes:
    ops: list[dict[str, object]] = [
        {
            "input_fields": [],
            "transforms": [
                {
                    "read_file": {
                        "file_path": f"{name}.webp",
                        "type": "image",
                        "image_codec": "webp",
                        "field_name": name,
                        "channels": channels,
                    }
                }
                for name, channels in _PLANES.items()
            ],
        }
    ]
    ops += [
        {"input_fields": [name], "transforms": [{"simple_quantize": dict(params)}]}
        for name, params in _QUANTIZED.items()
    ]
    return yaml.safe_dump({"files": [], "ops": ops, "scene": {}}).encode("utf-8")


def _legacy_container() -> SceneContainer:
    container = SceneContainer(TensorByteStorage())
    container.set("container_meta.yaml", torch.frombuffer(bytearray(_container_meta_yaml()), dtype=torch.uint8))
    for name, channels in _PLANES.items():
        container.set(f"{name}.webp", encode_image_bytes(_plane_image(name, channels), "webp", lossless=True))
    return container


def test_ensure_sog_xt_metadata_derives_viewer_metadata_from_the_decoding_template() -> None:
    container = _legacy_container()

    ensure_sog_xt_metadata(container)

    metadata = read_sog_xt_metadata(container)
    assert metadata["format"] == "sog-xt"
    assert metadata["gridSide"] == GRID_SIDE
    assert metadata["count"] == 13
    assert metadata["mask"]["files"] == ["active_mask.webp"]
    assert metadata["means"] == {
        "mins": -1.5,
        "maxs": 2.5,
        "files": ["means_bytes_0.webp", "means_bytes_1.webp"],
    }
    assert metadata["quats"]["files"] == ["quaternions.webp"]
    assert metadata["sh0"]["files"] == ["f_dc.webp"]
    assert metadata["shN"]["files"] == ["f_rest_centroids.webp", "f_rest_labels.webp"]
    assert metadata["shN"]["centroidSide"] == CENTROID_SIDE
    assert metadata["scales"]["mins"] == [-4.0, -5.0, -6.0]


def test_ensure_sog_xt_metadata_keeps_metadata_written_by_the_container_format() -> None:
    container = SceneContainer(TensorByteStorage())
    container.set("container_meta.yaml", torch.tensor([1], dtype=torch.uint8))
    write_sog_xt_metadata(container, {"version": 1, "format": "sog-xt", "count": 5})

    ensure_sog_xt_metadata(container)

    assert read_sog_xt_metadata(container) == {"version": 1, "format": "sog-xt", "count": 5}
