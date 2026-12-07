from pathlib import Path

import pytest
import torch
from conftest import random_scene

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import encode_gaussians_to_memory
from ffsplat.storage import tensor_to_bytes


def test_decode_gaussians_from_container_round_trip() -> None:
    """An in-memory container (ply + container_meta.yaml) decodes to the scene, every attribute."""
    original = random_scene(64)
    encoded = encode_gaussians_to_memory(gaussians=original, output_format="3DGS-INRIA.ply")
    decoded = decode_gaussians(encoded.container, "smurfx", verbose=False).to("cpu")
    for key, expected in original.to_tensor_components().items():
        torch.testing.assert_close(decoded.to_tensor_components()[key], expected, msg=key)


def test_ply_sh_degree_from_parsed_header(tmp_path: Path) -> None:
    """A degree-3 ply with double spaces and a `float32` in its header lines keeps its 16 SH coefficients."""
    encoded = encode_gaussians_to_memory(gaussians=random_scene(64), output_format="3DGS-INRIA.ply")
    data = tensor_to_bytes(encoded.container.get("point_cloud.ply"))
    ply = tmp_path / "two_spaces.PLY"  # the suffix in any case, as the format inference takes it
    data = data.replace(b"property float f_rest_0\n", b"property  float  f_rest_0\n")
    ply.write_bytes(data.replace(b"property float x\n", b"property float32 x\n"))
    decoded = decode_gaussians(ply)
    assert decoded.sh.data.shape == (64, 16, 3)


def test_a_format_name_as_input_format_names_the_accepted_inputs(tmp_path: Path) -> None:
    """Only plys and containers decode: an output format's name is not an input format."""
    with pytest.raises(ValueError, match="decodes a ply"):
        decode_gaussians(tmp_path, "SOG-codebook-hq", verbose=False)
