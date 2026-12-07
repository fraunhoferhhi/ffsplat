import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import random_scene
from plyfile import PlyData, PlyElement
from torch.testing import assert_close

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import (
    EncodingParams,
    encode_gaussians_to_memory,
    encode_gaussians_to_path,
)
from ffsplat.io.images import register_avif
from ffsplat.models.gaussians import Gaussians
from ffsplat.storage import SceneContainer, TensorByteStorage


def _toy_gaussians() -> Gaussians:
    means = torch.zeros((2, 3), dtype=torch.float32)
    quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32).repeat(2, 1)
    scales = torch.ones((2, 3), dtype=torch.float32)
    opacities = torch.full((2, 1), 0.5, dtype=torch.float32)
    sh = torch.zeros((2, 1, 3), dtype=torch.float32)
    return Gaussians.from_tensor_components(
        means=means,
        quaternions=quaternions,
        scales=scales,
        opacities=opacities,
        sh=sh,
    )


def test_encode_reuses_container_for_unchanged_artifacts() -> None:
    gaussians = _toy_gaussians()
    base_params = EncodingParams(
        profile="test",
        profile_version="1.0",
        scene={"name": "toy"},
        ops=[
            {
                "input_fields": ["sh"],
                "transforms": [
                    {"write_file": {"type": "image", "image_codec": "jpeg", "coding_params": {"quality": 90}}},
                    {"write_file": {"type": "image", "image_codec": "png", "coding_params": {"compression_level": 3}}},
                ],
            }
        ],
    )
    container = SceneContainer(TensorByteStorage())
    encode_gaussians_to_memory(
        gaussians=gaussians,
        encoding_params=base_params,
        verbose=False,
        container=container,
    )
    manifest_before = copy.deepcopy(container.manifest_items())

    tweaked_params = copy.deepcopy(base_params)
    tweaked_params.ops[0]["transforms"][0]["write_file"]["coding_params"]["quality"] = 60

    encode_gaussians_to_memory(
        gaussians=gaussians,
        encoding_params=tweaked_params,
        verbose=False,
        container=container,
    )
    manifest_after = container.manifest_items()

    changed_keys = {key for key in manifest_after if manifest_before.get(key) != manifest_after.get(key)}
    assert changed_keys == {"container_meta.yaml", "sh.jpeg"}


def test_sog_lossless_roundtrip_exact() -> None:
    torch.manual_seed(0)
    num_gaussians = 32
    means = torch.randn((num_gaussians, 3), dtype=torch.float32)
    quaternions = torch.nn.functional.normalize(torch.randn((num_gaussians, 4), dtype=torch.float32), dim=-1)
    scales = torch.exp(torch.randn((num_gaussians, 3), dtype=torch.float32))
    opacities = torch.rand((num_gaussians, 1), dtype=torch.float32)
    sh = torch.randn((num_gaussians, 16, 3), dtype=torch.float32)

    original = Gaussians.from_tensor_components(
        means=means,
        quaternions=quaternions,
        scales=scales,
        opacities=opacities,
        sh=sh,
    )

    encoded = encode_gaussians_to_memory(
        original,
        output_format="SOG-lossless",
        verbose=False,
    )
    container = encoded.container

    reconstructed = decode_gaussians(
        container,
        "smurfx",
        verbose=False,
    )

    original_tensors = original.to_tensor_components()
    reconstructed_tensors = reconstructed.to_tensor_components()

    for name, expected in original_tensors.items():
        actual = reconstructed_tensors[name]
        if name == "opacities":
            actual = actual.squeeze(-1)
            expected = expected.squeeze(-1)
        assert_close(actual.cpu(), expected.cpu(), atol=0.0, rtol=0.0), f"{name} mismatch"


@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3])
def test_ply_formats_round_trip_any_sh_degree(tmp_path: Path, sh_degree: int) -> None:
    scene = random_scene(32, sh_degree=sh_degree, seed=sh_degree)
    for output_format, expected_sh in [
        ("3DGS-INRIA.ply", scene.sh.data),
        ("3DGS-INRIA-nosh.ply", scene.sh.data[:, :1]),
    ]:
        out = tmp_path / output_format
        encode_gaussians_to_path(scene, destination=out, output_format=output_format, verbose=False)
        # every .ply is read as 3DGS-INRIA.ply (what convert infers), including the nosh output
        decoded = decode_gaussians(out / "point_cloud.ply", "3DGS-INRIA.ply", verbose=False)
        assert_close(decoded.sh.data.cpu(), expected_sh, msg=output_format)
        assert_close(decoded.means.data.cpu(), scene.means.data, msg=output_format)


def test_format_that_can_write_avif_names_the_missing_extra_before_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """SOG-grid-covsym has AVIF among its best-of candidates: without pillow-heif the encode fails at once with
    the extra's name, instead of leaving AVIF out (the output would depend on the installation)."""
    monkeypatch.setitem(sys.modules, "pillow_heif", None)  # makes `import pillow_heif` raise ImportError
    register_avif.cache_clear()
    with pytest.raises(ImportError, match="--extra heif"):
        encode_gaussians_to_memory(random_scene(16), output_format="SOG-grid-covsym", verbose=False)
    register_avif.cache_clear()


def test_inria_ply_layout(tmp_path: Path) -> None:
    """The ply holds what other 3DGS tools expect: log scales, logit opacity, wxyz quaternions, f_rest channel-major;
    a ply in the reference property order, with normals, decodes to the same scene."""
    scene = random_scene(100)
    encode_gaussians_to_path(scene, destination=tmp_path, output_format="3DGS-INRIA.ply", verbose=False)
    vertex = PlyData.read(tmp_path / "point_cloud.ply")["vertex"].data
    expected = {  # property -> values
        **{axis: scene.means.data[:, i] for i, axis in enumerate("xyz")},
        **{f"f_dc_{c}": scene.sh.data[:, 0, c] for c in range(3)},
        **{f"f_rest_{c * 15 + k}": scene.sh.data[:, 1 + k, c] for c in range(3) for k in range(15)},
        "opacity": torch.logit(scene.opacities.data[:, 0]),
        **{f"scale_{i}": scene.scales.data[:, i].log() for i in range(3)},
        **{f"rot_{i}": scene.quaternions.data[:, i] for i in range(4)},  # w, x, y, z
    }
    assert sorted(vertex.dtype.names) == sorted(expected)
    for name, values in expected.items():
        assert_close(torch.from_numpy(vertex[name].copy()), values, rtol=1e-5, atol=1e-6, msg=name)

    names = ["x", "y", "z", "nx", "ny", "nz", *[n for n in expected if n.startswith("f_")], "opacity"]
    names += [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    reference = np.zeros(100, dtype=[(name, "<f4") for name in names])
    for name in expected:
        reference[name] = expected[name].numpy()
    PlyData([PlyElement.describe(reference, "vertex")]).write(tmp_path / "reference.ply")
    decoded = decode_gaussians(tmp_path / "reference.ply", "3DGS-INRIA.ply", verbose=False)
    for name, values in scene.to_tensor_components().items():
        assert_close(decoded.to_tensor_components()[name].cpu(), values, rtol=1e-5, atol=1e-6, msg=name)
