from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from ffsplat.models.fields import Field
from ffsplat.models.operations import Operation
from ffsplat.models.transformations.io_ops import ReadFile, WriteFile
from ffsplat.storage import SceneContainer, TensorByteStorage


class CountingStorage(TensorByteStorage):
    def __init__(self) -> None:
        super().__init__()
        self.set_calls: list[str] = []

    def set(self, key: str, data: torch.Tensor) -> None:
        self.set_calls.append(key)
        super().set(key, data)


def _make_field(name: str, *, shape: tuple[int, int, int]) -> Field:
    tensor = torch.randint(0, 255, shape, dtype=torch.uint8)
    return Field.from_tensor(tensor, field_name=name)


def _make_float_field(name: str, tensor: torch.Tensor) -> Field:
    return Field.from_tensor(tensor.to(torch.float32), field_name=name)


def test_write_file_image_populates_container(tmp_path: Path) -> None:
    field = _make_field("color", shape=(4, 4, 3))
    write_params = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": str(tmp_path)}
    op = Operation(input_fields={"color": field}, params={"write_file": write_params})
    container = SceneContainer(TensorByteStorage())

    _, updates = WriteFile.apply(
        params=write_params,
        parentOp=op,
        container=container,
        verbose=False,
    )

    assert container.list() == ["color.png"]
    stored = container.get("color.png", device="cpu")
    assert stored.dtype == torch.uint8
    assert stored.numel() > 0
    assert (tmp_path / "color.png").exists()
    assert updates[0]["transforms"][0]["read_file"]["file_path"] == "color.png"


def test_script_without_main_guard_writes_oxipng_optimised_pngs(tmp_path: Path) -> None:
    """PNG optimisation runs in the calling process, so a script without an ``if __name__ == "__main__":`` guard can
    encode SOG-grid-png or SOG-grid-covsym (a spawn process pool re-ran the script in every worker and failed)."""
    script = tmp_path / "write_pngs.py"
    script.write_text(
        "import torch\n"
        "from ffsplat.models.fields import Field\n"
        "from ffsplat.models.operations import Operation\n"
        "from ffsplat.models.transformations.io_ops import WriteFile\n"
        "from ffsplat.storage import SceneContainer, TensorByteStorage\n"
        "fields = {n: Field.from_tensor(torch.zeros((8, 8, 3), dtype=torch.uint8), field_name=n) for n in 'ab'}\n"
        "params = {'type': 'image', 'image_codec': 'png', 'coding_params': {}, 'base_path': None,\n"
        "          'oxipng': {'level': 2, 'zopfli_iterations': 1}}\n"
        "op = Operation(input_fields=fields, params={'write_file': params})\n"
        "container = SceneContainer(TensorByteStorage())\n"
        "WriteFile.apply(params=params, parentOp=op, container=container, verbose=False)\n"
        "print(container.list())\n"
    )
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=120)  # noqa: S603
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "['a.png', 'b.png']"


def test_write_file_sog_xt_metadata_populates_container(tmp_path: Path) -> None:
    active_mask = _make_float_field(
        "active_mask",
        torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]], dtype=torch.float32),
    )
    means = _make_float_field("means", torch.zeros((4, 3), dtype=torch.float32))
    scales = _make_float_field("scales", torch.zeros((2, 2, 3), dtype=torch.float32))
    opacities = _make_float_field("opacities", torch.zeros((2, 2, 1), dtype=torch.float32))
    quaternions = _make_float_field("quaternions", torch.zeros((2, 2, 4), dtype=torch.float32))
    sh0 = _make_float_field("f_dc", torch.zeros((2, 2, 3), dtype=torch.float32))
    shn_centroids = _make_float_field("f_rest_centroids", torch.zeros((6, 10, 3), dtype=torch.float32))
    write_params = {
        "type": "metadata",
        "profile": "playcanvas-sog-xt",
        "base_path": str(tmp_path),
        "file_path": "meta.json",
    }
    op = Operation(
        input_fields={
            "active_mask": active_mask,
            "means": means,
            "scales": scales,
            "opacities": opacities,
            "quaternions": quaternions,
            "f_dc": sh0,
            "f_rest_centroids": shn_centroids,
        },
        params={"write_file": write_params},
    )
    container = SceneContainer(TensorByteStorage())

    WriteFile.apply(
        params=write_params,
        parentOp=op,
        container=container,
        decoding_ops=[
            {
                "input_fields": ["means"],
                "transforms": [{"simple_quantize": {"min_values": [1.0, 2.0, 3.0], "max_values": [4.0, 5.0, 6.0]}}],
            },
            {
                "input_fields": ["opacities"],
                "transforms": [{"simple_quantize": {"min_values": [0.1], "max_values": [0.9]}}],
            },
            {
                "input_fields": ["scales"],
                "transforms": [{"simple_quantize": {"min_values": [0.2, 0.3, 0.4], "max_values": [1.2, 1.3, 1.4]}}],
            },
            {
                "input_fields": ["quaternions"],
                "transforms": [
                    {"simple_quantize": {"min_values": [-1.0, -1.0, -1.0, -1.0], "max_values": [1.0, 1.0, 1.0, 1.0]}}
                ],
            },
            {
                "input_fields": ["f_dc"],
                "transforms": [{"simple_quantize": {"min_values": [0.0, 0.0, 0.0], "max_values": [1.0, 1.0, 1.0]}}],
            },
            {
                "input_fields": ["f_rest_centroids"],
                "transforms": [
                    {
                        "simple_quantize": {
                            "min_values": [0.0] * 45,
                            "max_values": [1.0] * 45,
                        }
                    }
                ],
            },
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "active_mask", "file_path": "active_mask.webp"}}],
            },
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "means_bytes_0", "file_path": "means_bytes_0.webp"}}],
            },
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "means_bytes_1", "file_path": "means_bytes_1.webp"}}],
            },
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "opacities", "file_path": "opacities.webp"}}],
            },
            {"input_fields": [], "transforms": [{"read_file": {"field_name": "scales", "file_path": "scales.webp"}}]},
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "quaternions", "file_path": "quaternions.webp"}}],
            },
            {"input_fields": [], "transforms": [{"read_file": {"field_name": "f_dc", "file_path": "f_dc.webp"}}]},
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "f_rest_centroids", "file_path": "f_rest_centroids.webp"}}],
            },
            {
                "input_fields": [],
                "transforms": [{"read_file": {"field_name": "f_rest_labels", "file_path": "f_rest_labels.webp"}}],
            },
        ],
        verbose=False,
    )

    stored = container.get("meta.json", device="cpu").numpy().tobytes()
    metadata = json.loads(stored.decode("utf-8"))
    assert metadata["version"] == 1
    assert metadata["format"] == "sog-xt"
    assert metadata["count"] == 2
    assert metadata["gridSide"] == 2
    assert metadata["means"]["files"] == ["means_bytes_0.webp", "means_bytes_1.webp"]
    assert metadata["mask"]["files"] == ["active_mask.webp"]
    assert metadata["quats"]["files"] == ["quaternions.webp"]
    assert metadata["shN"]["coeffs"] == 15
    assert metadata["shN"]["centroidSide"] == 2
    assert metadata["shN"]["files"] == ["f_rest_centroids.webp", "f_rest_labels.webp"]


def test_write_file_metadata_rejects_an_unknown_profile() -> None:
    params = {"type": "metadata", "profile": "playcanvas-sogxt", "base_path": None}
    op = Operation(input_fields={}, params={"write_file": params})
    with pytest.raises(ValueError, match="Unknown metadata profile: playcanvas-sogxt"):
        WriteFile.apply(params=params, parentOp=op, container=SceneContainer(TensorByteStorage()), verbose=False)


def test_write_file_manifest_skip_image() -> None:
    storage = CountingStorage()
    container = SceneContainer(storage)
    write_params = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": None}

    field_first = _make_field("color", shape=(4, 4, 3))
    op_first = Operation(input_fields={"color": field_first}, params={"write_file": write_params})
    WriteFile.apply(params=write_params, parentOp=op_first, container=container, verbose=False)

    assert storage.set_calls == ["color.png"]
    entry_initial = container.manifest_entry("color.png")
    assert entry_initial is not None

    field_repeat = Field.from_tensor(field_first.data.clone(), field_name="color")
    op_repeat = Operation(input_fields={"color": field_repeat}, params={"write_file": write_params})
    WriteFile.apply(params=write_params, parentOp=op_repeat, container=container, verbose=False)

    assert storage.set_calls == ["color.png"]
    entry_repeat = container.manifest_entry("color.png")
    assert entry_repeat is entry_initial


def test_write_file_manifest_updates_on_change() -> None:
    storage = CountingStorage()
    container = SceneContainer(storage)
    write_params = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": None}

    field_first = _make_field("color", shape=(4, 4, 3))
    op_first = Operation(input_fields={"color": field_first}, params={"write_file": write_params})
    WriteFile.apply(params=write_params, parentOp=op_first, container=container, verbose=False)

    entry_initial = container.manifest_entry("color.png")
    assert entry_initial is not None

    mutated_tensor = torch.bitwise_xor(field_first.data.clone(), torch.tensor(1, dtype=torch.uint8))
    field_mutated = Field.from_tensor(mutated_tensor, field_name="color")
    op_mutated = Operation(input_fields={"color": field_mutated}, params={"write_file": write_params})
    WriteFile.apply(params=write_params, parentOp=op_mutated, container=container, verbose=False)

    assert storage.set_calls == ["color.png", "color.png"]
    entry_updated = container.manifest_entry("color.png")
    assert entry_updated is not None
    assert entry_updated is not entry_initial
    assert entry_updated.fingerprint != entry_initial.fingerprint


def test_write_file_manifest_skip_still_mirrors_disk(tmp_path: Path) -> None:
    storage = CountingStorage()
    container = SceneContainer(storage)

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    field = _make_field("color", shape=(4, 4, 3))

    params_first = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": str(first_dir)}
    op_first = Operation(input_fields={"color": field}, params={"write_file": params_first})
    WriteFile.apply(params=params_first, parentOp=op_first, container=container, verbose=False)

    first_file = first_dir / "color.png"
    assert first_file.exists()
    first_bytes = first_file.read_bytes()

    params_second = {
        "type": "image",
        "image_codec": "png",
        "coding_params": {},
        "base_path": str(second_dir),
    }
    field_repeat = Field.from_tensor(field.data.clone(), field_name="color")
    op_second = Operation(input_fields={"color": field_repeat}, params={"write_file": params_second})
    WriteFile.apply(params=params_second, parentOp=op_second, container=container, verbose=False)

    assert storage.set_calls == ["color.png"]
    second_file = second_dir / "color.png"
    assert second_file.exists()
    assert second_file.read_bytes() == first_bytes


def test_write_and_read_codebook_png_round_trip(tmp_path: Path) -> None:
    components, codewords = 3, 256
    pattern = torch.arange(components * codewords * 4, dtype=torch.uint8).view(components, codewords, 4)
    field = Field.from_tensor(pattern, field_name="codebook")

    write_params = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": str(tmp_path)}
    write_op = Operation(input_fields={"codebook": field}, params={"write_file": write_params})
    container = SceneContainer(TensorByteStorage())

    WriteFile.apply(
        params=write_params,
        parentOp=write_op,
        container=container,
        verbose=False,
    )

    saved_path = tmp_path / "codebook.png"
    assert saved_path.exists()

    read_params = {
        "file_path": "codebook.png",
        "type": "image",
        "image_codec": "png",
        "field_name": "codebook",
    }
    read_op = Operation(input_fields={}, params={"read_file": read_params})
    loaded_from_container, _ = ReadFile.apply(
        params=read_params,
        parentOp=read_op,
        container=container,
        verbose=False,
    )

    container_tensor = loaded_from_container["codebook"].data.cpu()
    assert container_tensor.shape == pattern.shape
    assert torch.equal(container_tensor, pattern)

    read_params_disk = {
        "file_path": str(saved_path),
        "type": "image",
        "image_codec": "png",
        "field_name": "codebook",
    }
    read_op_disk = Operation(input_fields={}, params={"read_file": read_params_disk})
    loaded_from_disk, _ = ReadFile.apply(
        params=read_params_disk,
        parentOp=read_op_disk,
        container=None,
        verbose=False,
    )

    disk_tensor = loaded_from_disk["codebook"].data
    assert disk_tensor.shape == pattern.shape
    assert torch.equal(disk_tensor, pattern)
