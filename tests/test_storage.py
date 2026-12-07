import zipfile
from pathlib import Path

import pytest
import torch

from ffsplat.coding.scene_decoder import decode_gaussians, infer_input_format
from ffsplat.models.fields import Field
from ffsplat.models.operations import Operation
from ffsplat.models.transformations.io_ops import WriteFile
from ffsplat.storage import SceneContainer, TensorByteStorage, ingest_container, write_container_to_path


def _bytes_tensor(data: bytes, *, device: str | None = None) -> torch.Tensor:
    tensor = torch.tensor(list(data), dtype=torch.uint8)
    if device:
        tensor = tensor.to(device)
    return tensor


def test_roundtrip_cpu_bytes() -> None:
    storage = TensorByteStorage()
    container = SceneContainer(storage)

    payload = _bytes_tensor(b"abc")
    container.set("container_meta.yaml", payload)

    fetched = container.get("container_meta.yaml")
    assert torch.equal(fetched, payload)
    assert fetched.device.type == "cpu"
    assert container.size_bytes("container_meta.yaml") == 3
    assert container.list() == ["container_meta.yaml"]


def test_total_size_bytes() -> None:
    storage = TensorByteStorage()
    container = SceneContainer(storage)
    container.set("first.bin", _bytes_tensor(b"\x00\x01"))
    container.set("second.bin", _bytes_tensor(b"\x02"))

    assert container.total_size_bytes() == 3


@pytest.mark.gpu
def test_roundtrip_cuda_bytes() -> None:
    storage = TensorByteStorage()
    container = SceneContainer(storage)

    payload = _bytes_tensor(b"abc", device="cuda")
    container.set("cuda_bytes.bin", payload)

    fetched = container.get("cuda_bytes.bin")
    assert torch.equal(fetched, payload)
    assert fetched.is_cuda
    assert container.list() == ["cuda_bytes.bin"]
    assert storage.list() == ["cuda_bytes.bin"]

    fetched_cpu = container.get("cuda_bytes.bin", device="cpu")
    assert fetched_cpu.device.type == "cpu"
    assert torch.equal(fetched_cpu, _bytes_tensor(b"abc"))


def test_invalid_key_rejected() -> None:
    storage = TensorByteStorage()
    with pytest.raises(ValueError):
        storage.set("dir/escape.bin", _bytes_tensor(b"x"))
    with pytest.raises(ValueError):
        storage.set("..", _bytes_tensor(b"x"))


def test_empty_key_rejected() -> None:
    storage = TensorByteStorage()
    with pytest.raises(ValueError):
        storage.set("", _bytes_tensor(b"x"))


def test_ingest_container_lazy_reads(tmp_path: Path) -> None:
    source = tmp_path / "container"
    source.mkdir()
    (source / "container_meta.yaml").write_text("meta: 1")
    (source / "color.png").write_bytes(b"\x00\x01")

    container = ingest_container(source)
    assert set(container.list()) == {"container_meta.yaml", "color.png"}

    meta_bytes = container.get("container_meta.yaml", device="cpu").cpu().numpy().tobytes()
    assert meta_bytes == b"meta: 1"

    color_bytes = container.get("color.png").cpu().numpy().tobytes()
    assert color_bytes == b"\x00\x01"


def test_ingest_container_requires_meta(tmp_path: Path) -> None:
    source = tmp_path / "missing_meta"
    source.mkdir()
    with pytest.raises(FileNotFoundError):
        ingest_container(source)


def test_ingest_container_rejects_nested(tmp_path: Path) -> None:
    source = tmp_path / "nested"
    source.mkdir()
    (source / "inner").mkdir()
    (source / "container_meta.yaml").write_text("meta: 1")
    with pytest.raises(ValueError):
        ingest_container(source)


def test_write_container_to_path(tmp_path: Path) -> None:
    storage = TensorByteStorage()
    container = SceneContainer(storage)
    container.set("container_meta.yaml", _bytes_tensor(b"meta: 1"))
    container.set("color.png", _bytes_tensor(b"\x00\x01"))

    target = tmp_path / "out"
    write_container_to_path(container, target)
    assert (target / "container_meta.yaml").read_text() == "meta: 1"
    assert (target / "color.png").read_bytes() == b"\x00\x01"
    with pytest.raises(FileExistsError):  # a second write would mix the two scenes' files
        write_container_to_path(container, target)
    (tmp_path / "empty").mkdir()
    write_container_to_path(container, tmp_path / "empty")


def test_scene_container_clone_and_digest() -> None:
    storage = TensorByteStorage()
    container = SceneContainer(storage)
    container.set("payload.bin", _bytes_tensor(b"\x01\x02"))
    container.update_manifest("payload.bin", "fingerprint", 2)

    clone = container.clone()
    assert clone.list() == ["payload.bin"]
    assert torch.equal(clone.get("payload.bin"), _bytes_tensor(b"\x01\x02"))
    assert clone.total_size_bytes() == container.total_size_bytes()
    assert clone.manifest_digest() == container.manifest_digest()

    clone.set("payload.bin", _bytes_tensor(b"\x01\x02\x03"))
    clone.update_manifest("payload.bin", "changed", 3)
    assert clone.manifest_digest() != container.manifest_digest()


def test_infer_input_format(tmp_path: Path) -> None:
    """What convert, eval and the other readers assume when --input-format is not given."""
    (tmp_path / "scene.ply").write_bytes(b"ply\n")
    for name in ("scene.sog-xt", "archive-without-suffix"):
        with zipfile.ZipFile(tmp_path / name, "w") as archive:
            archive.writestr("meta.json", "{}")
    for name, meta_file, text in [
        ("published", "meta.json", "{}"),
        ("smurfx", "container_meta.yaml", "container_identifier: smurfx\n"),
        ("other_yaml", "container_meta.yaml", "container_identifier: other\n"),
    ]:
        (tmp_path / name).mkdir()
        (tmp_path / name / meta_file).write_text(text)
    (tmp_path / "empty").mkdir()

    def inferred(name: str) -> str | None:
        return infer_input_format(tmp_path / name)

    assert inferred("scene.ply") == "3DGS-INRIA.ply"
    assert inferred("scene.sog-xt") == inferred("archive-without-suffix") == "SOG-XT"
    assert inferred("published") == "SOG-XT"
    assert inferred("smurfx") == inferred("other_yaml") == "smurfx"  # the decoder reads any container_meta.yaml
    assert inferred("empty") is None
    with pytest.raises(FileNotFoundError, match="missing"):
        inferred("missing")
    with pytest.raises(FileNotFoundError, match="missing"):  # finetune and compact decode their --input this way
        decode_gaussians(tmp_path / "missing")


def test_tensor_storage_encoding_profile_avoids_disk(monkeypatch) -> None:
    container = SceneContainer(TensorByteStorage())

    writes: list[Path] = []

    def _fail_write_bytes(self: Path, data: bytes) -> None:  # pragma: no cover - helper inlined for clarity
        writes.append(self)
        raise AssertionError(f"Unexpected disk write to {self}")

    monkeypatch.setattr(Path, "write_bytes", _fail_write_bytes)

    field = Field.from_tensor(torch.randint(0, 255, (4, 4, 3), dtype=torch.uint8), field_name="color")
    write_params = {"type": "image", "image_codec": "png", "coding_params": {}, "base_path": None}
    op = Operation(input_fields={"color": field}, params={"write_file": write_params})
    WriteFile.apply(params=write_params, parentOp=op, container=container, verbose=False)

    assert container.list() == ["color.png"]
    stored = container.get("color.png", device="cpu")
    assert stored.dtype == torch.uint8
    assert stored.numel() > 0
    assert writes == []
