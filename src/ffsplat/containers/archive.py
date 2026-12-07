"""Read and write deterministic stored ZIP scene containers."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import torch

from ..storage import SceneContainer, TensorByteStorage, tensor_to_bytes


def load_archive_container(archive_path: Path) -> SceneContainer:
    """Load a stored ZIP archive into an in-memory scene container."""
    container = SceneContainer(TensorByteStorage())
    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            if not member.is_dir():
                container.set(
                    member.filename, torch.frombuffer(bytearray(archive.read(member.filename)), dtype=torch.uint8)
                )
    return container


def write_archive_container(container: SceneContainer, destination: Path) -> Path:
    """Write all container assets as a deterministic stored ZIP archive."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, mode="w", compression=ZIP_STORED) as archive:
        for key in container.list():
            member = ZipInfo(key, date_time=(1980, 1, 1, 0, 0, 0))
            member.compress_type = ZIP_STORED
            member.external_attr = 0o100644 << 16
            archive.writestr(member, tensor_to_bytes(container.get(key, device="cpu")))
    return destination
