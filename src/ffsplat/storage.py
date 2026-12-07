from __future__ import annotations

import builtins
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor

DeviceLike = str | torch.device


def _validate_key(raw: str) -> str:
    """Return a simple key and fail fast on unexpected characters."""
    if not raw:
        raise ValueError("Storage key cannot be empty.")
    if "/" in raw or ".." in raw:
        raise ValueError(f"Storage key contains unsupported characters: {raw!r}")
    return raw


@runtime_checkable
class ByteStorage(Protocol):
    """Protocol for single-threaded byte storage backed by torch tensors."""

    def get(self, key: str, *, device: DeviceLike | None = None) -> Tensor:
        """Return the bytes for `key` as a 1-D torch.uint8 tensor."""

    def set(self, key: str, data: Tensor) -> None:
        """Persist `data` under `key`. Data must be 1-D torch.uint8."""

    def list(self) -> builtins.list[str]:
        """List stored keys."""

    def size_bytes(self, key: str) -> int:
        """Return the number of bytes stored for `key`."""


class TensorByteStorage(ByteStorage):
    """In-memory ByteStorage backed by a dict of torch tensors."""

    def __init__(self) -> None:
        self._data: dict[str, Tensor] = {}

    def get(self, key: str, *, device: DeviceLike | None = None) -> Tensor:
        normalized = _validate_key(key)
        try:
            tensor = self._data[normalized]
        except KeyError as exc:  # pragma: no cover - mirrors dict behavior
            raise KeyError(key) from exc

        if device is None:
            return tensor.clone()

        return tensor.to(device=device, non_blocking=True)

    def set(self, key: str, data: Tensor) -> None:
        normalized = _validate_key(key)
        if data.dtype is not torch.uint8:
            raise TypeError(f"Expected torch.uint8 tensor, received {data.dtype}")
        if data.dim() != 1:
            raise ValueError(f"Byte tensors must be 1-D, received shape {tuple(data.shape)}")

        # clone to detach from upstream graphs and ensure contiguous storage
        stored = data.detach().clone()
        if not stored.is_contiguous():
            stored = stored.contiguous()

        self._data[normalized] = stored

    def list(self) -> builtins.list[str]:
        return sorted(self._data.keys())

    def size_bytes(self, key: str) -> int:
        normalized = _validate_key(key)
        try:
            tensor = self._data[normalized]
        except KeyError as exc:  # pragma: no cover - mirrors dict behavior
            raise KeyError(key) from exc
        return int(tensor.numel())


@dataclass(slots=True)
class ManifestEntry:
    fingerprint: str | None
    size_bytes: int


@dataclass(slots=True)
class SceneContainer:
    """Lightweight view over a ByteStorage."""

    storage: ByteStorage
    _manifest: dict[str, ManifestEntry] = field(default_factory=dict)

    def key(self, rel: str) -> str:
        """Return the storage key for the relative path."""
        return _validate_key(rel)

    def get(self, rel: str, *, device: DeviceLike | None = None) -> Tensor:
        return self.storage.get(self.key(rel), device=device)

    def set(self, rel: str, data: Tensor) -> None:
        self.storage.set(self.key(rel), data)

    def list(self) -> builtins.list[str]:
        return self.storage.list()

    def size_bytes(self, rel: str) -> int:
        return self.storage.size_bytes(self.key(rel))

    def update_manifest(self, rel: str, fingerprint: str | None, size_bytes: int) -> None:
        self._manifest[self.key(rel)] = ManifestEntry(fingerprint=fingerprint, size_bytes=size_bytes)

    def manifest_entry(self, rel: str) -> ManifestEntry | None:
        return self._manifest.get(self.key(rel))

    def manifest_items(self) -> dict[str, ManifestEntry]:
        return dict(self._manifest)

    def total_size_bytes(self) -> int:
        """Compute the total byte size of all artifacts in the container."""
        return sum(self.size_bytes(key) for key in self.list())

    def manifest_digest(self) -> str:
        """Return a stable digest covering all manifest entries."""
        hasher = sha256()
        for key in sorted(self._manifest):
            entry = self._manifest[key]
            hasher.update(key.encode("utf-8"))
            fingerprint = entry.fingerprint or ""
            hasher.update(fingerprint.encode("utf-8"))
            hasher.update(str(entry.size_bytes).encode("ascii"))
        return hasher.hexdigest()

    def clone(self) -> SceneContainer:
        """Create an in-memory copy of the container, including manifest metadata."""
        clone_storage = TensorByteStorage()
        clone_container = SceneContainer(clone_storage)
        for key in self.list():
            data = self.get(key, device="cpu")
            clone_container.set(key, data)
            entry = self._manifest.get(key)
            if entry is not None:
                clone_container.update_manifest(key, entry.fingerprint, entry.size_bytes)
        return clone_container

    def manifest_should_skip(self, rel: str, fingerprint: str) -> bool:
        normalized = self.key(rel)
        entry = self._manifest.get(normalized)
        if entry is None or entry.fingerprint != fingerprint:
            return False
        try:
            current_size = self.storage.size_bytes(normalized)
        except (FileNotFoundError, KeyError):
            return False
        return current_size == entry.size_bytes

    def get_with_signature(
        self,
        rel: str,
        *,
        device: DeviceLike | None = "cpu",
    ) -> tuple[Tensor, str, int]:
        normalized = self.key(rel)
        tensor = self.storage.get(normalized, device=device)
        entry = self._manifest.get(normalized)
        size_bytes = int(tensor.numel())
        fingerprint: str
        if entry is not None and entry.fingerprint is not None and entry.size_bytes == size_bytes:
            fingerprint = entry.fingerprint
        else:
            fingerprint = _hash_bytes(tensor)
            self._manifest[normalized] = ManifestEntry(fingerprint=fingerprint, size_bytes=size_bytes)
        return tensor, fingerprint, size_bytes


def _bytes_to_tensor(data: bytes) -> Tensor:
    import numpy as np

    return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())


def tensor_to_bytes(tensor: Tensor) -> bytes:
    """Serialize a tensor's raw bytes. `tobytes()` already copies, so no `copy=True`."""
    cpu = tensor.detach().to("cpu")
    if not cpu.is_contiguous():
        cpu = cpu.contiguous()
    return cpu.numpy().tobytes()


def _hash_bytes(tensor: Tensor) -> str:
    return sha256(tensor_to_bytes(tensor)).hexdigest()


class FolderByteStorage(ByteStorage):
    """ByteStorage backed by an on-disk folder."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise ValueError(f"Expected directory for container, received: {root}")

        self._root = root
        self._data: dict[str, Tensor] = {}
        self._known_keys: set[str] = set()

        for entry in sorted(root.iterdir()):
            if entry.is_dir():
                raise ValueError(f"Nested directories are not supported in containers: {entry}")
            self._known_keys.add(_validate_key(entry.name))

        if not {"container_meta.yaml", "meta.json"} & self._known_keys:
            raise FileNotFoundError(f"{root} has neither meta.json nor container_meta.yaml")

    def _maybe_load(self, key: str) -> Tensor:
        try:
            tensor = self._data[key]
        except KeyError:
            path = self._root / key
            if not path.is_file():
                raise FileNotFoundError(f"Container file {path} is missing") from None
            tensor = _bytes_to_tensor(path.read_bytes())
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            self._data[key] = tensor
        return tensor

    def get(self, key: str, *, device: DeviceLike | None = None) -> Tensor:
        normalized = _validate_key(key)
        tensor = self._maybe_load(normalized)
        if device is None:
            return tensor.clone()
        return tensor.to(device=device, non_blocking=True)

    def set(self, key: str, data: Tensor) -> None:
        normalized = _validate_key(key)
        if data.dtype is not torch.uint8:
            raise TypeError(f"Expected torch.uint8 tensor, received {data.dtype}")
        if data.dim() != 1:
            raise ValueError(f"Byte tensors must be 1-D, received shape {tuple(data.shape)}")
        stored = data.detach().clone()
        if not stored.is_contiguous():
            stored = stored.contiguous()
        self._data[normalized] = stored
        self._known_keys.add(normalized)

    def list(self) -> builtins.list[str]:
        return sorted(self._known_keys)

    def size_bytes(self, key: str) -> int:
        normalized = _validate_key(key)
        tensor = self._maybe_load(normalized)
        return int(tensor.numel())


def ingest_container(path: Path) -> SceneContainer:
    if path.is_dir():
        return SceneContainer(FolderByteStorage(path))

    from .containers.archive import load_archive_container

    return load_archive_container(path)


def write_container_to_path(container: SceneContainer, root: Path) -> None:
    """Write the container's files into `root`, a new or empty folder: files already there would mix into the scene."""
    if root.is_dir() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty; remove it or write to another path")
    root.mkdir(parents=True, exist_ok=True)
    for key in container.list():
        target = root / key
        data = container.get(key, device="cpu")
        target.write_bytes(tensor_to_bytes(data))
