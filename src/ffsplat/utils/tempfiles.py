"""Shared temporary directory management for ffsplat workflows."""

from __future__ import annotations

import atexit
import shutil
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path


class TempSceneStore:
    """Manage a root TemporaryDirectory for scene artefacts.

    Provides thread-safe helpers to create or reuse subdirectories inside the shared root.
    Intended for short-lived outputs produced during conversions, previews, or automation pipelines.
    """

    def __init__(self, *, prefix: str = "ffsplat_", cleanup: Callable[[], None] | None = None) -> None:
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = tempfile.TemporaryDirectory(prefix=prefix)
        self.root = Path(self._tmpdir.name)
        self._lock = threading.Lock()
        self._cleanup_cb = cleanup

    def subdir(self, *parts: str, clean: bool = False, create: bool = True) -> Path:
        """Return a deterministic subdirectory path within the store.

        When ``clean`` is True any existing directory (or file tree) at the location is removed first.
        When ``create`` is True the directory is created if missing.
        """
        path = self.root.joinpath(*parts)
        with self._lock:
            if clean and path.exists():
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            if create:
                path.mkdir(parents=True, exist_ok=True)
        return path

    def unique_subdir(self, prefix: str = "scene") -> Path:
        """Create and return a unique subdirectory within the store."""
        with self._lock:
            path = Path(tempfile.mkdtemp(prefix=f"{prefix}_", dir=self.root))
        return path

    def cleanup(self) -> None:
        tmpdir: tempfile.TemporaryDirectory[str] | None
        with self._lock:
            if self._tmpdir is not None:
                tmpdir = self._tmpdir
                self._tmpdir = None
            else:
                return
        if tmpdir is not None:
            tmpdir.cleanup()
        if self._cleanup_cb is not None:
            self._cleanup_cb()


_shared_store: TempSceneStore | None = None
_store_lock = threading.Lock()


def shared_temp_store() -> TempSceneStore:
    """Return the process-wide TempSceneStore used by live mode and automation pipelines."""
    global _shared_store
    with _store_lock:
        if _shared_store is None:
            _shared_store = TempSceneStore()
            atexit.register(_shared_store.cleanup)
        return _shared_store
