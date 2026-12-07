from __future__ import annotations

import builtins
import os
import sys
from types import SimpleNamespace

import pytest

from ffsplat.cli import __main__ as root_cli


def _run_root(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["ffsplat", *args], raising=False)
    root_cli.main()


def test_root_sets_default_torch_cpp_log_level_before_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORCH_CPP_LOG_LEVEL", raising=False)

    captured_argv: list[list[str]] = []
    real_import = builtins.__import__

    def patched_import(name, globals_=None, locals_=None, fromlist=(), level=0):
        if name == "ffsplat.cli.compare":
            assert os.environ["TORCH_CPP_LOG_LEVEL"] == "ERROR"

            def stub_main() -> None:
                captured_argv.append(list(sys.argv))

            return SimpleNamespace(main=stub_main)
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", patched_import)
    _run_root(monkeypatch, ["compare", "--some-arg"])

    assert captured_argv == [["ffsplat compare", "--some-arg"]]


def test_root_allows_overriding_torch_cpp_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_CPP_LOG_LEVEL", "INFO")

    real_import = builtins.__import__

    def patched_import(name, globals_=None, locals_=None, fromlist=(), level=0):
        if name == "ffsplat.cli.compare":
            assert os.environ["TORCH_CPP_LOG_LEVEL"] == "WARNING"
            return SimpleNamespace(main=lambda: None)
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", patched_import)
    _run_root(monkeypatch, ["--torch-cpp-log-level", "WARNING", "compare"])


def test_root_exits_with_hint_when_cuda_extra_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    real_version = root_cli._metadata.version

    def version_without_cupy(name: str) -> str:
        if name.startswith("cupy-"):
            raise root_cli._metadata.PackageNotFoundError(name)
        return real_version(name)

    monkeypatch.setattr(root_cli._metadata, "version", version_without_cupy)
    with pytest.raises(SystemExit) as excinfo:
        _run_root(monkeypatch, ["compare"])
    assert "uv run --extra cu13 ffsplat" in str(excinfo.value.code)
