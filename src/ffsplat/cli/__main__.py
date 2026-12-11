"""ffsplat command-line entry point.

This module provides a single ``ffsplat`` executable that in turn dispatches
to the individual sub-command implementations that already live in
``ffsplat.cli.*`` (``convert``, ``view``, ``live``, ``eval`` …).

We refrain from recreating the full argument definitions here because the
sub-modules already expose a fully-featured ``main()`` function that sets up
their own argument parser.  Re-implementing those arguments in this file
would lead to duplication that is hard to keep in sync and easy to break.

Instead we implement a *minimal* dispatcher: the first positional argument
determines which sub-command should be executed.  Everything that follows is
forwarded unchanged to the respective ``main()`` function by manipulating
``sys.argv`` before the call.

Examples
--------
>>> ffsplat convert --input scene.ply --output scene.sog --output-format SOG-web-png

>>> ffsplat view --input scene.ply
"""

from __future__ import annotations

import importlib.metadata as _metadata
import os
import sys
from textwrap import dedent

from ..errors import UsageError

# In pipeline order, then the tools for format experiments.
COMMANDS = {
    "compact": ("ffsplat.cli.compact", "Prune a trained scene to a primitive budget."),
    "convert": ("ffsplat.cli.convert", "Convert a scene from one format to another."),
    "finetune": ("ffsplat.cli.finetune", "Fine-tune a scene into SOG-XT against its training images."),
    "eval": ("ffsplat.cli.eval", "Render the test views of a dataset and report quality and size."),
    "view": ("ffsplat.cli.view", "Interactive viewer for a scene in any readable format."),
    "html": ("ffsplat.cli.html", "Write a web viewer (WebGPU and WebGL2) for a SOG-XT scene."),
    "live": ("ffsplat.cli.live", "Browser UI: change the parameters of a format, re-encode and compare."),
    "compare": ("ffsplat.cli.compare", "Encode one scene with several formats and evaluate each."),
    "sweep": ("ffsplat.cli.sweep", "Encode one scene over several values of an operation parameter."),
    "ablate-format": ("ffsplat.cli.ablate_format", "Ablation ladder or leave-one-out of a format."),
    "ablate-codebook": ("ffsplat.cli.ablate_codebook", "Lower the codebook size of one attribute at a time."),
    "analyze": ("ffsplat.cli.analyze_field_swaps", "Swap single attributes for their encoded versions."),
}


def _usage() -> str:
    """Return a short usage string for the root command."""

    width = max(len(command) for command in COMMANDS)
    return "\n".join([
        "usage: ffsplat [options] <command> [...]",
        "",
        "Options",
        "-------",
        "  -h, --help                   Show this help and exit.",
        "  -V, --version                Show the version of ffsplat and exit.",
        "  --torch-cpp-log-level LEVEL  Set TORCH_CPP_LOG_LEVEL for PyTorch C++ logs (default: ERROR).",
        "",
        "Commands",
        "--------",
        *(f"  {command:<{width}}  {description}" for command, (_, description) in COMMANDS.items()),
        "",
        'Use "ffsplat <command> --help" for additional information.',
    ])


def _exit_unless_cuda_extra() -> None:
    """Exit with a hint unless the installed cupy matches torch's CUDA major (the cu12/cu13 extras)."""

    import torch

    cuda_major = torch.version.cuda.split(".")[0]  # ty: ignore[unresolved-attribute]  # None only on CPU builds
    try:
        _metadata.version(f"cupy-cuda{cuda_major}x")
    except _metadata.PackageNotFoundError:
        sys.exit(
            dedent(
                f"""
                ffsplat: error: torch is built for CUDA {cuda_major}, but cupy-cuda{cuda_major}x is not installed.
                Run ffsplat with the extra matching your CUDA toolkit's major version:
                  uv run --extra cu12 ffsplat ...
                  uv run --extra cu13 ffsplat ...
                A plain `uv run` syncs the environment without an extra. See "Install options" in docs/usage.md.
                """
            ).strip()
        )


def main() -> None:
    """Entry point that dispatches to *ffsplat* sub-commands."""

    if len(sys.argv) == 1:
        # Called without any arguments - show usage and exit.
        print(_usage())
        sys.exit(0)

    torch_cpp_log_level: str | None = None
    cmd_idx = 1
    while cmd_idx < len(sys.argv) and sys.argv[cmd_idx].startswith("-"):
        arg = sys.argv[cmd_idx]
        if arg in {"-h", "--help"}:
            print(_usage())
            sys.exit(0)
        if arg in {"-V", "--version"}:
            try:
                version = _metadata.version("ffsplat")
            except _metadata.PackageNotFoundError:
                version = "unknown"
            print(f"ffsplat {version}")
            sys.exit(0)
        if arg == "--torch-cpp-log-level":
            torch_cpp_log_level = sys.argv[cmd_idx + 1]
            cmd_idx += 2
            continue
        if arg.startswith("--torch-cpp-log-level="):
            torch_cpp_log_level = arg.split("=", 1)[1]
            cmd_idx += 1
            continue
        print(f"ffsplat: error: unknown option '{arg}'", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        sys.exit(1)

    if cmd_idx >= len(sys.argv):
        print(_usage())
        sys.exit(0)

    cmd = sys.argv[cmd_idx]
    if cmd not in COMMANDS:
        print(f"ffsplat: error: unknown command '{cmd}'", file=sys.stderr)
        print(_usage(), file=sys.stderr)
        sys.exit(1)

    if torch_cpp_log_level is None:
        os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
    else:
        os.environ["TORCH_CPP_LOG_LEVEL"] = torch_cpp_log_level

    _exit_unless_cuda_extra()

    # Re-write *sys.argv* so the sub-command sees the expected argv[0].
    # Example: ["ffsplat", "convert", "--input", ...] →
    #          ["ffsplat convert", "--input", ...]
    sys.argv = [f"ffsplat {cmd}", *sys.argv[cmd_idx + 1 :]]

    # Import lazily so that heavy dependencies of unrelated commands are not
    # loaded unless necessary.
    module_name, _ = COMMANDS[cmd]
    module = __import__(module_name, fromlist=["main"])

    if not hasattr(module, "main"):
        # This should never happen but fail gracefully.
        print(f"ffsplat: internal error: '{module_name}' has no 'main' function", file=sys.stderr)
        sys.exit(1)

    # Delegate execution. Errors the user fixes print one line, as argparse does, instead of a traceback.
    try:
        module.main()
    except UsageError as error:
        print(f"ffsplat {cmd}: error: {error}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":  # pragma: no cover - executed when run as a module
    main()
