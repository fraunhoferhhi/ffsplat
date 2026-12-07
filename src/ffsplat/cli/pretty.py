"""Small terminal helpers for CLI output."""

from __future__ import annotations

import os
import sys
from typing import TextIO

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

FG_GREEN = "\033[32m"
FG_RED = "\033[31m"
FG_YELLOW = "\033[33m"
FG_CYAN = "\033[36m"
FG_GRAY = "\033[90m"


def color_enabled(stream: TextIO | None = None) -> bool:
    stream = stream or sys.stdout
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def style(text: str, *, fg: str | None = None, bold: bool = False, dim: bool = False, enabled: bool) -> str:
    if not enabled:
        return text
    parts: list[str] = []
    if bold:
        parts.append(BOLD)
    if dim:
        parts.append(DIM)
    if fg:
        parts.append(fg)
    if not parts:
        return text
    return "".join(parts) + text + RESET


def format_float(value: float | None, *, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def format_size_mb(value_bytes: int | None) -> str:
    if value_bytes is None:
        return "n/a"
    from ..utils.units import bytes_to_megabytes

    return f"{bytes_to_megabytes(value_bytes):.3f}"


def format_ratio(baseline_bytes: int | None, target_bytes: int | None) -> str:
    if baseline_bytes is None or target_bytes in (None, 0):
        return "n/a"
    ratio = baseline_bytes / target_bytes
    return f"{ratio:.2f}:1"


def format_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    return f"{seconds:.1f}s"
