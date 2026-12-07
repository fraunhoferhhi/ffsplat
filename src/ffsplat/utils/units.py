"""Unit conversion helpers used across ffsplat."""

from __future__ import annotations

BYTES_PER_KILOBYTE = 1_000
BYTES_PER_MEGABYTE = 1_000_000


def bytes_to_megabytes(value: int | float) -> float:
    """Convert a byte count to decimal megabytes."""
    return float(value) / BYTES_PER_MEGABYTE
