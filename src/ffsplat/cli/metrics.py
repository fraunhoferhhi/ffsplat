"""Centralized metric specifications for CLI outputs.

This module provides a single authoritative registry of metric definitions
used by eval, convert report, and compare table outputs.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..utils.units import bytes_to_megabytes


@dataclass(frozen=True)
class MetricSpec:
    """Specification for a display metric."""

    key: str
    label: str
    precision: int
    higher_is_better: bool

    @property
    def arrow(self) -> str:
        return "↑" if self.higher_is_better else "↓"

    def format_label_with_arrow(self) -> str:
        return f"{self.arrow} {self.label}"

    def format_value(self, value: float | None) -> str:
        if value is None:
            return "n/a"
        if self.key == "size_bytes":
            return f"{bytes_to_megabytes(value):.{self.precision}f}"
        return f"{value:.{self.precision}f}"

    def is_improvement(self, delta: float) -> bool:
        """Return True if delta represents an improvement."""
        return delta > 0 if self.higher_is_better else delta < 0

    def is_regression(self, delta: float) -> bool:
        """Return True if delta represents a regression."""
        return delta < 0 if self.higher_is_better else delta > 0


# Registry of known metrics with their display specifications
_METRIC_SPECS: dict[str, MetricSpec] = {
    "size_bytes": MetricSpec(key="size_bytes", label="Size (MB)", precision=3, higher_is_better=False),
    "psnr": MetricSpec(key="psnr", label="PSNR", precision=3, higher_is_better=True),
    "ssim": MetricSpec(key="ssim", label="SSIM", precision=5, higher_is_better=True),
    "lpips": MetricSpec(key="lpips", label="LPIPS", precision=5, higher_is_better=False),
    "dreamsim": MetricSpec(key="dreamsim", label="DreamSim", precision=5, higher_is_better=False),
    "dreamsim_frp": MetricSpec(key="dreamsim_frp", label="DreamSim-FRP", precision=5, higher_is_better=False),
}

# Canonical ordering for metrics when displaying
METRIC_DISPLAY_ORDER: tuple[str, ...] = ("size_bytes", "psnr", "ssim", "lpips", "dreamsim", "dreamsim_frp")


def get_metric_spec(key: str) -> MetricSpec:
    """Get the metric spec for a key, returning a default if unknown."""
    if key in _METRIC_SPECS:
        return _METRIC_SPECS[key]
    # Default: higher is better, 4 decimal precision
    return MetricSpec(key=key, label=key, precision=4, higher_is_better=True)


def get_ordered_metrics(*metric_dicts: dict[str, float]) -> list[str]:
    """Return metric keys in canonical display order, including any extras."""
    seen: dict[str, None] = {}
    # First add known metrics in order
    for key in METRIC_DISPLAY_ORDER:
        if any(key in metrics for metrics in metric_dicts):
            seen.setdefault(key, None)
    # Then add any unknown metrics alphabetically
    for metrics in metric_dicts:
        for key in sorted(metrics.keys()):
            seen.setdefault(key, None)
    return list(seen.keys())


def format_metric_value(key: str, value: float | None) -> str:
    """Format a metric value using its spec."""
    return get_metric_spec(key).format_value(value)


def format_metric_label(key: str, *, with_arrow: bool = True) -> str:
    """Format a metric label, optionally with direction arrow."""
    spec = get_metric_spec(key)
    if with_arrow:
        return spec.format_label_with_arrow()
    return spec.label


def is_improvement(key: str, delta: float) -> bool:
    """Check if a delta represents an improvement for a given metric."""
    return get_metric_spec(key).is_improvement(delta)


def is_regression(key: str, delta: float) -> bool:
    """Check if a delta represents a regression for a given metric."""
    return get_metric_spec(key).is_regression(delta)
