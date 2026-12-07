from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from statistics import mean
from typing import Any

from .context import ReportContext

CliRenderer = Callable[[list[dict[str, Any]]], list[str]]


class TransformStatsRegistry:
    def __init__(self) -> None:
        self._cli_renderers: dict[str, CliRenderer] = {}

    def register_cli(self, transform: str, renderer: CliRenderer) -> None:
        self._cli_renderers[transform] = renderer

    def cli_renderer(self, transform: str) -> CliRenderer | None:
        return self._cli_renderers.get(transform)


_REGISTRY = TransformStatsRegistry()


def register_cli_renderer(transform: str) -> Callable[[CliRenderer], CliRenderer]:
    def decorator(func: CliRenderer) -> CliRenderer:
        _REGISTRY.register_cli(transform, func)
        return func

    return decorator


def render_transform_stats_cli(report: ReportContext) -> list[str]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in report.ops:
        if event.stats:
            grouped[event.op_type].append(event.stats)

    lines: list[str] = []
    for transform, stats_list in grouped.items():
        renderer = _REGISTRY.cli_renderer(transform)
        if renderer is None:
            continue
        summary = renderer(stats_list)
        if summary:
            lines.extend(summary)
    return lines


def collect_transform_stats(
    *,
    transform: str,
    params: dict[str, Any],
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    level: str,
) -> dict[str, Any] | None:
    from ..models.transformations import transformation_map

    transformation = transformation_map.get(transform)
    if transformation is None:
        return None

    emit_stats = getattr(transformation, "emit_stats", None)
    if emit_stats is None:
        return None

    result = emit_stats(
        params=params,
        inputs=inputs,
        outputs=outputs,
        level=level,
    )
    if result is None:
        return None
    return result


def _format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


@register_cli_renderer("cluster")
def _render_cluster_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    avg_clusters = mean(stat.get("num_clusters", 0) for stat in stats_list)
    avg_empty = mean(stat.get("empty_clusters", 0) for stat in stats_list)
    min_size = min(stat.get("min_cluster_size", 0) for stat in stats_list)
    max_size = max(stat.get("max_cluster_size", 0) for stat in stats_list)
    mean_size = mean(stat.get("mean_cluster_size", 0.0) for stat in stats_list)
    median_size = mean(stat.get("median_cluster_size", 0.0) for stat in stats_list)
    return [
        (
            f"cluster: ops={len(stats_list)} avg_empty={avg_empty:.1f} / {avg_clusters:.1f} clusters "
            f"min_size={min_size} max_size={max_size} mean_size≈{mean_size:.1f} median_size≈{median_size:.1f}"
        )
    ]


@register_cli_renderer("sort")
def _render_sort_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stat in stats_list:
        method = stat.get("method", "unknown")
        by_method[method].append(stat)
    lines: list[str] = []
    for method, items in by_method.items():
        mean_shift = mean(item.get("mean_shift", 0.0) for item in items)
        max_shift = max(item.get("max_shift", 0.0) for item in items)
        lines.append(f"sort[{method}]: ops={len(items)} mean_shift={mean_shift:.1f} max_shift={max_shift:.0f}")
    return lines


@register_cli_renderer("simple_quantize")
def _render_quantize_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    dtype_counter = Counter(stat.get("dtype", "unknown") for stat in stats_list)
    dominant_dtype, _ = dtype_counter.most_common(1)[0]
    avg_min = mean(stat.get("min", 0.0) for stat in stats_list)
    avg_max = mean(stat.get("max", 0.0) for stat in stats_list)
    avg_zero = mean(stat.get("zero_fraction", 0.0) for stat in stats_list)
    return [
        (
            f"simple_quantize[{dominant_dtype}]: ops={len(stats_list)} "
            f"avg_range=({avg_min:.3f}, {avg_max:.3f}) zeros≈{_format_percent(avg_zero)}"
        )
    ]


@register_cli_renderer("split_bytes")
def _render_split_bytes_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    avg_bytes = mean(stat.get("num_bytes", 0) for stat in stats_list)
    max_len = max(len(stat.get("nonzero_fraction", [])) for stat in stats_list)
    per_byte_averages: list[str] = []
    for idx in range(max_len):
        values = [
            stat.get("nonzero_fraction", [])[idx] for stat in stats_list if len(stat.get("nonzero_fraction", [])) > idx
        ]
        if not values:
            continue
        per_byte_averages.append(_format_percent(mean(values)))
    fractions = ", ".join(per_byte_averages)
    return [f"split_bytes: ops={len(stats_list)} avg_bytes={avg_bytes:.1f} nonzero={fractions}"]


@register_cli_renderer("reparametrize")
def _render_reparametrize_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for stat in stats_list:
        by_method[stat.get("method", "unknown")].append(stat)
    lines: list[str] = []
    for method, items in by_method.items():
        if method in {"unit_sphere", "unpack_quaternions"}:
            max_dev = max(item.get("max_deviation", 0.0) for item in items)
            lines.append(f"reparametrize[{method}]: ops={len(items)} max_dev={max_dev:.4f}")
        else:
            lines.append(f"reparametrize[{method}]: ops={len(items)}")
    return lines


@register_cli_renderer("codebook_quantize")
def _render_codebook_quantize_cli(stats_list: list[dict[str, Any]]) -> list[str]:
    if not stats_list:
        return []
    avg_k = mean(stat.get("k", 0.0) for stat in stats_list)
    avg_psnr = mean(stat.get("mean_psnr", 0.0) for stat in stats_list)
    avg_util = mean(stat.get("utilization", 0.0) for stat in stats_list)
    total_dead = sum(stat.get("dead_codes", 0) for stat in stats_list)
    mode_counts: dict[str, int] = {}
    outlier_total = 0
    for stat in stats_list:
        spread = stat.get("component_spread") or {}
        psnr_spread = spread.get("psnr") or {}
        outlier_total += len(psnr_spread.get("outliers") or [])
        mode = stat.get("quantizer_mode", "lloyd")
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
    modes_repr = ", ".join(f"{mode}={count}" for mode, count in sorted(mode_counts.items()))
    return [
        (
            f"codebook_quantize: ops={len(stats_list)} mean_K={avg_k:.1f} "
            f"mean_PSNR={avg_psnr:.3f} util≈{avg_util:.3f} dead_codes={total_dead} "
            f"psnr_outliers={outlier_total} modes[{modes_repr}]"
        )
    ]
