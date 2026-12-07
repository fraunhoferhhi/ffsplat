from __future__ import annotations

import io
import math
import shutil
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import plotly.graph_objects as go
from PIL import Image
from plotly.io import to_html

from ..storage import SceneContainer, tensor_to_bytes
from ..utils.units import bytes_to_megabytes
from .context import Artifact, OpEvent, ReportContext, ViewComparison
from .html_template import (
    build_compare_document,
    build_html_document,
)
from .pseudocode import build_pipeline_pseudocode
from .size_breakdown import collect_artifact_entries
from .timings import build_timing_groups, write_timing_csv

_REPORT_LEVEL_LABELS = {
    "off": "Off",
    "stats": "Stats (skip rendered views)",
    "full": "Full (includes rendered views)",
}


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "n/a"
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    unit = units[0]
    for next_unit in units[1:]:
        if size < 1000.0:
            break
        size /= 1000.0
        unit = next_unit
    return f"{size:.1f} {unit}"


def _format_bytes_with_raw(value: int | None) -> str:
    if value is None:
        return "n/a"
    return f"{_format_bytes(value)} ({value:,} bytes)"


def _format_elapsed_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f} ms"


def _format_best_of_image_groups(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for group in groups:
        candidates = group.get("candidates") or []
        headers = [str(candidate.get("label", "")) for candidate in candidates if candidate.get("label")]
        rows = group.get("rows") or []

        size_rows: list[dict[str, Any]] = []
        time_rows: list[dict[str, Any]] = []
        for row in rows:
            field = str(row.get("field", ""))
            if not field:
                continue
            winner = str(row.get("winner", ""))
            cache_hit = bool(row.get("cache_hit", False))
            sizes = row.get("sizes_bytes") or {}
            times = row.get("times_ms") or {}

            size_cells: list[dict[str, Any]] = []
            time_cells: list[dict[str, Any]] = []
            for label in headers:
                size_value = sizes.get(label)
                size_int = int(size_value) if isinstance(size_value, int) else None
                time_value = times.get(label)
                time_float = float(time_value) if isinstance(time_value, int | float) else None
                size_cells.append({
                    "label": label,
                    "value": _format_bytes_with_raw(size_int),
                    "raw": size_int,
                    "is_winner": label == winner,
                })
                time_cells.append({
                    "label": label,
                    "value": _format_elapsed_ms(time_float),
                    "raw": time_float,
                    "is_winner": label == winner,
                })

            field_display = f"{field} (cache)" if cache_hit else field
            size_rows.append({"field": field_display, "cells": size_cells})
            time_rows.append({"field": field_display, "cells": time_cells})

        formatted.append({
            "headers": headers,
            "size_rows": size_rows,
            "time_rows": time_rows,
        })
    return formatted


def _format_float(value: Any, *, precision: int = 3) -> str:
    if not isinstance(value, int | float):
        return "—"
    numeric = float(value)
    if math.isnan(numeric):
        return "—"
    return f"{numeric:.{precision}f}"


def _format_int(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if math.isnan(value):
            return "—"
        return f"{int(value):,}"
    return "—"


def _format_percent(value: Any, *, precision: int = 2) -> str:
    if not isinstance(value, int | float):
        return "—"
    numeric = float(value)
    if math.isnan(numeric):
        return "—"
    return f"{numeric * 100:.{precision}f}%"


def _artifact_label(artifact: Artifact) -> str:
    if artifact.field:
        return artifact.field
    if artifact.kind:
        return artifact.kind
    return artifact.path


def _group_artifacts(entries: list[tuple[Artifact, int]]) -> dict[str, list[tuple[Artifact, int]]]:
    grouped: dict[str, list[tuple[Artifact, int]]] = defaultdict(list)
    for artifact, size in entries:
        label = _artifact_label(artifact)
        grouped[label].append((artifact, size))
    return grouped


def _normalize_field_names(fields: tuple[str, ...]) -> list[str]:
    ordered_unique: dict[str, None] = {}
    for name in fields:
        if not name:
            continue
        if name not in ordered_unique:
            ordered_unique[name] = None
    return list(ordered_unique.keys())


def _summarize_field_group(fields: tuple[str, ...], *, limit: int = 4) -> tuple[str, list[str]]:
    names = _normalize_field_names(fields)
    if not names:
        return "", []
    if len(names) <= limit:
        return ", ".join(names), names
    surplus = len(names) - limit
    summary = ", ".join([*names[:limit], f"+{surplus} more"])
    return summary, names


def _format_field_summary(
    inputs: tuple[str, ...],
    outputs: tuple[str, ...],
) -> dict[str, Any]:
    input_summary, input_full = _summarize_field_group(inputs)
    output_summary, output_full = _summarize_field_group(outputs)
    if input_summary and output_summary:
        summary = input_summary if input_full == output_full else f"{input_summary} → {output_summary}"
    elif input_summary:
        summary = input_summary
    elif output_summary:
        summary = output_summary
    else:
        summary = "—"
    return {
        "summary": summary,
        "inputs": input_full,
        "outputs": output_full,
    }


def _format_shape_literal(shape: Any) -> str:
    if not isinstance(shape, list | tuple):
        return "()"
    dims: list[str] = []
    for dim in shape:
        try:
            dims.append(str(int(dim)))
        except (TypeError, ValueError):
            dims.append(str(dim))
    if not dims:
        return "()"
    return f"({', '.join(dims)})"


def _format_trace_field_entries(trace_fields: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for name, info in trace_fields.items():
        shape_raw = info.get("shape")
        if isinstance(shape_raw, list | tuple):
            try:
                shape_values = [int(dim) for dim in shape_raw]
            except (TypeError, ValueError):
                shape_values = list(shape_raw)
        else:
            shape_values = []
        entries.append({
            "name": name,
            "shape": shape_values,
            "shape_display": _format_shape_literal(shape_values),
            "dtype": str(info.get("dtype", "?")),
            "dim_semantics": info.get("dim_semantics"),
        })
    return entries


def _build_pipeline_trace_rows(report: ReportContext) -> list[dict[str, Any]]:
    if not report.allow_basic:
        return []
    rows: list[dict[str, Any]] = []
    for event in report.ops:
        trace = event.trace
        if not isinstance(trace, dict):
            continue
        inputs_raw = trace.get("inputs") or {}
        outputs_raw = trace.get("outputs") or {}
        field_summary = _format_field_summary(event.input_fields, event.output_fields)
        rows.append({
            "index": event.index,
            "op_type": event.op_type,
            "elapsed_ms": event.elapsed_ms,
            "elapsed_display": f"{event.elapsed_ms:.2f} ms",
            "params_summary": trace.get("params_summary", event.params_summary),
            "description": trace.get("description"),
            "pseudocode": trace.get("pseudocode"),
            "field_summary": field_summary,
            "inputs": _format_trace_field_entries(inputs_raw),
            "outputs": _format_trace_field_entries(outputs_raw),
        })
    return rows


def _determine_variants(report: ReportContext) -> list[str]:
    seen: list[str] = []
    for view in report.views:
        for variant in view.metrics:
            if variant not in seen:
                seen.append(variant)
    if seen:
        return seen
    return list(report.metric_summary.keys())


def _format_datetime(value: datetime | None) -> str:
    if value is None:
        return "n/a"
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def _prefix_asset_path(path: str | None, prefix: str | None) -> str | None:
    if path is None or not prefix:
        return path
    clean_prefix = prefix.rstrip("/")
    if not clean_prefix:
        return path
    return f"{clean_prefix}/{path}"


def _resolve_image_path(path: str, asset_root: Path | None, output_root: Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if asset_root is not None:
        candidate = asset_root / path
        if candidate.exists():
            return candidate
    candidate = output_root / path
    return candidate


@lru_cache(maxsize=256)
def _image_dimensions_from_disk(path: str) -> tuple[int, int] | None:
    try:
        with Image.open(path) as img:
            return img.width, img.height
    except Exception:
        return None


def _determine_image_channels(mode: str) -> int | None:
    """Determine number of channels from PIL image mode."""
    mode_to_channels = {
        "1": 1,
        "L": 1,
        "P": 1,
        "LA": 2,
        "RGB": 3,
        "LAB": 3,
        "YCbCr": 3,
        "HSV": 3,
        "RGBA": 4,
        "CMYK": 4,
    }
    return mode_to_channels.get(mode)


def _extract_chroma_subsampling(img: Image.Image) -> str | None:
    """Extract chroma subsampling info from JPEG/WebP if available."""
    if img.format not in {"JPEG", "WEBP"} or not hasattr(img, "info"):
        return None

    info_dict = img.info
    if "subsampling" in info_dict:
        subsampling = info_dict["subsampling"]
        if isinstance(subsampling, int):
            mapping = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}
            return mapping.get(subsampling, f"code {subsampling}")
        return str(subsampling)
    if "sampling" in info_dict:
        return str(info_dict["sampling"])
    return None


def _extract_image_metadata(data: bytes) -> dict[str, Any]:
    """Extract comprehensive metadata from an encoded image."""
    metadata: dict[str, Any] = {
        "width": None,
        "height": None,
        "format": None,
        "mode": None,
        "channels": None,
        "is_tall": False,
        "truncated_height": None,
        "chroma_subsampling": None,
    }

    try:
        with Image.open(io.BytesIO(data)) as img:
            metadata["width"] = img.width
            metadata["height"] = img.height
            metadata["format"] = img.format or "Unknown"
            metadata["mode"] = img.mode

            # Determine number of channels
            channels = _determine_image_channels(img.mode)
            if channels is None:
                try:
                    channels = len(img.getbands())
                except (AttributeError, TypeError):
                    channels = None
            metadata["channels"] = channels

            # Check if image is tall and should be truncated
            if img.height > 1024 and img.height >= img.width * 2:
                metadata["is_tall"] = True
                metadata["truncated_height"] = 1024

            # Extract chroma subsampling info
            metadata["chroma_subsampling"] = _extract_chroma_subsampling(img)
    except OSError:
        # Image file could not be opened or read
        pass

    return metadata


def _resolve_image_dimensions(
    relative_path: str | None,
    *,
    asset_root: Path | None,
    output_root: Path,
) -> tuple[int, int] | None:
    if not relative_path:
        return None
    candidate = _resolve_image_path(relative_path, asset_root, output_root)
    dims = _image_dimensions_from_disk(str(candidate))
    if dims is not None:
        return dims
    if asset_root is not None and not candidate.is_absolute():
        fallback = _image_dimensions_from_disk(str(output_root / relative_path))
        if fallback is not None:
            return fallback
    return None


def _aspect_ratio_from_dimensions(dimensions: tuple[int, int] | None) -> str | None:
    if not dimensions:
        return None
    width, height = dimensions
    if width <= 0 or height <= 0:
        return None
    return f"{width} / {height}"


def _view_metric_headers(metric_dicts: list[dict[str, float]]) -> list[dict[str, Any]]:
    headers: list[dict[str, Any]] = []
    for key in _metric_display_order(*metric_dicts):
        meta = _METRIC_META.get(key, {})
        label = meta.get("label", key)
        arrow = "↑" if meta.get("higher_is_better", True) else "↓"
        headers.append({"key": key, "label": f"{label} {arrow}"})
    return headers


def _ordered_view_variants(
    preferred: list[str],
    metrics: dict[str, dict[str, float]],
) -> list[str]:
    ordered: list[str] = []
    for variant in preferred:
        if variant in metrics and variant not in ordered:
            ordered.append(variant)
    for variant in metrics:
        if variant not in ordered:
            ordered.append(variant)
    return ordered


def _select_variant(
    preferences: tuple[str, ...],
    available: dict[str, Any],
) -> str | None:
    for candidate in preferences:
        if candidate in available:
            return candidate
    for candidate in available:
        return candidate
    return None


def _select_view_baseline_variant(
    global_baseline: str | None,
    metrics: dict[str, dict[str, float]],
) -> str | None:
    if global_baseline and global_baseline in metrics:
        return global_baseline
    if metrics:
        return next(iter(metrics))
    return None


def _build_view_metric_rows_for_view(
    headers: list[dict[str, Any]],
    variant_order: list[str],
    metrics: dict[str, dict[str, float]],
    baseline_variant: str | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    baseline_metrics = metrics.get(baseline_variant) if baseline_variant else None
    for variant in variant_order:
        values = metrics.get(variant, {})
        cells: list[dict[str, Any]] = []
        for header in headers:
            key = header["key"]
            value = values.get(key)
            cell: dict[str, Any] = {
                "value": _format_metric_value_for_key(key, value),
                "show_delta": False,
            }
            if baseline_metrics is not None and variant != baseline_variant:
                delta_info = _compute_metric_delta(key, baseline_metrics.get(key), value)
                if delta_info is not None:
                    cell.update(delta_info)
            cells.append(cell)
        rows.append({
            "variant": variant,
            "is_baseline": variant == baseline_variant,
            "cells": cells,
        })
    return rows


def _make_image_entry(
    *,
    view: ViewComparison,
    role: str,
    variant: str,
    fallback_label: str,
    raw_path: str | None,
    asset_prefix: str | None,
    asset_root: Path | None,
    output_root: Path,
) -> tuple[dict[str, Any] | None, tuple[int, int] | None]:
    dims = _resolve_image_dimensions(
        raw_path,
        asset_root=asset_root,
        output_root=output_root,
    )
    path = _prefix_asset_path(raw_path, asset_prefix)
    if not path:
        return None, dims
    label_source = fallback_label or variant
    label = label_source or ""
    alt_variant = (variant or fallback_label or "").lower()
    entry = {
        "role": role,
        "variant": variant,
        "label": label,
        "path": path,
        "alt": f"{alt_variant} view {view.index}",
        "width": dims[0] if dims else None,
        "height": dims[1] if dims else None,
    }
    return entry, dims


_VARIANT_LABELS: dict[str, str] = {
    "before": "Baseline (Uncompressed)",
    "before_compressed": "Baseline (Compressed)",
    "after_memory": "Fine-tuned (Memory)",
    "after_saved": "Fine-tuned (Compressed)",
}

_PRIMARY_VARIANT_PREFERENCES: tuple[str, ...] = (
    "after_saved",
    "before_compressed",
    "compressed",
    "encoded",
    "sog",
    "quantized",
)

_BASELINE_VARIANT_PREFERENCES: tuple[str, ...] = (
    "before",
    "baseline",
    "uncompressed",
    "reference",
)


def _variant_label(variant: str | None, default: str) -> str:
    if not variant:
        return default
    mapped = _VARIANT_LABELS.get(variant)
    if mapped is not None:
        return mapped
    if variant in {"compressed", "uncompressed"}:
        return default
    if default in {"Compressed", "Uncompressed"}:
        return str(variant)
    return default


_METRIC_META: dict[str, dict[str, Any]] = {
    "size_bytes": {"label": "Size (MB)", "higher_is_better": False, "precision": 3},
    "psnr": {"label": "PSNR", "higher_is_better": True, "precision": 4},
    "ssim": {"label": "SSIM", "higher_is_better": True, "precision": 4},
    "lpips": {"label": "LPIPS", "higher_is_better": False, "precision": 4},
    "dreamsim": {"label": "DreamSim", "higher_is_better": False, "precision": 4},
    "dreamsim_frp": {"label": "DreamSim-FRP", "higher_is_better": False, "precision": 4},
}

_STAT_VALUE_META: dict[str, dict[str, Any]] = {
    "num_clusters": {"label": "Configured clusters", "unit": "clusters", "precision": 0},
    "total_clusters": {"label": "Total clusters", "unit": "clusters", "precision": 0},
    "empty_clusters": {"label": "Empty clusters", "unit": "clusters", "precision": 0},
    "min_cluster_size": {"label": "Min cluster size", "unit": "pts", "precision": 0},
    "max_cluster_size": {"label": "Max cluster size", "unit": "pts", "precision": 0},
    "mean_cluster_size": {"label": "Mean cluster size", "unit": "pts", "precision": 2},
    "median_cluster_size": {"label": "Median cluster size", "unit": "pts", "precision": 2},
    "sample_count": {"label": "Sample count", "unit": "points", "precision": 0, "comma": True},
    "cluster_histogram": {"label": "Cluster size histogram", "x_unit": "pts", "y_unit": "clusters"},
}


def _metric_display_order(*metric_dicts: dict[str, float]) -> list[str]:
    seen: list[str] = []

    def _push(key: str) -> None:
        if key not in seen:
            seen.append(key)

    for key in _METRIC_META:
        if any(key in metrics for metrics in metric_dicts):
            _push(key)
    for metrics in metric_dicts:
        for key in sorted(metrics.keys()):
            _push(key)
    return seen


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, int | float):
        result = float(value)
        if math.isnan(result):
            return None
        return result
    return None


def _format_metric_value_for_key(key: str, value: float | None) -> str:
    numeric = _coerce_float(value)
    if numeric is None:
        return "—"
    if key == "size_bytes":
        numeric = bytes_to_megabytes(numeric)
    precision = _METRIC_META.get(key, {}).get("precision", 4)
    return f"{numeric:.{precision}f}"


def _compute_metric_delta(
    key: str,
    baseline_value: float | None,
    current_value: float | None,
) -> dict[str, Any] | None:
    baseline = _coerce_float(baseline_value)
    current = _coerce_float(current_value)
    if baseline is None or current is None:
        return None
    if key == "size_bytes":
        baseline = bytes_to_megabytes(baseline)
        current = bytes_to_megabytes(current)
    precision = _METRIC_META.get(key, {}).get("precision", 4)
    delta = current - baseline
    higher_is_better = _METRIC_META.get(key, {}).get("higher_is_better", True)
    if math.isclose(delta, 0.0, abs_tol=5e-4):
        direction = "flat"
    else:
        improved = (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better)
        direction = "up" if improved else "down"
    delta_text = f"{delta:+.{precision}f}"
    return {
        "show_delta": True,
        "delta": delta_text,
        "direction": direction,
    }


def _stat_label(key: str) -> str:
    meta = _STAT_VALUE_META.get(key, {})
    if meta.get("label"):
        return str(meta["label"])
    words = key.replace("_", " ").split()
    formatted: list[str] = []
    for word in words:
        if word.isupper():
            formatted.append(word)
        else:
            formatted.append(word.capitalize())
    return " ".join(formatted)


def _format_stat_value(key: str, value: Any) -> str:
    meta = _STAT_VALUE_META.get(key, {})
    unit = meta.get("unit")
    precision = meta.get("precision")
    comma = meta.get("comma", False)
    if value is None:
        text = "—"
    elif isinstance(value, bool):
        text = "yes" if value else "no"
    elif isinstance(value, int):
        text = f"{value:,}" if comma else str(value)
    elif isinstance(value, float):
        if precision is None:
            precision = 4
        text = f"{value:.{precision}f}"
    else:
        text = str(value)
    if unit:
        separator = "" if unit.startswith("·") else " "
        text = f"{text}{separator}{unit}"
    return text


def _render_histogram_plotly(
    *,
    label: str,
    edges: list[float],
    counts: list[float],
    total_clusters: float,
    x_unit: str,
    y_unit: str,
    include_js_state: dict[str, bool],
) -> tuple[str, str]:
    centers: list[float] = []
    widths: list[float] = []
    customdata: list[list[float]] = []
    bar_counts: list[float] = []
    for (start, end), count in zip(pairwise(edges), counts, strict=False):
        start_val = float(start)
        end_val = float(end)
        count_val = max(float(count), 0.0)
        width_span = max(end_val - start_val, 0.0)
        if width_span <= 0.0:
            continue
        centers.append((start_val + end_val) / 2.0)
        widths.append(width_span * 0.98 if width_span > 0.0 else 0.0)
        share = (count_val / total_clusters * 100.0) if total_clusters else 0.0
        customdata.append([start_val, share])
        bar_counts.append(count_val)

    cluster_label = y_unit or "clusters"
    x_unit_suffix = f" {x_unit}" if x_unit else ""
    hovertemplate = (
        "Cluster size: %{customdata[0]:.0f}"
        + x_unit_suffix
        + "<br>Clusters: %{y:,} "
        + cluster_label
        + "<br>Share: %{customdata[1]:.1f}%<extra></extra>"
    )

    trace = go.Bar(
        x=centers,
        y=bar_counts,
        width=widths,
        name="Cluster count",
        marker={
            "color": "rgba(95, 209, 255, 0.68)",
            "line": {"color": "rgba(95, 209, 255, 0.95)", "width": 1.0},
        },
        hovertemplate=hovertemplate,
        customdata=customdata,
        cliponaxis=False,
    )

    y_axis_title = f"{y_unit.capitalize()}" if y_unit else "Clusters"
    x_axis_title = f"Cluster size ({x_unit})" if x_unit else "Cluster size"

    fig = go.Figure(data=[trace])
    fig.update_layout(
        bargap=0.0,
        height=320,
        template="plotly_dark",
        margin={"l": 70, "r": 30, "t": 40, "b": 70},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "bgcolor": "rgba(15, 17, 23, 0.75)",
            "font": {"size": 12, "color": "#f0f3ff"},
        },
        font={"color": "#f0f3ff", "size": 13},
        plot_bgcolor="rgba(15, 17, 23, 0.88)",
        paper_bgcolor="rgba(15, 17, 23, 0.0)",
        xaxis={
            "title": x_axis_title,
            "tickmode": "auto",
            "ticks": "outside",
            "tickcolor": "#5fd1ff",
            "gridcolor": "rgba(255,255,255,0.05)",
            "zerolinecolor": "rgba(255,255,255,0.08)",
        },
        yaxis={
            "title": y_axis_title,
            "tickmode": "auto",
            "ticks": "outside",
            "tickcolor": "#5fd1ff",
            "gridcolor": "rgba(255,255,255,0.05)",
            "zerolinecolor": "rgba(255,255,255,0.08)",
            "rangemode": "tozero",
            "type": "linear",
        },
        hovermode="x unified",
        hoverlabel={"bgcolor": "rgba(15,17,23,0.85)"},
        modebar={"bgcolor": "rgba(15,17,23,0.7)", "color": "#f0f3ff"},
        updatemenus=[],
    )

    include_js = include_js_state.get("include_js", True)
    div_id = f"plotly-hist-{uuid4().hex}"
    plot_html = to_html(
        fig,
        include_plotlyjs="inline" if include_js else False,
        full_html=False,
        default_width="100%",
        default_height="100%",
        config={"displaylogo": False},
        div_id=div_id,
    )
    include_js_state["include_js"] = False
    return plot_html, div_id


def _prepare_histogram_entry(
    key: str,
    histogram: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> dict[str, Any]:
    edges = histogram.get("edges")
    counts = histogram.get("counts")
    if not isinstance(edges, list) or not isinstance(counts, list):
        return {"kind": "histogram_empty", "label": _stat_label(key)}
    if len(edges) < 2 or len(counts) == 0:
        return {"kind": "histogram_empty", "label": _stat_label(key)}
    numeric_edges = [float(edge) for edge in edges]
    total_clusters = histogram.get("total")
    if not isinstance(total_clusters, int | float):
        total_clusters = sum(float(c) for c in counts)
    total_clusters = float(total_clusters)
    max_count = max((float(c) for c in counts), default=0.0)
    if max_count <= 0.0:
        return {"kind": "histogram_empty", "label": _stat_label(key)}
    range_min = float(histogram.get("range_min", numeric_edges[0]))
    range_max = float(histogram.get("range_max", numeric_edges[-1]))
    x_unit = _STAT_VALUE_META.get(key, {}).get("x_unit", "")
    y_unit = _STAT_VALUE_META.get(key, {}).get("y_unit", "")
    has_positive_width = any((end - start) > 0.0 for start, end in pairwise(numeric_edges))
    if not has_positive_width:
        return {"kind": "histogram_empty", "label": _stat_label(key)}
    plot_html, div_id = _render_histogram_plotly(
        label=_stat_label(key),
        edges=numeric_edges,
        counts=[float(count) for count in counts],
        total_clusters=total_clusters,
        x_unit=x_unit,
        y_unit=y_unit,
        include_js_state=include_js_state,
    )
    cluster_label = y_unit or "clusters"
    summary_parts = [
        f"Total {cluster_label}: {round(total_clusters):,}",
        f"Peak bin: {round(max_count):,} {cluster_label}",
    ]
    if range_max > range_min:
        span_unit = f" {x_unit}" if x_unit else ""
        summary_parts.append(f"Size span: {range_min:.0f}-{range_max:.0f}{span_unit}")
    summary = " • ".join(summary_parts)
    return {
        "kind": "plotly",
        "label": _stat_label(key),
        "plot_html": plot_html,
        "div_id": div_id,
        "summary": summary,
    }


_CODEBOOK_COMPONENT_COLORS: tuple[str, ...] = (
    "#ff5a5f",  # red
    "#4cd964",  # green
    "#4d8dff",  # blue
    "#b9becb",  # gray fallback for 4th component
)


def _codebook_component_color(index: int) -> str:
    return _CODEBOOK_COMPONENT_COLORS[index % len(_CODEBOOK_COMPONENT_COLORS)]


def _render_codebook_histogram(
    histogram: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> dict[str, Any]:
    label = "Code usage histogram"
    kind = histogram.get("kind")
    if kind == "per_component":
        components = histogram.get("components") or []
        if not components:
            return {"kind": "histogram_empty", "label": label}
        fig = go.Figure()
        max_count = 0.0
        total = 0.0
        for idx, component in enumerate(components):
            edges = component.get("edges") or []
            counts = component.get("counts") or []
            if not edges or not counts:
                continue
            centers = [(float(edges[i]) + float(edges[i + 1])) / 2.0 for i in range(len(edges) - 1)]
            numeric_counts = [float(value) for value in counts]
            max_count = max(max_count, max(numeric_counts, default=0.0))
            total += sum(numeric_counts)
            component_name = str(component.get("name", f"component_{idx}"))
            color = _codebook_component_color(idx)
            fig.add_bar(
                name=component_name,
                x=centers,
                y=numeric_counts,
                marker={
                    "color": color,
                    "opacity": 0.92,
                    "line": {"color": color, "width": 0},
                },
                hovertemplate=("Code %{x:.0f}<br>Assignments: %{y:,}<extra>" + component_name + "</extra>"),
            )
        if not fig.data:
            return {"kind": "histogram_empty", "label": label}
        fig.update_layout(
            barmode="group",
            bargap=0.08,
            bargroupgap=0.14,
            xaxis={
                "title": "Code index",
                "tickmode": "auto",
                "ticks": "outside",
                "tickcolor": "#4d8dff",
                "gridcolor": "rgba(255,255,255,0.05)",
                "zerolinecolor": "rgba(255,255,255,0.08)",
            },
            yaxis={
                "title": "Assignments",
                "tickmode": "auto",
                "ticks": "outside",
                "tickcolor": "#4d8dff",
                "gridcolor": "rgba(255,255,255,0.05)",
                "zerolinecolor": "rgba(255,255,255,0.08)",
                "rangemode": "tozero",
            },
            template="plotly_dark",
            legend={
                "title": {"text": "Component"},
                "bgcolor": "rgba(15,17,23,0.72)",
                "borderwidth": 0,
                "font": {"size": 12, "color": "#f0f3ff"},
            },
            font={"color": "#f0f3ff", "size": 13},
            plot_bgcolor="rgba(15,17,23,0.88)",
            paper_bgcolor="rgba(15,17,23,0.0)",
            margin={"l": 60, "r": 40, "t": 40, "b": 70},
        )
        include_js = include_js_state.get("include_js", True)
        div_id = f"plotly-codebook-{uuid4().hex}"
        plot_html = to_html(
            fig,
            full_html=False,
            include_plotlyjs="cdn" if include_js else False,
            default_width="100%",
            default_height="320px",
            config={"displaylogo": False},
            div_id=div_id,
        )
        include_js_state["include_js"] = False
        summary = f"Total assignments: {round(total):,} · Peak count: {round(max_count):,}"
        return {
            "kind": "plotly",
            "label": label,
            "plot_html": plot_html,
            "div_id": div_id,
            "summary": summary,
            "scales": ["linear", "log"],
            "default_scale": "linear",
        }

    if kind == "aggregated":
        edges = histogram.get("edges") or []
        counts = histogram.get("counts") or []
        if not edges or not counts:
            return {"kind": "histogram_empty", "label": label}
        numeric_edges = [float(value) for value in edges]
        numeric_counts = [float(value) for value in counts]
        total_clusters = float(histogram.get("total", sum(numeric_counts)))
        max_count = max(numeric_counts, default=0.0)
        plot_html, div_id = _render_histogram_plotly(
            label=label,
            edges=numeric_edges,
            counts=numeric_counts,
            total_clusters=total_clusters,
            x_unit="codes",
            y_unit="count",
            include_js_state=include_js_state,
        )
        summary = f"Total assignments: {round(total_clusters):,} · Peak count: {round(max_count):,}"
        return {
            "kind": "plotly",
            "label": label,
            "plot_html": plot_html,
            "div_id": div_id,
            "summary": summary,
            "scales": ["linear", "log"],
            "default_scale": "linear",
        }

    return {"kind": "histogram_empty", "label": label}


def _format_scalar(value: Any, *, precision: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "—"
    return f"{number:.{precision}f}"


def _build_codebook_summary_entries(stats: dict[str, Any]) -> list[dict[str, Any]]:
    entries = [
        {"kind": "value", "label": "K", "value": _format_scalar(stats.get("k"), precision=0)},
        {
            "kind": "value",
            "label": "Components",
            "value": _format_scalar(stats.get("components"), precision=0),
        },
        {"kind": "value", "label": "Scope", "value": str(stats.get("scope", "—"))},
        {
            "kind": "value",
            "label": "Dead codes",
            "value": _format_scalar(stats.get("dead_codes"), precision=0),
        },
        {
            "kind": "value",
            "label": "Utilization",
            "value": _format_float(stats.get("utilization"), precision=3),
        },
        {
            "kind": "value",
            "label": "Mean PSNR",
            "value": _format_float(stats.get("mean_psnr"), precision=3),
        },
        {
            "kind": "value",
            "label": "Mean MSE",
            "value": _format_float(stats.get("mean_mse"), precision=4),
        },
        {
            "kind": "value",
            "label": "Labels bytes",
            "value": _format_bytes_with_raw(stats.get("labels_bytes")),
        },
        {
            "kind": "value",
            "label": "Codebook bytes",
            "value": _format_bytes_with_raw(stats.get("codebook_bytes")),
        },
    ]
    rd_delta = stats.get("rd_delta_distortion")
    if rd_delta is not None:
        entries.append({
            "kind": "value",
            "label": "RD Δ distortion",
            "value": _format_float(rd_delta, precision=4),
        })
    rd_ref = stats.get("rd_reference")
    if rd_ref:
        entries.append({
            "kind": "value",
            "label": "RD reference",
            "value": str(rd_ref),
        })
    return entries


def _build_codebook_spread_entries(stats: dict[str, Any]) -> list[dict[str, Any]]:
    spread = stats.get("component_spread") or {}
    entries: list[dict[str, Any]] = []
    order = [
        ("psnr", "PSNR", 3),
        ("mse", "MSE", 4),
        ("utilization", "Utilization", 3),
    ]
    for key, label, precision in order:
        payload = spread.get(key)
        if not isinstance(payload, dict):
            continue
        range_values = payload.get("range") or [None, None]
        lo = _format_scalar(range_values[0], precision=precision)
        hi = _format_scalar(range_values[1], precision=precision)
        value_text = f"{lo} - {hi}"
        outliers = payload.get("outliers") or []
        if outliers:
            count = len(outliers)
            value_text += f" · {count} outlier{'s' if count != 1 else ''}"
        entries.append({"kind": "value", "label": f"{label} range", "value": value_text})
    return entries


_CODEBOOK_EXCLUDED_KEYS: set[str] = {
    "k",
    "components",
    "scope",
    "dead_codes",
    "utilization",
    "mean_psnr",
    "mean_mse",
    "labels_bytes",
    "codebook_bytes",
    "rd_delta_distortion",
    "rd_reference",
    "histogram",
    "codebook_values",
    "component_spread",
    "component_names",
    "labels_field",
    "codebook_field",
    "component_mse_values",
    "component_psnr_values",
    "component_utilization_values",
    "component_dead_code_counts",
    "outlier_components",
    "per_component",
}


def _build_codebook_additional_entries(
    stats: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> list[dict[str, Any]]:
    remaining: dict[str, Any] = {}
    for key, value in stats.items():
        if key in _CODEBOOK_EXCLUDED_KEYS:
            continue
        remaining[key] = value
    if not remaining:
        return []
    return _normalize_stat_entries(remaining, include_js_state=include_js_state)


def _build_cluster_entries(
    stats: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> list[dict[str, Any]]:
    if not stats:
        return []
    summary_keys = [
        "num_clusters",
        "total_clusters",
        "empty_clusters",
        "mean_cluster_size",
        "median_cluster_size",
        "min_cluster_size",
        "max_cluster_size",
    ]
    entries: list[dict[str, Any]] = []
    for key in summary_keys:
        if key not in stats:
            continue
        entries.append({
            "kind": "value",
            "label": _stat_label(key),
            "value": _format_stat_value(key, stats[key]),
        })
    histogram_stats = stats.get("cluster_histogram")
    remaining: dict[str, Any] = {}
    for key, value in stats.items():
        if key in summary_keys or key == "cluster_histogram":
            continue
        remaining[key] = value
    if remaining:
        entries.extend(_normalize_stat_entries(remaining, include_js_state=include_js_state))
    if isinstance(histogram_stats, dict):
        entries.append(
            _prepare_histogram_entry("cluster_histogram", histogram_stats, include_js_state=include_js_state)
        )
    return entries


def _build_codebook_component_rows(
    stats: dict[str, Any],
    *,
    limit: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    names = list(stats.get("component_names") or [])
    mse_values = list(stats.get("component_mse_values") or [])
    psnr_values = list(stats.get("component_psnr_values") or [])
    util_values = list(stats.get("component_utilization_values") or [])
    dead_codes = list(stats.get("component_dead_code_counts") or [])

    count = min(len(names), len(mse_values), len(psnr_values), len(util_values), len(dead_codes))
    if count == 0:
        return [], 0

    outliers = set(stats.get("outlier_components") or [])
    prioritized: list[int] = []
    for idx, name in enumerate(names[:count]):
        if name in outliers:
            prioritized.append(idx)
    for idx in range(count):
        if idx not in prioritized:
            prioritized.append(idx)

    selected = prioritized[:limit]
    rows: list[dict[str, Any]] = []
    for idx in selected:
        name = names[idx] if idx < len(names) else f"component_{idx}"
        rows.append({
            "name": name,
            "psnr": _format_float(psnr_values[idx], precision=3),
            "mse": _format_float(mse_values[idx], precision=4),
            "utilization": _format_float(util_values[idx], precision=3),
            "dead_codes": _format_scalar(dead_codes[idx], precision=0),
            "is_outlier": name in outliers,
            "color": _codebook_component_color(idx),
        })
    remaining = count - len(selected)
    return rows, remaining


def _render_codebook_values_plot(
    stats: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> dict[str, Any] | None:
    raw_values = stats.get("codebook_values") or []
    if not raw_values:
        return None
    if len(raw_values) == 0:
        return None

    component_names = list(stats.get("component_names") or [])
    components_declared = stats.get("components")
    if isinstance(components_declared, int | float) and components_declared > 0:
        target_components = int(components_declared)
    elif component_names:
        target_components = len(component_names)
    else:
        target_components = len(raw_values)
    if len(component_names) < target_components:
        for idx in range(len(component_names), target_components):
            component_names.append(f"component_{idx}")
    labels = component_names[:target_components]

    num_components = len(labels)

    def _transpose_if_needed(values: list[Any]) -> list[list[Any]]:
        if not values:
            return []
        if len(values) == num_components:
            return [list(row) if isinstance(row, list | tuple) else [row] for row in values]
        first_row = values[0]
        if isinstance(first_row, list | tuple) and len(first_row) == num_components:
            result: list[list[Any]] = [[] for _ in range(num_components)]
            for row in values:
                if not isinstance(row, list | tuple):
                    continue
                for idx in range(num_components):
                    if idx < len(row):
                        result[idx].append(row[idx])
                    else:
                        result[idx].append(float("nan"))
            return result
        # Fallback: chunk the flattened list if sizes match
        flattened: list[Any] = []
        for row in values:
            if isinstance(row, list | tuple):
                flattened.extend(row)
            else:
                flattened.append(row)
        chunk_size = len(flattened) // max(num_components, 1)
        if chunk_size == 0:
            return [list(flattened)]
        transposed: list[list[Any]] = []
        for idx in range(num_components):
            start = idx * chunk_size
            end = start + chunk_size
            transposed.append(flattened[start:end])
        return transposed

    values = _transpose_if_needed(raw_values)
    if not values:
        return None
    num_rows = len(values)
    if num_rows == 0:
        return None
    code_length = len(values[0]) if values[0] else 0
    if code_length == 0:
        return None

    include_js = include_js_state.get("include_js", True)
    div_id = f"plotly-codebook-values-{uuid4().hex}"
    label = "Codebook values"
    supports_log_scale = True
    numeric_values: list[list[float]] = []
    has_positive = False
    has_negative = False
    max_abs_value = 0.0
    for row in values:
        numeric_row: list[float] = []
        for raw in row:
            try:
                numeric_row.append(float(raw))
            except (TypeError, ValueError):
                numeric_row.append(float("nan"))
            try:
                numeric_raw = float(raw)
            except (TypeError, ValueError):
                numeric_raw = float("nan")
            if numeric_raw <= 0:
                supports_log_scale = False
            if numeric_row[-1] > 0:
                has_positive = True
            if numeric_row[-1] < 0:
                has_negative = True
            if math.isfinite(numeric_row[-1]):
                max_abs_value = max(max_abs_value, abs(numeric_row[-1]))
        numeric_values.append(numeric_row)

    scale_meta: dict[str, Any] = {}

    if num_rows <= 4:
        fig = go.Figure()
        x_values = list(range(code_length))
        for idx, row in enumerate(numeric_values):
            color = _codebook_component_color(idx)
            hovertemplate = "Code %{x:.0f}<br>Value: %{y:.5f}<extra>" + labels[idx] + "</extra>"
            fig.add_scatter(
                x=x_values,
                y=row,
                mode="lines+markers",
                name=labels[idx],
                marker={"size": 5, "color": color, "opacity": 0.95},
                line={"color": color, "width": 2.2},
                hovertemplate=hovertemplate,
            )
        fig.update_layout(
            xaxis_title="Code index",
            yaxis_title="Value",
            template="plotly_dark",
            legend={
                "title": {"text": "Component"},
                "bgcolor": "rgba(15,17,23,0.72)",
                "font": {"size": 12, "color": "#f0f3ff"},
            },
            font={"color": "#f0f3ff", "size": 13},
            plot_bgcolor="rgba(15,17,23,0.88)",
            paper_bgcolor="rgba(15,17,23,0.0)",
            margin={"l": 60, "r": 40, "t": 40, "b": 70},
            height=320,
        )
        fig.update_xaxes(
            tickmode="auto",
            ticks="outside",
            tickcolor="#4d8dff",
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
        )
        fig.update_yaxes(
            type="linear",
            tickmode="auto",
            ticks="outside",
            tickcolor="#4d8dff",
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
        )
        scale_modes: list[str] = ["linear"]
        if has_negative and has_positive:
            scale_modes.append("symlog")
            scale_meta["symlog_max_abs"] = max_abs_value
        if supports_log_scale:
            scale_modes.append("log")
    else:
        fig = go.Figure(
            data=go.Heatmap(
                z=numeric_values,
                x=list(range(code_length)),
                y=labels,
                colorscale="Viridis",
                colorbar={"title": "Value"},
            )
        )
        fig.update_layout(
            xaxis_title="Code index",
            yaxis_title="Component",
            template="plotly_dark",
            margin={"l": 70, "r": 90, "t": 40, "b": 70},
            height=360,
            plot_bgcolor="rgba(15,17,23,0.88)",
            paper_bgcolor="rgba(15,17,23,0.0)",
            font={"color": "#f0f3ff", "size": 13},
        )
        fig.update_xaxes(
            tickmode="auto",
            ticks="outside",
            tickcolor="#4d8dff",
            gridcolor="rgba(255,255,255,0.05)",
            zerolinecolor="rgba(255,255,255,0.08)",
        )
        fig.update_yaxes(
            tickmode="auto",
            ticks="outside",
            tickcolor="#4d8dff",
            gridcolor="rgba(255,255,255,0.05)",
            autorange="reversed",
        )
        scale_modes = ["linear"]
        supports_log_scale = False

    plot_html = to_html(
        fig,
        full_html=False,
        include_plotlyjs="cdn" if include_js else False,
        default_width="100%",
        default_height="100%",
        config={"displaylogo": False},
        div_id=div_id,
    )
    include_js_state["include_js"] = False

    summary = f"{num_rows} component{'s' if num_rows != 1 else ''} x {code_length} codes"
    return {
        "kind": "plotly",
        "label": label,
        "plot_html": plot_html,
        "div_id": div_id,
        "summary": summary,
        "scales": scale_modes,
        "default_scale": "linear",
        "supports_log_scale": supports_log_scale,
        "scale_meta": scale_meta,
    }


def _normalize_stat_entries(
    stats: dict[str, Any],
    *,
    include_js_state: dict[str, bool],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for key in sorted(stats.keys()):
        if key in {"component_names", "labels_field", "codebook_field", "per_component"}:
            continue
        value = stats[key]
        if key == "histogram" and isinstance(value, dict):
            entries.append(_render_codebook_histogram(value, include_js_state=include_js_state))
            continue
        if key == "component_spread" and isinstance(value, dict):
            summary_parts: list[str] = []
            for metric, payload in sorted(value.items()):
                if not isinstance(payload, dict):
                    continue
                metric_label = metric.replace("_", " ").title()
                range_values = payload.get("range") or [None, None]
                min_val = range_values[0]
                max_val = range_values[1]
                range_text = ""
                if isinstance(min_val, int | float) and isinstance(max_val, int | float):
                    range_text = f"{min_val:.4f}-{max_val:.4f}"
                elif min_val is not None or max_val is not None:
                    range_text = f"{min_val}-{max_val}"
                outliers = payload.get("outliers") or []
                if outliers:
                    range_text += f" ({len(outliers)} outlier{'s' if len(outliers) != 1 else ''})"
                summary_parts.append(f"{metric_label}: {range_text or 'n/a'}")
            entries.append({
                "kind": "value",
                "label": "Component spread",
                "value": " · ".join(summary_parts) if summary_parts else "—",
            })
            continue
        if key in {"labels_bytes", "codebook_bytes"} and isinstance(value, int | float):
            entries.append({
                "kind": "value",
                "label": _stat_label(key),
                "value": _format_bytes_with_raw(int(value)),
            })
            continue
        if isinstance(value, dict) and "edges" in value and "counts" in value:
            entries.append(_prepare_histogram_entry(key, value, include_js_state=include_js_state))
        else:
            entries.append({
                "kind": "value",
                "label": _stat_label(key),
                "value": _format_stat_value(key, value),
            })
    return entries


def _build_overview_rows(
    report: ReportContext,
    *,
    input_path: Path | None,
    output_path: Path | None,
    asset_prefix: str | None,
) -> list[dict[str, str]]:
    rows: list[tuple[str, str]] = [
        ("Profile", f"{report.profile} v{report.profile_version}"),
        ("Report Level", report.level),
        ("Output", str(output_path or report.output_path)),
        ("Input", str(input_path) if input_path is not None else "n/a"),
        ("Started", _format_datetime(report.started_at)),
        ("Finished", _format_datetime(report.finished_at)),
        ("Total Ops", str(len(report.ops))),
        ("Elapsed", f"{report.total_elapsed_ms / 1000.0:.3f}s"),
        ("Artifacts", str(len(report.artifacts))),
        ("Views", str(len(report.views))),
    ]
    if report.view_metrics_csv:
        csv_path = _prefix_asset_path(report.view_metrics_csv, asset_prefix)
        rows.append(("Metrics CSV", csv_path or report.view_metrics_csv))
    return [{"label": label, "value": value} for label, value in rows]


def _slugify(text: str) -> str:
    """Convert text to a URL-safe slug."""
    normalized = text.lower().replace(" ", "-").replace("_", "-")
    safe = "".join(char if char.isalnum() or char == "-" else "" for char in normalized)
    return safe.strip("-") or "item"


def _is_displayable_image_artifact(artifact: Artifact) -> bool:
    """Check if artifact is a browser-displayable image."""
    if not artifact.kind:
        return False
    kind_lower = artifact.kind.lower()
    return kind_lower in {
        "image/png",
        "image/webp",
        "image/avif",
        "image/jpg",
        "image/jpeg",
    }


def _build_size_groups(
    entries: list[tuple[Artifact, int]],
    *,
    asset_prefix: str | None,
) -> list[dict[str, Any]]:
    if not entries:
        return []
    total = float(sum(size for _, size in entries) or 1.0)
    grouped_entries = _group_artifacts(entries)
    groups: list[tuple[int, dict[str, Any]]] = []
    for label, artifacts in grouped_entries.items():
        group_total = sum(size for _, size in artifacts)
        percent = (group_total / total * 100.0) if total else 0.0
        image_artifacts = [item for item in artifacts if _is_displayable_image_artifact(item[0])]
        first_image_path_raw = image_artifacts[0][0].path if image_artifacts else None
        first_image_path = _prefix_asset_path(first_image_path_raw, asset_prefix) if first_image_path_raw else None
        anchor = _slugify(label)
        groups.append((
            group_total,
            {
                "label": label,
                "size": _format_bytes_with_raw(group_total),
                "percent": f"{percent:.1f}%",
                "width": f"{max(percent, 0.5):.3f}",
                "size_bytes": int(group_total),
                "percent_value": float(f"{percent:.1f}"),
                "files": sorted(f"{artifact.path} — {_format_bytes_with_raw(size)}" for artifact, size in artifacts),
                "has_images": bool(image_artifacts),
                "preview_image": first_image_path,
                "anchor": anchor,
            },
        ))
    groups.sort(key=lambda item: item[0], reverse=True)
    return [entry for _, entry in groups]


_FIELD_LABEL_OVERRIDES = {
    "sh": "Spherical Harmonics",
    "covariances": "Covariances",
    "misc": "Misc",
}


def _format_field_label(name: str) -> str:
    lowered = name.lower()
    if lowered in _FIELD_LABEL_OVERRIDES:
        return _FIELD_LABEL_OVERRIDES[lowered]
    return lowered.replace("_", " ").title()


def _format_field_details(files: list[dict[str, Any]]) -> str:
    count = len(files)
    if count == 0:
        return "No artifacts"
    if count == 1:
        return "1 artifact"
    return f"{count} artifacts"


def _format_detail_files(detail_files: Any) -> list[str]:
    if not isinstance(detail_files, list):
        return []
    formatted: list[str] = []
    for entry in detail_files:
        if not isinstance(entry, dict):
            continue
        path = entry.get("path") or "Unknown"
        size = int(entry.get("bytes", 0) or 0)
        tags = entry.get("tags") or []
        suffix = f" ({', '.join(tags)})" if tags else ""
        formatted.append(f"{path}{suffix} — {_format_bytes_with_raw(size)}")
    return formatted


def _format_compression(bytes_value: int, raw_bytes: int | None) -> tuple[str, float]:
    if raw_bytes is None or raw_bytes <= 0:
        return ("—", 0.0)
    if bytes_value <= 0:
        return ("inf", float("inf"))
    ratio = raw_bytes / bytes_value
    return (f"{ratio:.2f}x", ratio)


def _coerce_sub_bucket_payloads(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        return [data]
    if isinstance(data, list):
        return [entry for entry in data if isinstance(entry, dict)]
    return []


def _format_sub_bucket_label(mode: str | None, key: str, parent_label: str) -> str:
    if mode == "dc_rest":
        return {"dc": "DC", "rest": "Rest"}.get(key, key.upper())
    if mode == "bands":
        return f"Band {key}"
    if mode == "quat_scale":
        mapping = {"quaternions": "Quaternions", "scales": "Scales"}
        return mapping.get(key, key.title())
    if mode == "cov_parts":
        return f"Covariances {key}"
    return f"{parent_label} {key}" if parent_label else key.title()


def _extract_raw_sub_value(raw_modes: Any, mode: str | None, key: str) -> int | None:
    if not isinstance(raw_modes, dict) or not mode:
        return None
    mode_map = raw_modes.get(mode)
    if not isinstance(mode_map, dict):
        return None
    value = mode_map.get(str(key))
    if not isinstance(value, int | float) or value <= 0:
        return None
    return int(value)


def _format_child_rows(
    *,
    parent_name: str,
    parent_label: str,
    field_data: dict[str, Any],
    total_bytes: float,
    parent_offset: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    raw_modes = field_data.get("raw_modes")
    child_offset = parent_offset
    for payload in _coerce_sub_bucket_payloads(field_data.get("sub_buckets")):
        mode = payload.get("mode")
        values = payload.get("values")
        if not isinstance(values, dict):
            continue
        for key, raw_value in values.items():
            size_bytes = int(raw_value) if isinstance(raw_value, int | float) else 0
            if size_bytes <= 0:
                continue
            percent = (size_bytes / total_bytes * 100.0) if total_bytes > 0 else 0.0
            raw_sub = _extract_raw_sub_value(raw_modes, str(mode) if mode else None, str(key))
            compression_display, compression_value = _format_compression(size_bytes, raw_sub)
            rows.append({
                "name": f"{parent_name}:{key}",
                "label": _format_sub_bucket_label(str(mode) if mode else None, str(key), parent_label),
                "size": _format_bytes_with_raw(size_bytes),
                "percent": f"{percent:.1f}%",
                "width": f"{percent:.3f}",
                "size_bytes": size_bytes,
                "percent_value": float(f"{percent:.1f}"),
                "details": "",
                "compression": compression_display,
                "compression_value": compression_value,
                "depth": 1,
                "detail_files": [],
                "offset": f"{child_offset:.3f}",
                "offset_value": child_offset,
            })
            child_offset += percent
    return rows


def _format_size_by_field_rows(size_by_field: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not size_by_field:
        return []
    total_bytes = float(size_by_field.get("total_bytes", 0.0) or 0.0)
    fields = size_by_field.get("fields") or []
    rows: list[dict[str, Any]] = []
    cumulative_offset = 0.0
    for field in fields:
        name = str(field.get("name", ""))
        bytes_value = int(field.get("bytes", 0) or 0)
        percent_fraction = float(field.get("percent", 0.0) or 0.0)
        percent_value = percent_fraction * 100.0
        files = field.get("files") or []
        details = _format_field_details(files if isinstance(files, list) else [])
        raw_bytes = field.get("raw_bytes")
        raw_bytes_int = int(raw_bytes) if isinstance(raw_bytes, int | float) else None
        compression_display, compression_value = _format_compression(bytes_value, raw_bytes_int)
        offset_value = cumulative_offset
        cumulative_offset += percent_value
        row = {
            "name": name,
            "label": _format_field_label(name),
            "size": _format_bytes_with_raw(bytes_value),
            "percent": f"{percent_value:.1f}%",
            "width": f"{percent_value:.3f}",
            "size_bytes": int(bytes_value),
            "percent_value": float(f"{percent_value:.1f}"),
            "details": details,
            "compression": compression_display,
            "compression_value": compression_value,
            "depth": 0,
            "detail_files": _format_detail_files(field.get("detail_files")),
            "offset": f"{offset_value:.3f}",
            "offset_value": offset_value,
        }
        rows.append(row)
        rows.extend(
            _format_child_rows(
                parent_name=name,
                parent_label=str(row["label"]),
                field_data=field,
                total_bytes=total_bytes,
                parent_offset=offset_value,
            )
        )
    return rows


def _build_timeline_rows(report: ReportContext) -> list[dict[str, Any]]:
    if not report.ops:
        return []
    total = report.total_elapsed_ms
    if total <= 0.0:
        total = sum(event.elapsed_ms for event in report.ops) or 1.0
    category_labels = {
        "io": "I/O",
        "compute": "Compute",
        "other": "Other",
        "unknown": "Unknown",
    }
    rows: list[dict[str, Any]] = []
    for event in sorted(report.ops, key=lambda item: item.elapsed_ms, reverse=True):
        category_key = (event.category or "compute").lower()
        if category_key not in category_labels:
            category_key = "other"
        category_label = category_labels[category_key]
        field_info = _format_field_summary(event.input_fields, event.output_fields)
        percent = event.elapsed_ms / total * 100.0 if total else 0.0
        tooltip = f"#{event.index} {event.op_type} — {event.elapsed_ms:.2f} ms ({percent:.1f}%) · {category_label}"
        field_details: list[str] = []
        if field_info["inputs"]:
            field_details.append(f"in: {', '.join(field_info['inputs'])}")
        if field_info["outputs"] and field_info["outputs"] != field_info["inputs"]:
            field_details.append(f"out: {', '.join(field_info['outputs'])}")
        if field_details:
            tooltip += f" · Fields ({'; '.join(field_details)})"
        rows.append({
            "index": event.index,
            "op_type": event.op_type,
            "elapsed_ms": f"{event.elapsed_ms:.2f} ms",
            "elapsed_ms_value": float(f"{event.elapsed_ms:.2f}"),
            "percent": f"{percent:.1f}%",
            "percent_value": float(f"{percent:.1f}"),
            "width": f"{max(percent, 0.5):.3f}",
            "category": category_key,
            "category_label": category_label,
            "field_summary": field_info["summary"],
            "tooltip": tooltip,
        })
    return rows


def _build_timing_group_rows(report: ReportContext) -> list[dict[str, Any]]:
    groups = build_timing_groups(report)
    total = sum(float(group["elapsed_ms"]) for group in groups) or 1.0
    rows: list[dict[str, Any]] = []
    for group in groups:
        elapsed_ms = float(group["elapsed_ms"])
        cuda_event_count = int(group["cuda_event_count"])
        cuda_elapsed_ms = float(group["cuda_elapsed_ms"])
        percent = elapsed_ms / total * 100.0
        rows.append({
            "timing_label": group["timing_label"],
            "timing_label_source": group["timing_label_source"],
            "elapsed_ms": _format_elapsed_ms(elapsed_ms),
            "elapsed_ms_value": float(f"{elapsed_ms:.2f}"),
            "cuda_elapsed_ms": _format_elapsed_ms(cuda_elapsed_ms) if cuda_event_count > 0 else "",
            "cuda_elapsed_ms_value": float(f"{cuda_elapsed_ms:.2f}") if cuda_event_count > 0 else -1.0,
            "percent": f"{percent:.1f}%",
            "percent_value": float(f"{percent:.1f}"),
            "event_count": group["event_count"],
            "event_indices": ", ".join(f"#{index:02d}" for index in group["event_indices"]),
            "transforms": ", ".join(group["transforms"]),
        })
    return rows


def _format_image_metadata_display(metadata: dict[str, Any]) -> dict[str, Any]:
    """Format raw image metadata into display strings."""
    result: dict[str, Any] = {}

    # Resolution
    if metadata.get("width"):
        result["resolution"] = f"{metadata.get('width')}x{metadata.get('height')}"
    else:
        result["resolution"] = None

    # Mode display name
    mode_display = metadata.get("mode")
    if mode_display == "L":
        mode_display = "Grayscale"
    elif mode_display == "LA":
        mode_display = "Grayscale+Alpha"
    result["mode"] = mode_display

    # Channels
    channels = metadata.get("channels")
    if channels:
        result["channels"] = f"{channels} channel{'s' if channels != 1 else ''}"
    else:
        result["channels"] = None

    return result


def _build_output_images_section(
    entries: list[tuple[Artifact, int]],
    *,
    asset_prefix: str | None,
    container: SceneContainer | None,
) -> list[dict[str, Any]]:
    """Build output images section showing displayable compression artifacts."""
    if not entries:
        return []

    # Group artifacts by field, filtering for displayable images
    size_lookup: dict[str, list[tuple[Artifact, int]]] = defaultdict(list)
    for artifact, size in entries:
        if _is_displayable_image_artifact(artifact):
            label = _artifact_label(artifact)
            size_lookup[label].append((artifact, size))

    if not size_lookup:
        return []

    # Build output structure
    output_groups: list[dict[str, Any]] = []

    def _group_total(label: str) -> int:
        return sum(size for _, size in size_lookup[label])

    for label in sorted(size_lookup.keys(), key=_group_total, reverse=True):
        images_data = []
        labeled_sizes = size_lookup[label]
        for artifact, size in sorted(labeled_sizes, key=lambda item: item[1], reverse=True):
            path = _prefix_asset_path(artifact.path, asset_prefix)
            if path:
                metadata = (
                    _extract_image_metadata(tensor_to_bytes(container.get(artifact.path, device="cpu")))
                    if container is not None
                    else {}
                )
                display = _format_image_metadata_display(metadata)

                images_data.append({
                    "path": path,
                    "size": _format_bytes_with_raw(size),
                    "alt": f"{label} - {artifact.path}",
                    "format": metadata.get("format"),
                    "resolution": display["resolution"],
                    "mode": display["mode"],
                    "channels": display["channels"],
                    "chroma_subsampling": metadata.get("chroma_subsampling"),
                    "is_tall": metadata.get("is_tall", False),
                    "truncated_height": metadata.get("truncated_height"),
                    "full_height": metadata.get("height"),
                    "width": metadata.get("width"),
                })

        if images_data:
            output_groups.append({
                "label": label,
                "anchor": _slugify(label),
                "images": images_data,
                "total_size": _format_bytes(_group_total(label)),
                "count": len(images_data),
            })

    return output_groups


def _build_transform_sections(
    report: ReportContext,
    *,
    include_js_state: dict[str, bool],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[OpEvent]] = defaultdict(list)
    for event in report.ops:
        if event.stats:
            grouped[event.op_type].append(event)
    if not grouped:
        return []
    sections: list[dict[str, Any]] = []
    for transform, events in sorted(grouped.items()):
        section_entries = []
        for event in events:
            field_info = _format_field_summary(event.input_fields, event.output_fields)
            heading_summary = field_info["summary"]
            if transform == "codebook_quantize":
                stats = event.stats or {}
                component_rows, remaining = _build_codebook_component_rows(stats)
                stat_entries: list[dict[str, Any]] = []
                stat_entries.extend(_build_codebook_summary_entries(stats))
                stat_entries.extend(_build_codebook_spread_entries(stats))
                stat_entries.extend(_build_codebook_additional_entries(stats, include_js_state=include_js_state))
                histogram_stats = stats.get("histogram")
                if isinstance(histogram_stats, dict):
                    histogram_entry = _render_codebook_histogram(histogram_stats, include_js_state=include_js_state)
                    stat_entries.append(histogram_entry)
                value_plot = _render_codebook_values_plot(stats, include_js_state=include_js_state)
                if value_plot:
                    stat_entries.append(value_plot)
                section_entries.append({
                    "type": "codebook",
                    "index": event.index,
                    "heading": f"{transform}: {heading_summary}" if heading_summary else transform,
                    "subtitle": f"Op #{event.index}",
                    "stats": stat_entries,
                    "per_component_rows": component_rows,
                    "per_component_remaining": remaining,
                })
            else:
                event_stats = event.stats or {}
                stats_entries = (
                    _build_cluster_entries(event_stats, include_js_state=include_js_state)
                    if transform == "cluster"
                    else _normalize_stat_entries(event_stats, include_js_state=include_js_state)
                )
                section_entries.append({
                    "type": "generic",
                    "index": event.index,
                    "heading": f"{transform}: {heading_summary}" if heading_summary else transform,
                    "subtitle": f"Op #{event.index}",
                    "stats": stats_entries,
                })
        sections.append({"name": transform, "entries": section_entries})
    return sections


def _build_metric_rows(report: ReportContext) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None]:
    if not report.metric_summary:
        return [], [], None
    ordered = list(report.metric_summary.items())
    baseline_variant, baseline_metrics = ordered[0]
    header_keys = _metric_display_order(*[metrics for _, metrics in ordered])
    headers = []
    for key in header_keys:
        meta = _METRIC_META.get(key, {})
        base_label = meta.get("label", key)
        arrow = "↑" if meta.get("higher_is_better", True) else "↓"
        headers.append({"key": key, "label": f"{base_label} {arrow}"})
    rows: list[dict[str, Any]] = []
    for variant, metrics in ordered:
        cells: list[dict[str, Any]] = []
        for header in headers:
            key = header["key"]
            value = metrics.get(key)
            cell: dict[str, Any] = {
                "value": _format_metric_value_for_key(key, value),
                "show_delta": False,
                "sort": _coerce_float(value),
            }
            if variant != baseline_variant:
                delta_info = _compute_metric_delta(key, baseline_metrics.get(key), value)
                if delta_info is not None:
                    cell.update(delta_info)
            cells.append(cell)
        size_ratio = None
        if variant != baseline_variant:
            base_size = _coerce_float(baseline_metrics.get("size_bytes"))
            current_size = _coerce_float(metrics.get("size_bytes"))
            if base_size is not None and current_size is not None and current_size > 0:
                ratio = base_size / current_size
                size_ratio = f"Size ratio ({baseline_variant}/{variant}): {ratio:.2f}:1"
        rows.append({
            "variant": variant,
            "is_baseline": variant == baseline_variant,
            "cells": cells,
            "size_ratio": size_ratio,
        })
    return headers, rows, baseline_variant


def _build_view_summary_table(
    report: ReportContext,
    baseline_variant: str | None,
    *,
    asset_prefix: str | None,
    compare_variant: str | None = None,
) -> list[dict[str, Any]]:
    """Build summary table of all views sorted by PSNR loss."""
    if not report.views or not baseline_variant:
        return []

    summary_rows = []
    for view in report.views:
        if baseline_variant not in view.metrics:
            continue

        baseline_metrics = view.metrics[baseline_variant]
        compressed_metrics = None
        compressed_image = None
        if compare_variant is not None and compare_variant in view.metrics:
            compressed_metrics = view.metrics[compare_variant]
            compressed_image = view.images.get(compare_variant)
        else:
            for variant_key in ("after_saved", "before_compressed", "compressed", "encoded", "sog", "quantized"):
                if variant_key in view.metrics:
                    compressed_metrics = view.metrics[variant_key]
                    compressed_image = view.images.get(variant_key)
                    break

        if not compressed_metrics:
            continue

        # Calculate deltas for key metrics
        psnr_baseline = baseline_metrics.get("psnr", float("nan"))
        psnr_compressed = compressed_metrics.get("psnr", float("nan"))
        lpips_baseline = baseline_metrics.get("lpips", float("nan"))
        lpips_compressed = compressed_metrics.get("lpips", float("nan"))
        ssim_baseline = baseline_metrics.get("ssim", float("nan"))
        ssim_compressed = compressed_metrics.get("ssim", float("nan"))

        psnr_delta = (
            psnr_compressed - psnr_baseline
            if not (math.isnan(psnr_baseline) or math.isnan(psnr_compressed))
            else float("nan")
        )
        lpips_delta = (
            lpips_compressed - lpips_baseline
            if not (math.isnan(lpips_baseline) or math.isnan(lpips_compressed))
            else float("nan")
        )
        ssim_delta = (
            ssim_compressed - ssim_baseline
            if not (math.isnan(ssim_baseline) or math.isnan(ssim_compressed))
            else float("nan")
        )

        summary_rows.append({
            "index": view.index,
            "name": view.name or f"View {view.index}",
            "image_path": _prefix_asset_path(compressed_image, asset_prefix),
            "psnr_baseline": psnr_baseline,
            "psnr_compressed": psnr_compressed,
            "psnr_delta": psnr_delta,
            "lpips_baseline": lpips_baseline,
            "lpips_compressed": lpips_compressed,
            "lpips_delta": lpips_delta,
            "ssim_baseline": ssim_baseline,
            "ssim_compressed": ssim_compressed,
            "ssim_delta": ssim_delta,
        })

    # Sort by PSNR delta (most negative first = most loss)
    summary_rows.sort(
        key=lambda row: cast(float, row["psnr_delta"]) if not math.isnan(cast(float, row["psnr_delta"])) else 0.0
    )

    return summary_rows


def _build_view_cards(
    report: ReportContext,
    variants: list[str],
    baseline_variant: str | None,
    *,
    asset_prefix: str | None,
    preferred_primary_variant: str | None = None,
    preferred_hover_variant: str | None = None,
) -> list[dict[str, Any]]:
    if not report.views:
        return []
    cards: list[dict[str, Any]] = []
    asset_root = Path(report.assets_root) if report.assets_root else None
    output_root = Path(report.output_path)
    for view in report.views:
        image_variants = {
            key: value
            for key, value in view.images.items()
            if key not in {"diff"} and not key.startswith("diff_gt::") and not key.startswith("diff_ref::")
        }
        if preferred_primary_variant and preferred_primary_variant in image_variants:
            primary_variant = preferred_primary_variant
        else:
            primary_variant = (
                _select_variant(
                    _PRIMARY_VARIANT_PREFERENCES,
                    image_variants,
                )
                or _select_variant(tuple(variants), image_variants)
                or next(iter(image_variants), "")
            )
        if (
            preferred_hover_variant
            and preferred_hover_variant in image_variants
            and preferred_hover_variant != primary_variant
        ):
            hover_variant = preferred_hover_variant
        else:
            hover_variant = (
                _select_variant(
                    _BASELINE_VARIANT_PREFERENCES,
                    image_variants,
                )
                or primary_variant
            )
        if hover_variant == primary_variant:
            hover_variant = (
                _select_variant(
                    tuple(variant for variant in image_variants if variant != primary_variant), image_variants
                )
                or primary_variant
            )
        primary_entry, primary_dims = _make_image_entry(
            view=view,
            role="primary",
            variant=primary_variant,
            fallback_label=_variant_label(primary_variant, "Compressed"),
            raw_path=view.images.get(primary_variant),
            asset_prefix=asset_prefix,
            asset_root=asset_root,
            output_root=output_root,
        )
        if not primary_entry:
            continue
        overlay_entries: list[dict[str, Any]] = []
        hover_order: list[str] = []

        def _append_overlay(
            candidate_variant: str | None,
            *,
            fallback_label: str,
            primary: str = primary_variant,
            existing: list[str] = hover_order,
            overlays: list[dict[str, Any]] = overlay_entries,
            image_lookup: dict[str, str] = view.images,
            view_ref: ViewComparison = view,
            asset_pref: str | None = asset_prefix,
            asset_root_path: Path | None = asset_root,
            output_root_path: Path = output_root,
        ) -> None:
            if not candidate_variant or candidate_variant == primary or candidate_variant in existing:
                return
            entry, _dims = _make_image_entry(
                view=view_ref,
                role="overlay",
                variant=candidate_variant,
                fallback_label=_variant_label(candidate_variant, fallback_label),
                raw_path=image_lookup.get(candidate_variant),
                asset_prefix=asset_pref,
                asset_root=asset_root_path,
                output_root=output_root_path,
            )
            if entry:
                overlays.append(entry)
                existing.append(candidate_variant)

        _append_overlay(hover_variant, fallback_label="Uncompressed")
        _append_overlay("after_memory", fallback_label="Fine-tuned (Memory)")
        _append_overlay("before_compressed", fallback_label="Baseline (Compressed)")
        primary_name = _VARIANT_LABELS.get(primary_variant, primary_variant) if primary_variant else "Primary"
        hover_name = _VARIANT_LABELS.get(hover_variant, hover_variant) if hover_variant else "Baseline"
        diff_label = f"Diff ({primary_name} - {hover_name})"
        _append_overlay("diff", fallback_label=diff_label)

        for variant in variants:
            diff_gt_key = f"diff_gt::{variant}"
            if diff_gt_key in view.images:
                _append_overlay(diff_gt_key, fallback_label=f"Diff ({variant} - gt)")

        reference_name = hover_variant or "reference"
        for variant in variants:
            if variant in {reference_name, primary_variant}:
                continue
            diff_ref_key = f"diff_ref::{variant}"
            if diff_ref_key in view.images:
                _append_overlay(diff_ref_key, fallback_label=f"Diff ({variant} - {reference_name})")

        ground_truth_variant = _select_variant(
            ("ground_truth", "target", "reference_gt"),
            view.images,
        )
        _append_overlay(ground_truth_variant, fallback_label="Ground Truth")

        metric_dicts = list(view.metrics.values())
        headers = _view_metric_headers(metric_dicts)
        view_baseline_variant = _select_view_baseline_variant(baseline_variant, view.metrics)
        variant_order = _ordered_view_variants(variants, view.metrics)
        metric_rows = _build_view_metric_rows_for_view(
            headers=headers,
            variant_order=variant_order,
            metrics=view.metrics,
            baseline_variant=view_baseline_variant,
        )
        cards.append({
            "index": view.index,
            "title": view.name or f"View {view.index}",
            "primary_image": primary_entry,
            "overlay_images": overlay_entries,
            "primary_variant": primary_entry["variant"] if primary_entry else None,
            "default_overlay": hover_order[0] if hover_order else None,
            "hover_sequence": hover_order,
            "metric_headers": headers,
            "metrics": metric_rows,
            "has_diff": any(variant == "diff" or variant.startswith("diff_") for variant in hover_order),
            "aspect_ratio": _aspect_ratio_from_dimensions(primary_dims),
        })
    return cards


def _build_context(
    report: ReportContext,
    *,
    input_path: Path | None,
    output_path: Path | None,
    asset_prefix: str | None,
    container: SceneContainer | None,
    view_summary_compare_variant: str | None = None,
    view_primary_variant: str | None = None,
    view_hover_variant: str | None = None,
    trace_rows: list[dict[str, Any]] | None = None,
    trace_markdown_path: str | None = None,
    pseudocode_block: str | None = None,
    pseudocode_markdown_path: str | None = None,
    config_download_href: str | None = None,
) -> dict[str, Any]:
    artifact_entries = collect_artifact_entries(report, container)
    variants = _determine_variants(report)
    attribute_stats_rows = _format_attribute_stats_rows(report.attribute_stats)
    attribute_total_display = _format_int(report.attribute_stats_total)
    report_level_label = _REPORT_LEVEL_LABELS.get(report.level, report.level.title())
    renders_skipped = report.level == "stats"
    pipeline_trace_rows = trace_rows if trace_rows is not None else _build_pipeline_trace_rows(report)
    overview_rows = _build_overview_rows(
        report,
        input_path=input_path,
        output_path=output_path,
        asset_prefix=asset_prefix,
    )
    size_groups = _build_size_groups(artifact_entries, asset_prefix=asset_prefix)
    size_by_field_data = report.ensure_size_by_field(
        container=container,
        artifact_entries=artifact_entries,
    )
    size_by_field_rows = _format_size_by_field_rows(size_by_field_data)
    best_of_image_groups = _format_best_of_image_groups(report.best_of_image_groups)
    plotly_state = {"include_js": True}
    output_images = _build_output_images_section(
        artifact_entries,
        asset_prefix=asset_prefix,
        container=container,
    )
    timeline_rows = _build_timeline_rows(report)
    timing_group_rows = _build_timing_group_rows(report)
    transform_sections = _build_transform_sections(report, include_js_state=plotly_state)
    metric_headers, metric_rows, baseline_variant = _build_metric_rows(report)
    view_summary_table = _build_view_summary_table(
        report,
        baseline_variant,
        asset_prefix=asset_prefix,
        compare_variant=view_summary_compare_variant,
    )
    view_cards = _build_view_cards(
        report,
        variants,
        baseline_variant,
        asset_prefix=asset_prefix,
        preferred_primary_variant=view_primary_variant,
        preferred_hover_variant=view_hover_variant,
    )

    config_name = report.encoding_config_name or report.profile
    config_yaml = report.encoding_config_yaml

    return {
        "profile": report.profile,
        "profile_version": report.profile_version,
        "report_level": report.level,
        "report_level_label": report_level_label,
        "config_name": config_name,
        "config_yaml": config_yaml,
        "config_download_href": config_download_href,
        "renders_skipped": renders_skipped,
        "overview_rows": overview_rows,
        "attribute_stats": attribute_stats_rows,
        "attribute_stats_total": report.attribute_stats_total,
        "attribute_stats_total_display": attribute_total_display,
        "timeline_rows": timeline_rows,
        "timing_group_rows": timing_group_rows,
        "size_groups": size_groups,
        "size_by_field": size_by_field_rows,
        "best_of_image_groups": best_of_image_groups,
        "output_images": output_images,
        "metric_headers": metric_headers,
        "metric_rows": metric_rows,
        "transform_sections": transform_sections,
        "view_summary_table": view_summary_table,
        "view_cards": view_cards,
        "warnings": report.warnings,
        "pipeline_trace_rows": pipeline_trace_rows,
        "pipeline_trace_markdown": trace_markdown_path,
        "pipeline_pseudocode_block": pseudocode_block,
        "pipeline_pseudocode_markdown": pseudocode_markdown_path,
    }


def _format_attribute_stats_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for row in rows:
        input_stats = row.get("input") or {}
        output_stats = row.get("output") or {}

        def _num(v: Any) -> float | None:
            return _coerce_float(v)

        def _intlike(v: Any) -> int | None:
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, int):
                return v
            if isinstance(v, float):
                if math.isnan(v):
                    return None
                return int(v)
            return None

        formatted.append({
            "label": row.get("label", ""),
            "depth": int(row.get("depth", 0) or 0),
            "input": {
                "min": _format_float(input_stats.get("min"), precision=2),
                "max": _format_float(input_stats.get("max"), precision=2),
                "mean": _format_float(input_stats.get("mean"), precision=2),
                "std": _format_float(input_stats.get("std"), precision=2),
                "unique_count": _format_int(input_stats.get("unique_count")),
                "unique_ratio": _format_percent(input_stats.get("unique_ratio"), precision=2),
            },
            "input_raw": {
                "min": _num(input_stats.get("min")),
                "max": _num(input_stats.get("max")),
                "mean": _num(input_stats.get("mean")),
                "std": _num(input_stats.get("std")),
                "unique_count": _intlike(input_stats.get("unique_count")),
                "unique_ratio": (_num(input_stats.get("unique_ratio")) or 0.0) * 100.0
                if _num(input_stats.get("unique_ratio")) is not None
                else None,
            },
            "output": {
                "min": _format_float(output_stats.get("min"), precision=2),
                "max": _format_float(output_stats.get("max"), precision=2),
                "mean": _format_float(output_stats.get("mean"), precision=2),
                "std": _format_float(output_stats.get("std"), precision=2),
                "unique_count": _format_int(output_stats.get("unique_count")),
                "unique_ratio": _format_percent(output_stats.get("unique_ratio"), precision=2),
            },
            "output_raw": {
                "min": _num(output_stats.get("min")),
                "max": _num(output_stats.get("max")),
                "mean": _num(output_stats.get("mean")),
                "std": _num(output_stats.get("std")),
                "unique_count": _intlike(output_stats.get("unique_count")),
                "unique_ratio": (_num(output_stats.get("unique_ratio")) or 0.0) * 100.0
                if _num(output_stats.get("unique_ratio")) is not None
                else None,
            },
        })
    return formatted


def render_html_report(
    report: ReportContext,
    *,
    input_path: Path | None = None,
    output_path: Path | None = None,
    asset_prefix: str | None = None,
    container: SceneContainer | None = None,
    view_summary_compare_variant: str | None = None,
    view_primary_variant: str | None = None,
    view_hover_variant: str | None = None,
    pipeline_trace_rows: list[dict[str, Any]] | None = None,
    trace_markdown_path: str | None = None,
    pipeline_pseudocode_block: str | None = None,
    pseudocode_markdown_path: str | None = None,
    config_download_href: str | None = None,
    extra_context: dict[str, Any] | None = None,
) -> str:
    context = _build_context(
        report,
        input_path=input_path,
        output_path=output_path,
        asset_prefix=asset_prefix,
        container=container,
        view_summary_compare_variant=view_summary_compare_variant,
        view_primary_variant=view_primary_variant,
        view_hover_variant=view_hover_variant,
        trace_rows=pipeline_trace_rows,
        trace_markdown_path=trace_markdown_path,
        pseudocode_block=pipeline_pseudocode_block,
        pseudocode_markdown_path=pseudocode_markdown_path,
        config_download_href=config_download_href,
    )
    if extra_context:
        context.update(extra_context)
    return build_html_document(context)


def _copy_report_assets(
    *,
    report: ReportContext,
    container: SceneContainer | None,
    assets_dest: Path,
) -> None:
    """Copy evaluation assets and the output's images to the destination folder."""
    # Copy evaluation assets (rendered views, diffs, ground truth)
    if report.assets_root:
        assets_src = Path(report.assets_root)
        if assets_src.exists() and assets_src.resolve() != assets_dest.resolve():
            shutil.copytree(assets_src, assets_dest, dirs_exist_ok=True)

    # The images come from the container, so a folder and an archive output give the same report
    if container is not None:
        for artifact in report.artifacts:
            if _is_displayable_image_artifact(artifact):
                dest_file = assets_dest / artifact.path
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                dest_file.write_bytes(tensor_to_bytes(container.get(artifact.path, device="cpu")))


def _derive_report_file_info(report: ReportContext, description: str | None) -> tuple[str, str]:
    timestamp_source = report.finished_at or report.started_at
    timestamp = timestamp_source.astimezone().strftime("%Y-%m-%d_%H-%M-%S")
    slug = description or report.profile
    safe_slug = "-".join(part for part in slug.replace("/", "-").split("-") if part)
    if not safe_slug:
        safe_slug = "report"
    return timestamp, safe_slug


def _render_trace_markdown(report: ReportContext, rows: list[dict[str, Any]]) -> str:
    lines = [
        f"# Pipeline Trace — {report.profile}",
        "",
        f"- Profile version: {report.profile_version}",
        f"- Report level: {report.level}",
        f"- Output path: {report.output_path}",
        f"- Started: {_format_datetime(report.started_at)}",
        f"- Finished: {_format_datetime(report.finished_at)}",
        f"- Operations recorded: {len(rows)}",
        "",
        "## Operations",
    ]
    if not rows:
        lines.append("_No trace entries were recorded for this run._")
        lines.append("")
        return "\n".join(lines)
    for row in rows:
        lines.append(f"### #{row['index']:02d} {row['op_type']} — {row['elapsed_display']}")
        field_summary = row.get("field_summary", {})
        summary_text = field_summary.get("summary") if isinstance(field_summary, dict) else None
        if summary_text:
            lines.append(f"*Fields*: {summary_text}")
        params_summary = row.get("params_summary") or "—"
        lines.append(f"*Params*: `{params_summary}`")
        description = row.get("description")
        if description:
            lines.append(f"*What it does*: {description}")
        inputs = row.get("inputs") or []
        outputs = row.get("outputs") or []
        if inputs:
            lines.extend(_format_trace_table_markdown("Inputs", inputs))
        else:
            lines.append("_Inputs_: (none)")
            lines.append("")
        if outputs:
            lines.extend(_format_trace_table_markdown("Outputs", outputs))
        else:
            lines.append("_Outputs_: (none)")
            lines.append("")
        pseudocode = row.get("pseudocode")
        if pseudocode:
            lines.append("```py")
            lines.append(pseudocode.rstrip())
            lines.append("```")
            lines.append("")
        lines.append("")
    return "\n".join(lines)


def _format_trace_table_markdown(label: str, entries: list[dict[str, Any]]) -> list[str]:
    lines = [f"**{label}:**", "", "| Field | Shape | Type | Dims |", "| --- | --- | --- | --- |"]
    for entry in entries:
        name = entry.get("name", "?")
        shape = entry.get("shape_display", "()")
        dtype = entry.get("dtype", "?")
        dims = entry.get("dim_semantics") or "—"
        lines.append(f"| `{name}` | {shape} | {dtype} | {dims} |")
    lines.append("")
    return lines


def _write_trace_markdown_file(
    *,
    destination: Path,
    filename: str,
    report: ReportContext,
    rows: list[dict[str, Any]],
) -> Path:
    markdown = _render_trace_markdown(report, rows)
    trace_path = destination / filename
    trace_path.write_text(markdown, encoding="utf-8")
    latest_path = destination / "latest_trace.md"
    latest_path.write_text(markdown, encoding="utf-8")
    return trace_path


def _write_pseudocode_markdown_file(
    *,
    destination: Path,
    filename: str,
    markdown: str,
) -> Path:
    pseudocode_path = destination / filename
    pseudocode_path.write_text(markdown, encoding="utf-8")
    latest_path = destination / "latest_pseudocode.md"
    latest_path.write_text(markdown, encoding="utf-8")
    return pseudocode_path


def write_html_report(
    *,
    report: ReportContext | None,
    destination: Path,
    input_path: Path | None = None,
    output_path: Path | None = None,
    description: str | None = None,
    container: SceneContainer | None = None,
    view_summary_compare_variant: str | None = None,
    view_primary_variant: str | None = None,
    view_hover_variant: str | None = None,
    extra_context: dict[str, Any] | None = None,
) -> Path | None:
    if report is None or report.is_off:
        return None
    destination.mkdir(parents=True, exist_ok=True)
    timestamp, safe_slug = _derive_report_file_info(report, description)
    html_filename = f"{timestamp}-{safe_slug}.html"
    trace_filename = f"{timestamp}-{safe_slug}-trace.md"
    timings_filename = f"{timestamp}-{safe_slug}-timings.csv"
    html_path = destination / html_filename

    # Use timestamped assets folder to avoid conflicts between different reports
    assets_folder_name = f"assets-{timestamp}-{safe_slug}"
    assets_dest = destination / assets_folder_name

    # Copy assets if there are any to copy
    if report.assets_root or container is not None:
        _copy_report_assets(report=report, container=container, assets_dest=assets_dest)
        asset_prefix = assets_folder_name
    else:
        asset_prefix = None

    trace_rows = _build_pipeline_trace_rows(report)
    pseudocode_artifact = build_pipeline_pseudocode(report, trace_rows)
    pseudocode_filename = f"{timestamp}-{safe_slug}-pseudocode.md" if pseudocode_artifact else None
    config_download_filename: str | None = None
    if report.encoding_config_yaml:
        config_download_filename = f"{timestamp}-{safe_slug}-config.yaml"
        (destination / config_download_filename).write_text(report.encoding_config_yaml, encoding="utf-8")
    write_timing_csv(
        report=report,
        destination=destination / timings_filename,
        format_name=report.encoding_config_name or report.profile,
    )
    html = render_html_report(
        report,
        input_path=input_path,
        output_path=output_path,
        asset_prefix=asset_prefix,
        container=container,
        view_summary_compare_variant=view_summary_compare_variant,
        view_primary_variant=view_primary_variant,
        view_hover_variant=view_hover_variant,
        pipeline_trace_rows=trace_rows,
        trace_markdown_path=trace_filename,
        pipeline_pseudocode_block=pseudocode_artifact.code_block if pseudocode_artifact else None,
        pseudocode_markdown_path=pseudocode_filename,
        config_download_href=config_download_filename,
        extra_context={"timings_csv_href": timings_filename, **(extra_context or {})},
    )
    html_path.write_text(html, encoding="utf-8")
    _write_trace_markdown_file(destination=destination, filename=trace_filename, report=report, rows=trace_rows)
    if pseudocode_artifact and pseudocode_filename:
        _write_pseudocode_markdown_file(
            destination=destination,
            filename=pseudocode_filename,
            markdown=pseudocode_artifact.markdown,
        )
    return html_path


def generate_html_report(
    report: ReportContext | dict[str, Any],
    out_html: Path,
    *,
    input_path: Path | None = None,
    output_path: Path | None = None,
    assets_dir: Path | None = None,
    container: SceneContainer | None = None,
    extra_context: dict[str, Any] | None = None,
) -> Path:
    """Render an HTML report from an in-memory ReportContext or serialized dictionary."""

    report_context = ReportContext.from_dict(report) if isinstance(report, dict) else report

    if report_context is None or report_context.is_off:
        raise ValueError("Cannot generate an HTML report when reporting is disabled.")

    out_html = out_html if isinstance(out_html, Path) else Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    asset_prefix: str | None = None
    if assets_dir is not None:
        assets_dir = assets_dir if isinstance(assets_dir, Path) else Path(assets_dir)
        if assets_dir.exists():
            assets_dest = out_html.parent / assets_dir.name
            if assets_dest.resolve() != assets_dir.resolve():
                shutil.copytree(assets_dir, assets_dest, dirs_exist_ok=True)
            asset_prefix = assets_dest.name

    trace_rows = _build_pipeline_trace_rows(report_context)
    pseudocode_artifact = build_pipeline_pseudocode(report_context, trace_rows)
    config_download_href: str | None = None
    if report_context.encoding_config_yaml:
        config_filename = f"{out_html.stem}-config.yaml"
        config_path = out_html.parent / config_filename
        config_path.write_text(report_context.encoding_config_yaml, encoding="utf-8")
        config_download_href = config_filename
    html = render_html_report(
        report_context,
        input_path=input_path,
        output_path=output_path,
        asset_prefix=asset_prefix,
        container=container,
        pipeline_trace_rows=trace_rows,
        pipeline_pseudocode_block=pseudocode_artifact.code_block if pseudocode_artifact else None,
        config_download_href=config_download_href,
        extra_context=extra_context,
    )
    out_html.write_text(html, encoding="utf-8")
    return out_html


def write_compare_summary_html(*, context: dict[str, Any], destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    html = build_compare_document(context)
    html_path = destination / "index.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path
