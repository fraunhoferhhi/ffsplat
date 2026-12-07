from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cli.metrics import format_metric_label, format_metric_value, get_ordered_metrics
from .context import Artifact, ReportContext
from .transform_stats import render_transform_stats_cli


@dataclass
class _SizeSummary:
    input_bytes: int | None
    output_bytes: int | None

    @property
    def compression_ratio(self) -> float | None:
        if self.input_bytes is None:
            return None
        if self.output_bytes is None or self.output_bytes == 0:
            return None
        return self.input_bytes / self.output_bytes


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


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except (OSError, FileNotFoundError):
        return None


def _directory_size(path: Path) -> int | None:
    total = 0
    stack: list[Path] = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file():
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir():
                            stack.append(Path(entry.path))
                    except (OSError, FileNotFoundError):
                        continue
        except (OSError, FileNotFoundError):
            continue
    return total


def _path_size(path: Path) -> int | None:
    try:
        if path.is_file():
            return _file_size(path)
        if path.is_dir():
            return _directory_size(path)
    except (OSError, FileNotFoundError):
        return None
    return None


def _collect_size_summary(
    report: ReportContext,
    *,
    input_path: Path | None,
    output_path: Path | None,
) -> _SizeSummary:
    input_bytes = _path_size(input_path) if input_path is not None else None
    artifact_total = report.total_artifact_bytes() if report.artifacts else 0
    output_bytes: int | None
    if artifact_total > 0:
        output_bytes = artifact_total
    elif output_path is not None:
        output_bytes = _path_size(output_path)
    else:
        output_bytes = None
    return _SizeSummary(input_bytes=input_bytes, output_bytes=output_bytes)


def _format_artifact_label(artifact: Artifact) -> str:
    if artifact.field:
        return artifact.field
    if artifact.kind:
        return artifact.kind
    return artifact.path


def _iter_artifact_rows(report: ReportContext, total_bytes: int | None) -> Iterable[str]:
    if not report.artifacts:
        return []
    total = total_bytes or 0
    rows: list[str] = []
    header = f"{'Bytes':>10}  {'%':>6}  Artifact"
    rows.append(header)
    entries = sorted(report.artifacts, key=lambda item: item.bytes, reverse=True)
    for artifact in entries:
        percent = (artifact.bytes / total * 100.0) if total else 0.0
        rows.append(f"{_format_bytes(artifact.bytes):>10}  {percent:>5.1f}  {_format_artifact_label(artifact)}")
    return rows


def render_cli_report(
    report: ReportContext,
    *,
    input_path: Path | None,
    output_path: Path | None,
    top_ops: int = 5,
) -> str:
    size_summary = _collect_size_summary(report, input_path=input_path, output_path=output_path)
    ratio = size_summary.compression_ratio

    header_parts = _render_size_clause(report, size_summary, ratio)

    lines: list[str] = [" — ".join(header_parts)]
    lines.extend(_render_paths(input_path=input_path, output_path=output_path))
    if report.level == "stats":
        lines.append("Views skipped at stats level.")
    lines.append(f"Runtime: {report.total_elapsed_ms / 1000.0:.3f}s across {len(report.ops)} ops")
    lines.extend(_render_top_ops(report, limit=top_ops))
    lines.extend(_render_artifacts(report, size_summary.output_bytes))
    lines.extend(_render_metrics(report))
    lines.extend(_render_warnings(report))
    diagnostics = render_transform_stats_cli(report)
    if diagnostics:
        lines.append("Diagnostics:")
        lines.extend(f"  {entry}" for entry in diagnostics)

    return "\n".join(lines)


def _unique_fields(fields: tuple[str, ...], limit: int = 4) -> tuple[str, str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for field in fields:
        if not field or field in seen:
            continue
        ordered.append(field)
        seen.add(field)
    if not ordered:
        return "", ""
    if len(ordered) <= limit:
        summary = ", ".join(ordered)
    else:
        summary = ", ".join([*ordered[:limit], f"+{len(ordered) - limit} more"])
    return summary, ", ".join(ordered)


def _format_field_flow(inputs: tuple[str, ...], outputs: tuple[str, ...]) -> str:
    input_summary, _ = _unique_fields(inputs)
    output_summary, _ = _unique_fields(outputs)
    if input_summary and output_summary:
        return f"in: {input_summary} -> out: {output_summary}"
    if input_summary:
        return f"in: {input_summary}"
    if output_summary:
        return f"out: {output_summary}"
    return ""


def _format_shape(shape: list[int]) -> str:
    if not shape:
        return "()"
    return f"({', '.join(str(dim) for dim in shape)})"


def _format_trace_fields(
    *,
    inputs: dict[str, dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    limit: int = 8,
) -> str:
    entries: list[str] = []

    def _append(items: dict[str, dict[str, Any]]) -> None:
        for name, info in items.items():
            shape = _format_shape(info.get("shape") or [])
            dtype = info.get("dtype", "?")
            semantics = info.get("dim_semantics")
            suffix = f" [{semantics}]" if semantics else ""
            entries.append(f"{name}:{shape} {dtype}{suffix}")

    _append(inputs)
    _append(outputs)
    if not entries:
        return ""
    if len(entries) > limit:
        extra = len(entries) - limit
        entries = [*entries[:limit], f"… (+{extra} more)"]
    return "; ".join(entries)


def render_trace_cli(report: ReportContext, *, max_field_details: int = 8) -> str:
    if report.is_off or not report.allow_basic:
        return ""
    lines: list[str] = []
    for event in report.ops:
        payload = event.trace
        if not isinstance(payload, dict):
            continue
        inputs = payload.get("inputs") or {}
        outputs = payload.get("outputs") or {}
        if not inputs and not outputs:
            continue
        head = f"#{event.index:02d} {event.op_type:<14} {event.elapsed_ms:7.2f} ms"
        flow = _format_field_flow(event.input_fields, event.output_fields)
        details = _format_trace_fields(inputs=inputs, outputs=outputs, limit=max_field_details)
        parts = [head]
        if flow:
            parts.append(flow)
        if details:
            parts.append(details)
        lines.append(" | ".join(parts))
    if not lines:
        return ""
    return "\n".join(["Trace:", *[f"  {line}" for line in lines]])


def _render_size_clause(report: ReportContext, size_summary: _SizeSummary, ratio: float | None) -> list[str]:
    header = [f"ffsplat report — profile {report.profile} v{report.profile_version}"]
    if size_summary.input_bytes is None or size_summary.output_bytes is None:
        return header
    header.append(f"{_format_bytes(size_summary.input_bytes)} → {_format_bytes(size_summary.output_bytes)}")
    if ratio is not None:
        header.append(f"({ratio:.2f}:1)")
    return header


def _render_paths(*, input_path: Path | None, output_path: Path | None) -> list[str]:
    lines: list[str] = []
    if output_path is not None:
        lines.append(f"Output: {output_path}")
    if input_path is not None:
        lines.append(f"Input:  {input_path}")
    return lines


def _render_top_ops(report: ReportContext, *, limit: int) -> list[str]:
    top_events = report.top_events(limit=limit)
    if not top_events:
        return []
    lines = ["Slowest ops:"]
    for event in top_events:
        lines.append(
            f"  #{event.index:02d} {event.op_type:<16} {event.elapsed_ms:7.2f} ms  params={event.params_summary}"
        )
    return lines


def _render_artifacts(report: ReportContext, total_bytes: int | None) -> list[str]:
    artifact_rows = list(_iter_artifact_rows(report, total_bytes))
    if artifact_rows:
        return ["Artifacts:", *[f"  {row}" for row in artifact_rows]]
    if total_bytes is not None:
        return [f"Total output size: {_format_bytes(total_bytes)} ({total_bytes} B)"]
    return []


def _render_metrics(report: ReportContext) -> list[str]:
    if not report.metric_summary:
        return []
    lines = ["Metrics:"]
    ordered_variants = list(report.metric_summary.items())
    baseline_variant, baseline_metrics = ordered_variants[0]
    baseline_line = _format_baseline_metrics(baseline_variant, baseline_metrics)
    if baseline_line:
        lines.append(baseline_line)
    for variant, metrics in ordered_variants[1:]:
        delta_lines = _format_variant_deltas(variant, baseline_variant, baseline_metrics, metrics)
        if delta_lines:
            lines.extend(delta_lines)
    if report.view_metrics_csv:
        lines.append(f"  CSV: {report.view_metrics_csv}")
    return lines


def _format_baseline_metrics(variant: str, metrics: dict[str, float]) -> str | None:
    order = get_ordered_metrics(metrics)
    entries: list[str] = []
    for key in order:
        label_with_arrow = format_metric_label(key, with_arrow=True)
        value = metrics.get(key)
        if value is None or math.isnan(value):
            continue
        entries.append(f"{label_with_arrow} {format_metric_value(key, value)}")
    if not entries:
        return None
    return f"  {variant} (baseline): {', '.join(entries)}"


def _format_variant_deltas(
    variant: str,
    baseline_name: str,
    baseline_metrics: dict[str, float],
    metrics: dict[str, float],
) -> list[str]:
    order = get_ordered_metrics(baseline_metrics, metrics)
    rows: list[str] = []
    for key in order:
        label_with_arrow = format_metric_label(key, with_arrow=True)
        base_val = baseline_metrics.get(key)
        current_val = metrics.get(key)
        if base_val is None or current_val is None or math.isnan(base_val) or math.isnan(current_val):
            rows.append(f"    {label_with_arrow}: n/a → n/a | Δ n/a")
            continue
        delta = current_val - base_val
        if math.isclose(delta, 0.0, abs_tol=5e-4):
            delta = 0.0
        base_text = format_metric_value(key, base_val)
        current_text = format_metric_value(key, current_val)
        magnitude = abs(delta)
        magnitude_formatted = format_metric_value(key, magnitude)
        if delta > 0:
            delta_text = f"+{magnitude_formatted}"
        elif delta < 0:
            delta_text = f"-{magnitude_formatted}"
        else:
            delta_text = magnitude_formatted
        rows.append(f"    {label_with_arrow}: {base_text} → {current_text} | Δ {delta_text}")
    base_size = baseline_metrics.get("size_bytes")
    current_size = metrics.get("size_bytes")
    if (
        base_size is not None
        and current_size is not None
        and current_size > 0
        and not math.isnan(base_size)
        and not math.isnan(current_size)
    ):
        ratio = base_size / current_size
        rows.append(f"    Size ratio ({baseline_name}/{variant}): {ratio:.2f}:1")
    if not rows:
        return []
    return [f"  {variant} vs {baseline_name}:", *rows]


def _render_warnings(report: ReportContext) -> list[str]:
    if not report.warnings:
        return ["Warnings: none"]
    return ["Warnings:", *[f"  - {warning}" for warning in report.warnings]]
