"""Compare one scene across multiple output configurations."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from jsonargparse import ArgumentParser

from ..cli.benchmark import (
    RUN_ID_TIMESTAMP_FORMAT,
    TABLE_METRICS,
    BaselineMetrics,
    _ProgressTable,
    build_failure_summary,
    create_run_directory,
    encode_and_evaluate,
    encode_and_evaluate_with_running_row,
    evaluate_baseline,
    format_failure_details,
    metric_values,
    plan_variant_dirs,
    redirect_process_output_to_file,
    sanitize_dir_name,
    scene_size_bytes,
    terminal_width,
)
from ..cli.benchmark import (
    VariantResult as FormatResult,
)
from ..cli.convert import (
    EvaluationPayload,
    _collect_attribute_stats_from_output,
    _ingest_container_if_needed,
    _load_input_gaussians,
    _maybe_run_dataset_evaluation,
    _validate_input,
)
from ..cli.format_discovery import discover_output_formats
from ..cli.metrics import format_metric_label, get_metric_spec
from ..cli.pretty import (
    FG_GRAY,
    color_enabled,
    format_float,
    format_ratio,
    format_seconds,
    format_size_mb,
    style,
)
from ..datasets.dataset import Dataset
from ..models.gaussians import Gaussians
from ..reports.evaluation import EvaluationRun, load_dataset
from ..reports.html import write_compare_summary_html, write_html_report
from ..reports.timings import build_timing_groups, build_timing_rows, write_compare_timing_csv
from ..utils.device import default_device
from ..utils.units import bytes_to_megabytes
from .input_format_infer import resolve_input_format

JSON_INDENT = 2
SURVEY_3DGSZIP_CSV_HEADERS = ["Submethod", "PSNR", "SSIM", "LPIPS", "Size [Bytes]", "#Gaussians"]


def _get_metric_label(metric: str) -> str:
    return format_metric_label(metric, with_arrow=True)


def _format_table_value(value: float | None, precision: int = 4) -> str:
    return format_float(value, precision=precision)


def _format_size(value: int | None) -> str:
    return format_size_mb(value)


def _format_ratio(baseline_bytes: int | None, target_bytes: int | None) -> str:
    return format_ratio(baseline_bytes, target_bytes)


def _build_failure_summary(results: list[FormatResult]) -> list[dict[str, str | None]]:
    return build_failure_summary(results)


def _create_run_directory(root: Path) -> tuple[Path, str, str]:
    return create_run_directory(root, no_run_dir=False)


def _evaluate_baseline(*, gaussians: Gaussians, dataset: Dataset, cfg: CompareConfig) -> EvaluationRun:
    return evaluate_baseline(gaussians=gaussians, dataset=dataset, cfg=cfg)


def _get_enabled_metrics(cfg: CompareConfig) -> list[str]:
    enabled: list[str] = []
    for metric in TABLE_METRICS:
        if metric == "lpips" and cfg.no_lpips:
            continue
        if metric == "dreamsim" and cfg.no_dreamsim:
            continue
        enabled.append(metric)
    return enabled


@dataclass
class CompareConfig:
    input: Path
    input_format: str
    output_root: Path
    output_formats: list[str]
    dataset_path: Path | None = None
    eval_data_factor: int = -1
    test_every: int = 8
    report_html: Path | None = None
    device: str = field(default_factory=default_device)
    reference_format: str | None = None
    no_run_dir: bool = False
    export_3dgszip_csv: Path | None = None
    submethod: str | None = None
    no_lpips: bool = False
    no_dreamsim: bool = False
    no_progress: bool = False
    quiet: bool = False
    keep_going: bool = False
    verbose: bool = False


@dataclass
class FormatEntry:
    format_name: str
    output_dir: Path


def _normalize_output_formats(values: Sequence[str] | None) -> list[str]:
    if not values:
        return []
    parsed: list[str] = []
    for entry in values:
        for item in entry.split(","):
            normalized = item.strip()
            if normalized:
                parsed.append(normalized)
    return parsed


def _plan_format_dirs(root: Path, formats: list[str]) -> list[FormatEntry]:
    planned = plan_variant_dirs(root, formats)
    return [FormatEntry(format_name=name, output_dir=path) for name, path in planned]


def _write_baseline_metadata(root: Path, baseline: BaselineMetrics) -> None:
    destination = root / "baseline_metrics.json"
    destination.write_text(
        json.dumps(
            {
                "size_bytes": baseline.size_bytes,
                "metrics": baseline.metrics,
                "errors": baseline.errors,
                "warnings": baseline.warnings,
            },
            indent=JSON_INDENT,
        ),
        encoding="utf-8",
    )


def _write_format_metadata(result: FormatResult) -> None:
    destination = result.output_dir / "compare_format.json"
    timing_groups = build_timing_groups(result.report_ctx, format_name=result.format_name) if result.report_ctx else []
    payload = {
        "format": result.format_name,
        "size_bytes": result.size_bytes,
        "metrics": result.metrics,
        "success": result.success,
        "conversion_seconds": result.conversion_seconds,
        "decode_seconds": result.decode_seconds,
        "eval_seconds": result.eval_seconds,
        "timing_groups": timing_groups,
        "warnings": result.warnings,
        "errors": result.errors,
        "per_config_report_relpath": str(result.report_relpath) if result.report_relpath else None,
    }
    destination.write_text(json.dumps(payload, indent=JSON_INDENT), encoding="utf-8")


def _print_failure_summary(failures: list[FormatResult], cfg: CompareConfig, *, out: Any = sys.stdout) -> None:
    if cfg.quiet or not failures:
        return
    print(file=out)
    print("Failure summary:", file=out)
    for result in failures:
        print(f"  - {result.format_name}: {format_failure_details(result)}", file=out)
        if result.report_relpath:
            print(f"      Report: {result.report_relpath}", file=out)


def _write_compare_csv(
    root: Path,
    cfg: CompareConfig,
    baseline: BaselineMetrics | None,
    results: list[FormatResult],
) -> None:
    destination = root / "compare_metrics.csv"
    headers = [
        "format",
        "size_bytes",
        "size_ratio_uncompressed",
        *TABLE_METRICS,
        *[f"delta_{metric}" for metric in TABLE_METRICS],
        "warnings",
        "errors",
        "output_dir",
        "per_config_report_relpath",
    ]
    baseline_size = baseline.size_bytes if baseline else None
    delta_reference: dict[str, float] | None = baseline.metrics if baseline else None
    if cfg.reference_format:
        match = next((result for result in results if result.format_name == cfg.reference_format), None)
        delta_reference = match.metrics if match else None
    rows: list[list[str]] = []
    if baseline:
        row = [
            "baseline",
            str(baseline.size_bytes or ""),
            format_ratio(baseline_size, baseline_size),
        ]
        metrics = baseline.metrics or {}
        for metric in TABLE_METRICS:
            row.append(format_float(metrics.get(metric)))
        for _ in TABLE_METRICS:
            row.append("n/a")
        row.extend([
            ";".join(baseline.warnings),
            ";".join(baseline.errors),
            str(root),
            "",
        ])
        rows.append(row)
    for result in results:
        row = [
            result.format_name,
            str(result.size_bytes or ""),
            format_ratio(baseline_size, result.size_bytes),
        ]
        is_reference = cfg.reference_format is not None and result.format_name == cfg.reference_format
        metric_entries = [
            (result.metrics.get(metric) if result.metrics else None, None, None)
            if is_reference
            else metric_values(result, delta_reference, metric)
            for metric in TABLE_METRICS
        ]
        for current, _, _ in metric_entries:
            row.append(format_float(current))
        for _, _, delta in metric_entries:
            row.append("-" if is_reference else format_float(delta))
        row.extend([
            ";".join(result.warnings),
            ";".join(result.errors),
            str(result.output_dir),
            result.report_relpath or "",
        ])
        rows.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_compare_json(
    root: Path, cfg: CompareConfig, baseline: BaselineMetrics | None, results: list[FormatResult]
) -> None:
    destination = root / "compare_metrics.json"
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "command_line": " ".join(map(str, sys.argv)),
        "dataset_path": str(cfg.dataset_path) if cfg.dataset_path else None,
        "reference_format": cfg.reference_format,
        "baseline": {
            "size_bytes": baseline.size_bytes if baseline else None,
            "metrics": baseline.metrics if baseline else None,
            "errors": baseline.errors if baseline else [],
            "warnings": baseline.warnings if baseline else [],
        },
        "rows": [
            {
                "format": result.format_name,
                "size_bytes": result.size_bytes,
                "metrics": result.metrics,
                "success": result.success,
                "warnings": result.warnings,
                "errors": result.errors,
                "output_dir": str(result.output_dir),
                "per_config_report_relpath": result.report_relpath,
                "timing_groups": build_timing_groups(result.report_ctx, format_name=result.format_name)
                if result.report_ctx
                else [],
                "timings": build_timing_rows(result.report_ctx, format_name=result.format_name)
                if result.report_ctx
                else [],
            }
            for result in results
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=JSON_INDENT), encoding="utf-8")


def _aggregate_results(
    root: Path,
    cfg: CompareConfig,
    baseline: BaselineMetrics | None,
    results: list[FormatResult],
) -> None:
    _write_compare_csv(root, cfg, baseline, results)
    _write_compare_json(root, cfg, baseline, results)
    write_compare_timing_csv(destination=root / "compare_timings.csv", results=results)


def _survey_value(value: object | None) -> str:
    if value is None:
        return ""
    return str(value)


def _write_3dgszip_survey_csv(
    destination: Path,
    *,
    submethod: str,
    baseline: BaselineMetrics,
    results: list[FormatResult],
    num_gaussians: int,
) -> None:
    if baseline.metrics is None:
        raise RuntimeError("Baseline metrics unavailable; cannot export 3DGS.zip survey CSV.")
    if any(not result.success for result in results):
        raise RuntimeError("One or more formats failed; cannot export 3DGS.zip survey CSV.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(SURVEY_3DGSZIP_CSV_HEADERS)

        baseline_metrics = baseline.metrics
        writer.writerow([
            f"{submethod}-uncompressed",
            _survey_value(baseline_metrics.get("psnr")),
            _survey_value(baseline_metrics.get("ssim")),
            _survey_value(baseline_metrics.get("lpips")),
            _survey_value(baseline.size_bytes),
            _survey_value(num_gaussians),
        ])

        for result in results:
            metrics = result.metrics or {}
            writer.writerow([
                f"{submethod}-{result.format_name}",
                _survey_value(metrics.get("psnr")),
                _survey_value(metrics.get("ssim")),
                _survey_value(metrics.get("lpips")),
                _survey_value(result.size_bytes),
                _survey_value(num_gaussians),
            ])


def _metric_values(
    result: FormatResult,
    reference_metrics: dict[str, float] | None,
    metric: str,
) -> tuple[float | None, float | None, float | None]:
    current = result.metrics.get(metric) if result.metrics else None
    reference_value = reference_metrics.get(metric) if reference_metrics else None
    delta = None
    if current is not None and reference_value is not None:
        delta = current - reference_value
    return current, reference_value, delta


def _describe_dataset_note(cfg: CompareConfig, baseline: BaselineMetrics | None) -> str:
    if cfg.dataset_path is None:
        return "Dataset evaluation skipped because --dataset-path was not provided."
    if baseline is None or not baseline.metrics:
        return "Dataset evaluation was requested but failed to produce metrics."
    return f"Metrics computed against {cfg.dataset_path}."


def _build_table_rows(
    cfg: CompareConfig,
    baseline: BaselineMetrics | None,
    results: list[FormatResult],
    metrics: Sequence[str],
) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    baseline_size = baseline.size_bytes if baseline else None
    delta_reference: dict[str, float] | None = baseline.metrics if baseline else None
    if cfg.reference_format:
        match = next((result for result in results if result.format_name == cfg.reference_format), None)
        delta_reference = match.metrics if match else None
    if baseline and baseline.metrics:
        baseline_eval_seconds = baseline.eval_seconds
        base_row: dict[str, str | None] = {
            "status": "BASE",
            "format_name": "baseline",
            "size_mb": _format_size(baseline.size_bytes),
            "ratio": _format_ratio(baseline_size, baseline_size),
            "status_class": "baseline-row",
            "report_link": None,
            "enc": "-",
            "dec": "-",
            "eval": format_seconds(baseline_eval_seconds),
            "enc_seconds": None,
            "dec_seconds": None,
            "eval_seconds": f"{baseline_eval_seconds:.6f}" if baseline_eval_seconds is not None else None,
        }
        for metric in metrics:
            value = _format_table_value(baseline.metrics.get(metric))
            base_row[metric] = value
            base_row[f"delta_{metric}"] = "-"
        rows.append(base_row)
    for result in results:
        is_reference = cfg.reference_format is not None and result.format_name == cfg.reference_format
        row: dict[str, str | None] = {
            "status": "REF" if is_reference else ("ok" if result.success else "failed"),
            "format_name": result.format_name,
            "size_mb": _format_size(result.size_bytes),
            "ratio": _format_ratio(baseline_size, result.size_bytes),
            "status_class": "reference-row" if is_reference else ("ok-row" if result.success else "failed-row"),
            "report_link": result.report_relpath,
            "enc": format_seconds(result.conversion_seconds),
            "dec": format_seconds(result.decode_seconds),
            "eval": format_seconds(result.eval_seconds),
            "enc_seconds": f"{result.conversion_seconds:.6f}" if result.conversion_seconds is not None else None,
            "dec_seconds": f"{result.decode_seconds:.6f}" if result.decode_seconds is not None else None,
            "eval_seconds": f"{result.eval_seconds:.6f}" if result.eval_seconds is not None else None,
        }
        for metric in metrics:
            if is_reference:
                current = result.metrics.get(metric) if result.metrics else None
                delta = None
            else:
                current, _, delta = _metric_values(result, delta_reference, metric)
            row[metric] = _format_table_value(current)
            row[f"delta_{metric}"] = "-" if is_reference else _format_table_value(delta)
        rows.append(row)
    return rows


def _build_chart_groups(
    results: list[FormatResult],
    include_metrics: bool,
    metrics: Sequence[str],
    baseline: BaselineMetrics | None,
) -> list[dict[str, Any]]:
    if not include_metrics:
        return []
    palette = ["#5fd1ff", "#ff9ad4", "#8cf29c", "#ffcc66"]
    baseline_metrics = baseline.metrics if baseline and baseline.metrics else None
    groups: list[dict[str, Any]] = []
    for idx, metric in enumerate(metrics):
        points: list[tuple[float, float, str]] = []
        for result in results:
            size = result.size_bytes
            if size is None or result.metrics is None:
                continue
            current = result.metrics.get(metric)
            if current is None:
                continue
            points.append((bytes_to_megabytes(size), current, result.format_name))
        if not points:
            continue
        points.sort(key=lambda entry: entry[0])
        color = palette[idx % len(palette)]
        metric_label = _get_metric_label(metric)
        # Reverse axis for lower-is-better metrics
        spec = get_metric_spec(metric)
        reverse_axis = not spec.higher_is_better
        min_x = min(entry[0] for entry in points)
        max_x = max(entry[0] for entry in points)
        data_traces: list[dict[str, Any]] = [
            {
                "x": [entry[0] for entry in points],
                "y": [entry[1] for entry in points],
                "mode": "lines+markers",
                "text": [entry[2] for entry in points],
                "hovertemplate": "%{text}<br>%{x:.3f} MB → %{y:.4f}<extra></extra>",
                "marker": {"color": color, "size": 10},
                "line": {"shape": "spline", "smoothing": 0.4, "color": color},
                "name": "Configuration",
                "showlegend": False,
            }
        ]
        baseline_value = baseline_metrics.get(metric) if baseline_metrics else None
        if baseline_value is not None:
            data_traces.append({
                "x": [min_x, max_x],
                "y": [baseline_value, baseline_value],
                "mode": "lines",
                "name": "Baseline",
                "line": {"color": "#f0f3ff", "dash": "dash", "width": 1.5},
                "hovertemplate": f"Baseline\\n{metric_label} = {baseline_value:.4f}<extra></extra>",
                "showlegend": False,
            })
        figure = {
            "data": data_traces,
            "layout": {
                "plot_bgcolor": "rgba(15,17,23,0.9)",
                "paper_bgcolor": "rgba(15,17,23,0)",
                "hovermode": "x unified",
                "hoverlabel": {"bgcolor": "rgba(15,17,23,0.85)", "font": {"color": "#f0f3ff"}},
                "margin": {"t": 10, "b": 50, "l": 60, "r": 20},
                "xaxis": {
                    "title": "Size (MB)",
                    "gridcolor": "rgba(255,255,255,0.05)",
                    "tickcolor": "#5fd1ff",
                    "zerolinecolor": "rgba(255,255,255,0.08)",
                },
                "yaxis": {
                    "title": metric_label,
                    "gridcolor": "rgba(255,255,255,0.05)",
                    "tickcolor": "#5fd1ff",
                    "zerolinecolor": "rgba(255,255,255,0.08)",
                    "autorange": "reversed" if reverse_axis else True,
                },
                "font": {"color": "#f0f3ff"},
            },
        }
        config = {
            "responsive": True,
            "displaylogo": False,
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["toImage"],
            "scrollZoom": True,
        }
        groups.append({
            "div_id": f"compare-chart-{metric}-{uuid4().hex[:6]}",
            "metric_label": metric_label,
            "figure": figure,
            "config": config,
        })
    return groups


def _build_timing_summary_context(results: list[FormatResult]) -> tuple[list[str], list[dict[str, Any]]]:
    formats = [result.format_name for result in results]
    by_format: dict[str, dict[str, float]] = {}
    label_max: dict[str, float] = {}
    for result in results:
        report = result.report_ctx
        if report is None:
            continue
        groups = build_timing_groups(report, format_name=result.format_name)
        label_values: dict[str, float] = {}
        for group in groups:
            label = str(group["timing_label"])
            elapsed_ms = float(group["elapsed_ms"])
            label_values[label] = elapsed_ms
            label_max[label] = max(label_max.get(label, 0.0), elapsed_ms)
        by_format[result.format_name] = label_values

    rows: list[dict[str, Any]] = []
    for label in sorted(label_max, key=lambda item: label_max[item], reverse=True):
        cells: list[dict[str, Any]] = []
        total_ms = 0.0
        for format_name in formats:
            elapsed_ms = by_format.get(format_name, {}).get(label)
            if elapsed_ms is None:
                cells.append({"display": "-", "value": None})
                continue
            total_ms += elapsed_ms
            cells.append({"display": format_seconds(elapsed_ms / 1000.0), "value": f"{elapsed_ms:.6f}"})
        rows.append({
            "timing_label": label,
            "total_display": format_seconds(total_ms / 1000.0),
            "total_value": f"{total_ms:.6f}",
            "cells": cells,
        })
    return formats, rows


def _build_summary_context(
    cfg: CompareConfig,
    baseline: BaselineMetrics | None,
    results: list[FormatResult],
    run_name: str,
    metrics: Sequence[str],
) -> dict[str, Any]:
    include_metrics = cfg.dataset_path is not None and baseline is not None and bool(baseline.metrics)
    chart_groups = _build_chart_groups(results, include_metrics, metrics, baseline)
    failure_summary = _build_failure_summary(results)
    metric_columns = [{"name": metric, "label": _get_metric_label(metric)} for metric in metrics]
    timing_formats, timing_rows = _build_timing_summary_context(results)
    return {
        "run_name": run_name,
        "description": f"Comparison generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "input_path": str(cfg.input),
        "formats": ", ".join(cfg.output_formats),
        "dataset_path": str(cfg.dataset_path) if cfg.dataset_path else None,
        "table_rows": _build_table_rows(cfg, baseline, results, metrics),
        "chart_groups": chart_groups,
        "chart_groups_json": json.dumps(chart_groups),
        "dataset_note": _describe_dataset_note(cfg, baseline),
        "metric_columns": metric_columns,
        "failure_summary": failure_summary,
        "timing_formats": timing_formats,
        "timing_rows": timing_rows,
    }


def run_compare(cfg: CompareConfig) -> None:
    _validate_input(cfg.input)
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    if cfg.no_run_dir:
        run_dir = cfg.output_root
        run_timestamp = datetime.now().strftime(RUN_ID_TIMESTAMP_FORMAT)
        run_shortid = uuid4().hex[:6]
    else:
        run_dir, run_timestamp, run_shortid = _create_run_directory(cfg.output_root)
    run_name = run_dir.name
    console_out = sys.stdout
    redirect_cm = None
    if not cfg.quiet and sys.stdout.isatty():
        redirect_cm = redirect_process_output_to_file(destination=run_dir / "console_output.log")
        console_out, _ = redirect_cm.__enter__()
    use_color = color_enabled(console_out) and not cfg.quiet
    if not cfg.quiet:
        print(f"Run directory: {run_dir}", file=console_out)
    entries = _plan_format_dirs(run_dir, cfg.output_formats)
    if cfg.reference_format:
        reference_entries = [entry for entry in entries if entry.format_name == cfg.reference_format]
        other_entries = [entry for entry in entries if entry.format_name != cfg.reference_format]
        entries = [*reference_entries, *other_entries]
    baseline: BaselineMetrics | None = None
    report_root: Path | None = None
    per_config_html_root: Path | None = None
    if cfg.report_html:
        report_suffix = f"compare_{run_timestamp}_{run_shortid}"
        report_root = cfg.report_html / report_suffix
        per_config_html_root = report_root / "formats"
        per_config_html_root.mkdir(parents=True, exist_ok=True)
    dataset: Dataset | None = None
    input_container = _ingest_container_if_needed(cfg.input, cfg.input_format)
    gaussians = _load_input_gaussians(
        input_path=cfg.input,
        input_format=cfg.input_format,
        device=cfg.device,
        verbose=cfg.verbose,
        container=input_container,
    )
    num_gaussians = gaussians.num_gaussians if gaussians is not None else 0
    input_size_bytes = scene_size_bytes(cfg.input, input_container)
    if not cfg.quiet and gaussians is not None:
        loaded_note = (
            f"Loaded input: {cfg.input}  ({format_size_mb(input_size_bytes)} MB, {gaussians.num_gaussians} GS)"
        )
        print(style(loaded_note, fg=FG_GRAY, dim=True, enabled=use_color), file=console_out)
    enabled_metrics = _get_enabled_metrics(cfg)
    baseline_run: EvaluationRun | None = None
    if cfg.dataset_path is not None:
        dataset = load_dataset(
            cfg.dataset_path,
            quiet=cfg.quiet,
            factor=cfg.eval_data_factor,
            test_every=cfg.test_every,
            disable_progress=cfg.no_progress,
        )
        baseline = BaselineMetrics(size_bytes=input_size_bytes)
        if not cfg.quiet:
            print(style("Evaluating baseline...", fg=FG_GRAY, dim=True, enabled=use_color), file=console_out)
        baseline_started = time.perf_counter()
        baseline_run = _evaluate_baseline(gaussians=gaussians, dataset=dataset, cfg=cfg)
        baseline.eval_seconds = time.perf_counter() - baseline_started
        baseline.metrics = dict(baseline_run.mean_metrics)
        _write_baseline_metadata(run_dir, baseline)
    if baseline is None:
        baseline = BaselineMetrics(size_bytes=input_size_bytes)
    delta_reference: dict[str, float] | None = baseline.metrics if cfg.reference_format is None else None
    results: list[FormatResult] = []
    progress: _ProgressTable | None = None
    table_width: int | None = None
    if not cfg.quiet:
        progress = _ProgressTable(
            formats=[entry.format_name for entry in entries],
            metrics=enabled_metrics,
            total=len(entries),
            color=use_color,
        )
        table_width = terminal_width(console_out)
        progress.print_header(out=console_out, width=table_width)
        print(
            progress.format_baseline_row(
                baseline=baseline,
                enabled_metrics=enabled_metrics,
                terminal_width=table_width,
            ),
            file=console_out,
        )

    for entry in entries:
        if gaussians is None:
            raise RuntimeError("Input Gaussians were not loaded")
        idx = len(results) + 1
        index = f"{idx}/{len(entries)}"
        result: FormatResult
        if progress is None or not console_out.isatty():
            result = encode_and_evaluate(
                cfg=cfg,
                gaussians=gaussians,
                dataset=dataset,
                label=entry.format_name,
                output_dir=entry.output_dir,
                encoding=entry.format_name,
            )
            if progress is not None:
                if cfg.reference_format is not None and entry.format_name == cfg.reference_format:
                    print(
                        progress.format_reference_row(
                            index=index,
                            result=result,
                            baseline=baseline,
                            enabled_metrics=enabled_metrics,
                            terminal_width=table_width,
                        ),
                        file=console_out,
                    )
                else:
                    print(
                        progress.format_result_row(
                            index=index,
                            result=result,
                            baseline=baseline,
                            delta_reference=delta_reference,
                            enabled_metrics=enabled_metrics,
                            terminal_width=table_width,
                        ),
                        file=console_out,
                    )
        else:
            try:
                result = encode_and_evaluate_with_running_row(
                    progress=progress,
                    index=index,
                    out=console_out,
                    table_width=table_width,
                    cfg=cfg,
                    gaussians=gaussians,
                    dataset=dataset,
                    label=entry.format_name,
                    output_dir=entry.output_dir,
                    encoding=entry.format_name,
                )
            except BaseException:
                # Restore the terminal so the traceback is shown there and not only in console_output.log.
                if redirect_cm is not None:
                    redirect_cm.__exit__(None, None, None)
                raise
            if cfg.reference_format is not None and entry.format_name == cfg.reference_format:
                print(
                    progress.format_reference_row(
                        index=index,
                        result=result,
                        baseline=baseline,
                        enabled_metrics=enabled_metrics,
                        terminal_width=table_width,
                    ),
                    file=console_out,
                )
            else:
                print(
                    progress.format_result_row(
                        index=index,
                        result=result,
                        baseline=baseline,
                        delta_reference=delta_reference,
                        enabled_metrics=enabled_metrics,
                        terminal_width=table_width,
                    ),
                    file=console_out,
                )

        results.append(result)

        if cfg.reference_format is not None and entry.format_name == cfg.reference_format:
            delta_reference = result.metrics

        if (
            report_root
            and per_config_html_root
            and baseline_run is not None
            and result.report_ctx is not None
            and result.eval_run is not None
        ):
            # Build a convert-style 'stats' report per format using precomputed runs
            per_fmt_name = sanitize_dir_name(result.format_name)
            per_fmt_dir = per_config_html_root / per_fmt_name
            per_fmt_dir.mkdir(parents=True, exist_ok=True)
            # Keep per-config assets inside the report directory so the output container stays clean
            assets_root = per_fmt_dir / "report_assets"
            payload = EvaluationPayload(runs=[baseline_run, result.eval_run], assets_root=assets_root)
            # Populate ReportContext (stats-level) without re-evaluating
            _maybe_run_dataset_evaluation(
                cfg=type(
                    "C",
                    (),
                    {
                        "dataset_path": cfg.dataset_path,
                        "report_assets_dir": assets_root,
                        "input": cfg.input,
                        "output": result.output_dir,
                        "device": cfg.device,
                        "verbose": cfg.verbose,
                        "no_lpips": cfg.no_lpips,
                        "no_dreamsim": cfg.no_dreamsim,
                        "quiet": True,
                    },
                )(),
                gaussians=gaussians,
                report=result.report_ctx,
                input_container=input_container,
                output_container=result.output_container,
                precomputed=payload,
            )
            # Optional attribute stats (cheap) to enrich stats report
            with suppress(Exception):
                _collect_attribute_stats_from_output(
                    report=result.report_ctx,
                    baseline_gaussians=gaussians,
                    output_path=result.output_dir,
                    device=cfg.device,
                    verbose=cfg.verbose,
                    output_container=result.output_container,
                )
            html_path = write_html_report(
                report=result.report_ctx,
                destination=per_fmt_dir,
                input_path=cfg.input,
                output_path=result.output_dir,
                description=result.format_name,
                container=result.output_container,
            )
            if html_path is not None:
                result.report_path = html_path
                result.report_relpath = os.path.relpath(html_path, start=report_root)
        _write_format_metadata(result)
        result.output_container = None
    _aggregate_results(run_dir, cfg, baseline, results)
    failures = [result for result in results if not result.success]
    if cfg.export_3dgszip_csv is not None:
        if cfg.submethod is None:
            raise RuntimeError("Missing --submethod for 3DGS.zip survey CSV export.")
        _write_3dgszip_survey_csv(
            cfg.export_3dgszip_csv,
            submethod=cfg.submethod,
            baseline=baseline,
            results=results,
            num_gaussians=num_gaussians,
        )
    _print_failure_summary(failures, cfg, out=console_out)
    if report_root:
        summary_context = _build_summary_context(cfg, baseline, results, run_name, enabled_metrics)
        summary_path = write_compare_summary_html(context=summary_context, destination=report_root)
        print(f"Merged comparison report: {summary_path}", file=console_out)
    if redirect_cm is not None:
        redirect_cm.__exit__(None, None, None)
    if failures and not cfg.keep_going:
        sys.exit(1)


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Compare a single scene across multiple output configurations",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input scene file or directory")
    parser.add_argument("--input-format", type=str, default=None, help="Input scene format")
    parser.add_argument("--output", type=Path, required=True, help="Root directory for comparison outputs")
    parser.add_argument(
        "--no-run-dir",
        action="store_true",
        help="Write outputs directly under --output (skip creating a timestamped run_*/ directory).",
    )
    formats_group = parser.add_mutually_exclusive_group(required=True)
    formats_group.add_argument(
        "--output-format",
        action="append",
        help="Desired output formats (repeatable, comma-separated values allowed)",
    )
    formats_group.add_argument(
        "--all-output-formats",
        action="store_true",
        help="Run every bundled format config in src/ffsplat/conf/format/*.yaml",
    )
    parser.add_argument(
        "--reference",
        type=str,
        help="Compute Δ-metrics relative to this output format (must be one of the output formats).",
    )
    parser.add_argument(
        "--dataset-path", type=Path, required=True, help="Dataset directory used for evaluation metrics"
    )
    parser.add_argument(
        "--eval-data-factor",
        type=int,
        default=-1,
        help=(
            "COLMAP downsample factor. -1 enables auto-resize to max side=1600px; "
            "values >1 use images_<factor> (created from images/ if missing)."
        ),
    )
    parser.add_argument(
        "--test-every",
        type=int,
        default=8,
        help=(
            "Every N images there is a test image, as in compact/finetune (default: 8). "
            "COLMAP only: Blender datasets have their own test split."
        ),
    )
    parser.add_argument("--report-html", type=Path, help="Directory for HTML report outputs")
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS metric during evaluation")
    parser.add_argument("--no-dreamsim", action="store_true", help="Skip DreamSim metric during evaluation")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars during dataset loading")
    parser.add_argument("--quiet", action="store_true", help="Suppress the CLI table output")
    parser.add_argument("--keep-going", action="store_true", help="Continue despite format failures")
    parser.add_argument(
        "--export-3dgszip-csv",
        type=Path,
        help=(
            "Export results to a CSV matching the 3DGS.zip compression survey format "
            "(Submethod, PSNR, SSIM, LPIPS, Size [Bytes], #Gaussians). Fails if the file already exists."
        ),
    )
    parser.add_argument(
        "--submethod",
        type=str,
        help="Submethod label used for --export-3dgszip-csv rows (suffixes are appended automatically).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="Device for encoding and evaluation (default: cuda if torch finds a GPU, else cpu); rendering for --dataset-path needs cuda",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main() -> None:
    parser = _build_parser()
    cfg = parser.parse_args()
    input_format = resolve_input_format(
        input_path=cfg.input,
        input_format=cfg.input_format,
        verbose=cfg.verbose,
        quiet=cfg.quiet,
    )
    if input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")
    if cfg.all_output_formats:
        output_formats = discover_output_formats()
    else:
        output_formats = _normalize_output_formats(cfg.output_format)
    if not output_formats:
        parser.error("No output formats were discovered")
    reference_format = cfg.reference
    if reference_format and reference_format not in output_formats:
        parser.error("--reference must be one of the requested output formats")
    if reference_format:
        output_formats = [reference_format, *[fmt for fmt in output_formats if fmt != reference_format]]
    if cfg.export_3dgszip_csv is not None and not cfg.submethod:
        parser.error("--submethod is required when --export-3dgszip-csv is set")
    config = CompareConfig(
        input=cfg.input,
        input_format=input_format,
        output_root=cfg.output,
        output_formats=output_formats,
        reference_format=reference_format,
        no_run_dir=cfg.no_run_dir,
        export_3dgszip_csv=cfg.export_3dgszip_csv,
        submethod=cfg.submethod,
        dataset_path=cfg.dataset_path,
        eval_data_factor=cfg.eval_data_factor,
        test_every=cfg.test_every,
        report_html=cfg.report_html,
        no_lpips=cfg.no_lpips,
        no_dreamsim=cfg.no_dreamsim,
        no_progress=cfg.no_progress,
        quiet=cfg.quiet,
        keep_going=cfg.keep_going,
        device=cfg.device,
        verbose=cfg.verbose,
    )
    run_compare(config)
