"""Shared benchmarking utilities for compare-style CLIs (compare, sweep)."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, TextIO
from uuid import uuid4

from ..cli.convert import _compute_size_bytes, _resolve_output_gaussians
from ..cli.metrics import format_metric_label, get_metric_spec, is_improvement, is_regression
from ..cli.pretty import (
    FG_CYAN,
    FG_GRAY,
    FG_GREEN,
    FG_RED,
    FG_YELLOW,
    format_float,
    format_ratio,
    format_seconds,
    format_size_mb,
    style,
)
from ..coding.scene_encoder import EncodingParams, encode_gaussians_to_path
from ..containers import SOG_XT_FORMAT
from ..datasets.dataset import Dataset
from ..models.gaussians import Gaussians
from ..reports.context import ReportContext
from ..reports.evaluation import EvaluationConfig, EvaluationRun, evaluate_gaussians
from ..storage import SceneContainer, ingest_container
from ..utils.units import bytes_to_megabytes

JSON_INDENT = 2
RUN_ID_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"
TABLE_METRICS = ("psnr", "ssim", "lpips", "dreamsim")

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


class EvalSettings(Protocol):
    device: str
    no_lpips: bool
    no_dreamsim: bool
    quiet: bool
    verbose: bool


@dataclass
class BaselineMetrics:
    size_bytes: int | None
    metrics: dict[str, float] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    eval_seconds: float | None = None


@dataclass
class VariantResult:
    format_name: str
    output_dir: Path
    size_bytes: int | None
    metrics: dict[str, float] | None
    success: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    report_path: Path | None = None
    report_relpath: str | None = None
    conversion_seconds: float | None = None
    decode_seconds: float | None = None
    eval_seconds: float | None = None
    eval_run: EvaluationRun | None = None
    report_ctx: ReportContext | None = None
    output_container: SceneContainer | None = None


@contextmanager
def redirect_process_output_to_file(*, destination: Path) -> Any:
    """Redirect process stdout+stderr to *destination*, while returning a stream for terminal output.

    Intended for interactive table UIs: keep the table readable by capturing all third-party logs
    (Python, C++ warnings, subprocess output) into a log file, while writing the table directly
    to the original terminal stdout fd.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    log = destination.open("w", encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()

    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    terminal_out = os.fdopen(stdout_fd, "w", encoding=getattr(sys.stdout, "encoding", "utf-8"), buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    try:
        yield terminal_out, log
    finally:
        with suppress(OSError, ValueError):
            terminal_out.flush()
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stderr_fd)
        terminal_out.close()
        log.close()


def terminal_width(out: TextIO) -> int | None:
    if not getattr(out, "isatty", lambda: False)():
        return None
    with suppress(OSError, ValueError):
        return os.get_terminal_size(out.fileno()).columns
    with suppress(OSError, ValueError):
        return os.get_terminal_size().columns
    return None


def _strip_ansi(value: str) -> str:
    return _ANSI_RE.sub("", value)


def _visible_len(value: str) -> int:
    return len(_strip_ansi(value))


def clear_and_overwrite_line(*, out: TextIO, line: str) -> None:
    width = terminal_width(out)
    if width is not None and _visible_len(line) > width:
        clean = _strip_ansi(line)
        line = clean if len(clean) <= width else f"{clean[: max(0, width - 3)]}..."
    out.write("\r\x1b[2K")
    out.write(line)
    out.flush()


def evaluate_baseline(*, gaussians: Gaussians, dataset: Dataset, cfg: EvalSettings) -> EvaluationRun:
    eval_config = EvaluationConfig(
        device=cfg.device,
        compute_lpips=not cfg.no_lpips,
        compute_dreamsim=not cfg.no_dreamsim,
        save_images=False,
        image_dir=None,
        image_name_prefix="uncompressed_",
        image_layout="render",
        quiet=cfg.quiet,
    )
    return evaluate_gaussians(gaussians=gaussians, dataset=dataset, config=eval_config)


def evaluate_compressed_run(
    *,
    result_dir: Path,
    dataset: Dataset,
    cfg: EvalSettings,
    container: SceneContainer,
    progress: dict[str, object] | None = None,
) -> tuple[EvaluationRun | None, list[str], float | None, float | None]:
    if progress is not None:
        progress["phase"] = "decode"
    decode_started = time.perf_counter()
    gaussians, decode_error = _resolve_output_gaussians(
        output_path=result_dir,
        verbose=cfg.verbose,
        device=cfg.device,
        output_container=container,
    )
    decode_seconds = time.perf_counter() - decode_started
    if progress is not None:
        progress["decode_seconds"] = decode_seconds
    if decode_error or gaussians is None:
        error_msg = decode_error or "Unable to decode output for evaluation"
        return None, [error_msg], decode_seconds, None

    eval_config = EvaluationConfig(
        device=cfg.device,
        compute_lpips=not cfg.no_lpips,
        compute_dreamsim=not cfg.no_dreamsim,
        save_images=False,
        image_dir=None,
        image_name_prefix="compressed_",
        image_layout="render",
        quiet=cfg.quiet,
    )
    if progress is not None:
        progress["phase"] = "eval"
    eval_started = time.perf_counter()
    run = evaluate_gaussians(gaussians=gaussians, dataset=dataset, config=eval_config)
    eval_seconds = time.perf_counter() - eval_started
    if progress is not None:
        progress["eval_seconds"] = eval_seconds
        progress["phase"] = "done"
    return run, [], decode_seconds, eval_seconds


def scene_size_bytes(input_path: Path, container: SceneContainer | None) -> int | None:
    return container.total_size_bytes() if container is not None else _compute_size_bytes(input_path)


def encode_and_evaluate(
    *,
    cfg: EvalSettings,
    gaussians: Gaussians,
    dataset: Dataset | None,
    label: str,
    output_dir: Path,
    encoding: str | EncodingParams,
    progress: dict[str, object] | None = None,
) -> VariantResult:
    """Encode *gaussians* into *output_dir*, ingest the container and evaluate it on *dataset* if given.

    *encoding* is a format name (compare) or the encoding parameters of one sweep variant.
    An encoder failure becomes a failed result so the remaining variants still run.
    """
    if isinstance(encoding, str):
        output_format, encoding_params, profile = encoding, None, encoding
    else:
        output_format, encoding_params, profile = None, encoding, encoding.profile
    destination = container_path(output_dir, profile)
    output_dir.mkdir(parents=True)
    try:
        if progress is not None:
            progress["phase"] = "conv"
        conversion_started = time.perf_counter()
        report = encode_gaussians_to_path(
            gaussians=gaussians,
            destination=destination,
            encoding_params=encoding_params,
            output_format=output_format,
            verbose=False,
            report="stats" if dataset is not None else "off",
            config_name=label,
        )
        conversion_seconds = time.perf_counter() - conversion_started
        if progress is not None:
            progress["conversion_seconds"] = conversion_seconds
    except Exception as exc:  # pragma: no cover - we want to continue
        return VariantResult(
            format_name=label,
            output_dir=output_dir,
            size_bytes=None,
            metrics=None,
            success=False,
            errors=[str(exc)],
        )
    container = ingest_container(destination)
    run: EvaluationRun | None = None
    errors: list[str] = []
    decode_seconds: float | None = None
    eval_seconds: float | None = None
    if dataset is not None:
        run, errors, decode_seconds, eval_seconds = evaluate_compressed_run(
            result_dir=output_dir,
            dataset=dataset,
            cfg=cfg,
            container=container,
            progress=progress,
        )
    return VariantResult(
        format_name=label,
        output_dir=output_dir,
        size_bytes=container.total_size_bytes(),
        metrics=dict(run.mean_metrics) if run is not None else None,
        success=not errors,
        conversion_seconds=conversion_seconds,
        decode_seconds=decode_seconds,
        eval_seconds=eval_seconds,
        errors=errors,
        eval_run=run,
        report_ctx=report,
        output_container=container,
    )


def sanitize_dir_name(value: str) -> str:
    trimmed = value.strip().replace("/", "_").replace(" ", "_")
    if not trimmed:
        trimmed = "config"
    sanitized = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in trimmed)
    return sanitized or "config"


def plan_variant_dirs(root: Path, names: list[str]) -> list[tuple[str, Path]]:
    seen: dict[str, int] = {}
    planned: list[tuple[str, Path]] = []
    for name in names:
        base = sanitize_dir_name(name)
        idx = seen.get(base, 0)
        dirname = base if idx == 0 else f"{base}-{idx}"
        seen[base] = idx + 1
        planned.append((name, root / dirname))
    return planned


def container_path(output_dir: Path, profile: str) -> Path:
    """Where a variant's container goes: SOG-XT is one archive file, so it goes inside the variant's directory."""
    return output_dir / "scene.sog-xt" if profile == SOG_XT_FORMAT else output_dir


def create_run_directory(root: Path, *, no_run_dir: bool) -> tuple[Path, str, str]:
    if no_run_dir:
        run_dir = root
        run_timestamp = datetime.now().strftime(RUN_ID_TIMESTAMP_FORMAT)
        run_shortid = uuid4().hex[:6]
        return run_dir, run_timestamp, run_shortid
    timestamp = datetime.now().strftime(RUN_ID_TIMESTAMP_FORMAT)
    short_id = uuid4().hex[:6]
    run_name = f"run_{timestamp}_{short_id}"
    run_dir = root / run_name
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir, timestamp, short_id


def format_metric_label_with_arrow(metric: str) -> str:
    return format_metric_label(metric, with_arrow=True)


def _format_table_value(value: float | None, precision: int = 4) -> str:
    return format_float(value, precision=precision)


def _format_size(value: int | None) -> str:
    return format_size_mb(value)


def _format_ratio(baseline_bytes: int | None, target_bytes: int | None) -> str:
    return format_ratio(baseline_bytes, target_bytes)


def metric_values(
    result: VariantResult,
    reference_metrics: dict[str, float] | None,
    metric: str,
) -> tuple[float | None, float | None, float | None]:
    current = result.metrics.get(metric) if result.metrics else None
    reference_value = reference_metrics.get(metric) if reference_metrics else None
    delta = None
    if current is not None and reference_value is not None:
        delta = current - reference_value
    return current, reference_value, delta


def describe_dataset_note(*, dataset_path: Path | None, baseline: BaselineMetrics | None) -> str:
    if dataset_path is None:
        return "Dataset evaluation skipped because --dataset-path was not provided."
    if baseline is None or not baseline.metrics:
        return "Dataset evaluation was requested but failed to produce metrics."
    return f"Metrics computed against {dataset_path}."


def format_failure_details(result: VariantResult) -> str:
    parts: list[str] = []
    if result.errors:
        parts.append("Errors: " + "; ".join(result.errors))
    if result.warnings:
        parts.append("Warnings: " + "; ".join(result.warnings))
    if not parts:
        return "No diagnostic messages were captured."
    return " | ".join(parts)


def build_failure_summary(results: list[VariantResult]) -> list[dict[str, str | None]]:
    summaries: list[dict[str, str | None]] = []
    for result in results:
        if result.success:
            continue
        summaries.append({
            "format_name": result.format_name,
            "details": format_failure_details(result),
            "report_link": result.report_relpath,
        })
    return summaries


def build_table_rows(
    *,
    baseline: BaselineMetrics,
    results: list[VariantResult],
    metrics: list[str],
    reference_format: str | None = None,
) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    baseline_size = baseline.size_bytes
    delta_reference: dict[str, float] | None = baseline.metrics
    if reference_format:
        match = next((result for result in results if result.format_name == reference_format), None)
        delta_reference = match.metrics if match else None

    if baseline.metrics:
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
        is_reference = reference_format is not None and result.format_name == reference_format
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
                current, _, delta = metric_values(result, delta_reference, metric)
            row[metric] = _format_table_value(current)
            row[f"delta_{metric}"] = "-" if is_reference else _format_table_value(delta)
        rows.append(row)

    return rows


def build_chart_groups(
    *,
    results: list[VariantResult],
    metrics: list[str],
    baseline: BaselineMetrics,
) -> list[dict[str, Any]]:
    if not baseline.metrics:
        return []
    palette = ["#5fd1ff", "#ff9ad4", "#8cf29c", "#ffcc66"]
    baseline_metrics = baseline.metrics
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
        metric_label = format_metric_label_with_arrow(metric)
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
        baseline_value = baseline_metrics.get(metric)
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


def build_summary_context(
    *,
    run_name: str,
    description: str,
    input_path: Path,
    formats_description: str,
    dataset_path: Path | None,
    baseline: BaselineMetrics,
    results: list[VariantResult],
    enabled_metrics: list[str],
    reference_format: str | None = None,
) -> dict[str, Any]:
    chart_groups = build_chart_groups(results=results, metrics=enabled_metrics, baseline=baseline)
    failure_summary = build_failure_summary(results)
    metric_columns = [{"name": metric, "label": format_metric_label_with_arrow(metric)} for metric in enabled_metrics]
    return {
        "run_name": run_name,
        "description": description,
        "input_path": str(input_path),
        "formats": formats_description,
        "dataset_path": str(dataset_path) if dataset_path else None,
        "table_rows": build_table_rows(
            baseline=baseline,
            results=results,
            metrics=enabled_metrics,
            reference_format=reference_format,
        ),
        "chart_groups": chart_groups,
        "chart_groups_json": json.dumps(chart_groups),
        "dataset_note": describe_dataset_note(dataset_path=dataset_path, baseline=baseline),
        "metric_columns": metric_columns,
        "failure_summary": failure_summary,
    }


@dataclass(frozen=True)
class _ColumnSpec:
    header: str
    width: int
    align: str  # "left" | "right"


class _ProgressTable:
    def __init__(self, *, formats: list[str], metrics: list[str], total: int, color: bool) -> None:
        self.metrics = list(metrics)
        self.total = total
        self.color = color
        self._last_terminal_width: int | None = None
        max_format = max([len("baseline"), *(len(name) for name in formats)], default=len("baseline"))
        max_index = max(len("BASE"), len(f"{total}/{total}"))

        specs: list[_ColumnSpec] = [
            _ColumnSpec(header="No.", width=max(len("No."), max_index), align="right"),
            _ColumnSpec(
                header="Status",
                width=max(len("Status"), len("✗ failed"), len("| conv"), len("| dec"), len("| eval"), len("★ ref")),
                align="left",
            ),
            _ColumnSpec(header="Format", width=max(len("Format"), max_format), align="left"),
            _ColumnSpec(header="Size (MB)", width=max(len("Size (MB)"), len("99999.999"), len("n/a")), align="right"),
            _ColumnSpec(header="Ratio", width=max(len("Ratio"), len("9999.99:1"), len("n/a")), align="right"),
        ]
        for metric in self.metrics:
            metric_label = format_metric_label_with_arrow(metric)
            specs.append(
                _ColumnSpec(
                    header=metric_label, width=max(len(metric_label), len("-999.9999"), len("n/a")), align="right"
                )
            )
            specs.append(
                _ColumnSpec(
                    header=f"Δ{metric.upper()}",
                    width=max(len(f"Δ{metric.upper()}"), len("-999.9999"), len("n/a")),
                    align="right",
                )
            )
        specs.extend([
            _ColumnSpec(header="Enc", width=max(len("Enc"), len("99999.999s"), len("n/a")), align="right"),
            _ColumnSpec(header="Dec", width=max(len("Dec"), len("99999.999s"), len("n/a")), align="right"),
            _ColumnSpec(header="Eval", width=max(len("Eval"), len("99999.999s"), len("n/a")), align="right"),
        ])
        self.specs = specs

    def sync_terminal_width(self, *, out: TextIO) -> tuple[int | None, bool]:
        width = terminal_width(out)
        changed = width is not None and width != self._last_terminal_width
        if width is not None:
            self._last_terminal_width = width
        return width, changed

    def _pad(self, value: str, spec: _ColumnSpec) -> str:
        return value.ljust(spec.width) if spec.align == "left" else value.rjust(spec.width)

    def _layout_for_width(self, width: int | None) -> list[int | None]:
        if width is None:
            return list(range(len(self.specs)))

        fixed_left: list[int | None] = list(range(5))
        right = len(self.specs) - 1
        fixed_right_options: list[list[int | None]] = [
            [right - 2, right - 1, right],
            [right - 2, right],
            [right - 2],
            [right],
            [],
        ]
        metric_pairs = [(5 + i * 2, 5 + i * 2 + 1) for i in range(len(self.metrics))]

        def layout_width(cells: list[int | None]) -> int:
            cell_widths = [(3 if idx is None else self.specs[idx].width) for idx in cells]
            return sum(cell_widths) + 2 * max(0, len(cell_widths) - 1)

        if not metric_pairs:
            for fixed_right in fixed_right_options:
                cells = fixed_left + fixed_right
                if layout_width(cells) <= width:
                    return cells
            return fixed_left

        for fixed_right in fixed_right_options:
            for keep_pairs in range(len(metric_pairs), -1, -1):
                if keep_pairs == len(metric_pairs):
                    prefix_pairs, suffix_pairs = keep_pairs, 0
                    include_ellipsis = False
                else:
                    prefix_pairs = (keep_pairs + 1) // 2
                    suffix_pairs = keep_pairs - prefix_pairs
                    include_ellipsis = True

                prefix_cols = [idx for pair in metric_pairs[:prefix_pairs] for idx in pair]
                suffix_cols = [idx for pair in metric_pairs[len(metric_pairs) - suffix_pairs :] for idx in pair]

                cells: list[int | None] = [*fixed_left, *prefix_cols]
                if include_ellipsis:
                    cells.append(None)
                cells.extend(suffix_cols)
                cells.extend(fixed_right)

                if layout_width(cells) <= width:
                    return cells

        return fixed_left

    def _render_line(
        self,
        columns: Sequence[str],
        *,
        terminal_width: int | None,
        ellipsis_cell: str = "...",
    ) -> str:
        layout = self._layout_for_width(terminal_width)
        selected: list[str] = []
        for idx in layout:
            selected.append(ellipsis_cell if idx is None else columns[idx])
        line = "  ".join(selected)
        if terminal_width is None or _visible_len(line) <= terminal_width:
            return line
        clean = _strip_ansi(line)
        return clean if len(clean) <= terminal_width else f"{clean[: max(0, terminal_width - 3)]}..."

    def print_header(self, *, out: TextIO = sys.stdout, width: int | None = None) -> None:
        terminal_cols = width if width is not None else terminal_width(out)
        header_cols = [self._pad(spec.header, spec) for spec in self.specs]
        divider_cols = ["-" * spec.width for spec in self.specs]
        print(self._render_line(header_cols, terminal_width=terminal_cols, ellipsis_cell="..."), file=out)
        print(self._render_line(divider_cols, terminal_width=terminal_cols, ellipsis_cell="---"), file=out)

    def format_baseline_row(
        self,
        *,
        baseline: BaselineMetrics,
        enabled_metrics: list[str],
        baseline_name: str = "baseline",
        terminal_width: int | None = None,
    ) -> str:
        baseline_size = baseline.size_bytes
        values = [
            "BASE",
            "BASE",
            baseline_name,
            format_size_mb(baseline_size),
            format_ratio(baseline_size, baseline_size),
        ]
        metrics = baseline.metrics or {}
        for metric in enabled_metrics:
            values.append(format_float(metrics.get(metric)))
            values.append("-")
        values.append("-")
        values.append("-")
        values.append(format_seconds(baseline.eval_seconds))
        padded = [self._pad(values[idx], self.specs[idx]) for idx in range(len(self.specs))]
        padded[1] = style(padded[1], bold=True, enabled=self.color)
        padded[2] = style(padded[2], bold=True, enabled=self.color)
        return self._render_line(padded, terminal_width=terminal_width)

    def format_reference_row(
        self,
        *,
        index: str,
        result: VariantResult,
        baseline: BaselineMetrics,
        enabled_metrics: list[str],
        terminal_width: int | None = None,
    ) -> str:
        baseline_size = baseline.size_bytes
        values: list[str] = [
            index,
            "★ ref",
            result.format_name,
            format_size_mb(result.size_bytes),
            format_ratio(baseline_size, result.size_bytes),
        ]
        for metric in enabled_metrics:
            current = result.metrics.get(metric) if result.metrics else None
            values.append(format_float(current))
            values.append("-")
        values.append(format_seconds(result.conversion_seconds))
        values.append(format_seconds(result.decode_seconds))
        values.append(format_seconds(result.eval_seconds))
        padded = [self._pad(values[idx], self.specs[idx]) for idx in range(len(self.specs))]
        padded[1] = style(padded[1], fg=FG_CYAN, bold=True, enabled=self.color)
        padded[2] = style(padded[2], fg=FG_CYAN, bold=True, enabled=self.color)
        return self._render_line(padded, terminal_width=terminal_width)

    def format_running_row(
        self,
        *,
        index: str,
        format_name: str,
        frame: str,
        phase: str,
        conversion_seconds: float | None,
        decode_seconds: float | None,
        eval_seconds: float | None,
        terminal_width: int | None = None,
    ) -> str:
        label = "conv" if phase == "conv" else "dec" if phase == "decode" else "eval" if phase == "eval" else "run"
        values = [
            index,
            f"{frame} {label}",
            format_name,
            "...",
            "...",
        ]
        for _ in self.metrics:
            values.extend(["...", "..."])
        values.append(format_seconds(conversion_seconds) if conversion_seconds is not None else "...")
        values.append(format_seconds(decode_seconds) if decode_seconds is not None else "...")
        values.append(format_seconds(eval_seconds) if eval_seconds is not None else "...")

        padded = [self._pad(values[idx], self.specs[idx]) for idx in range(len(self.specs))]
        status_color = FG_YELLOW if label == "conv" else FG_CYAN if label in {"dec", "eval"} else FG_YELLOW
        padded[1] = style(padded[1], fg=status_color, bold=True, enabled=self.color)
        padded[3] = style(padded[3], fg=FG_GRAY, enabled=self.color)
        for idx in range(4, len(padded) - 3):
            padded[idx] = style(padded[idx], fg=FG_GRAY, enabled=self.color)
        for idx in range(len(padded) - 3, len(padded)):
            padded[idx] = style(padded[idx], fg=FG_GRAY, enabled=self.color)
        return self._render_line(padded, terminal_width=terminal_width)

    def format_result_row(
        self,
        *,
        index: str,
        result: VariantResult,
        baseline: BaselineMetrics,
        delta_reference: dict[str, float] | None,
        enabled_metrics: list[str],
        terminal_width: int | None = None,
    ) -> str:
        baseline_size = baseline.size_bytes
        status_text = "✓ ok" if result.success else "✗ failed"
        values: list[str] = [
            index,
            status_text,
            result.format_name,
            format_size_mb(result.size_bytes),
            format_ratio(baseline_size, result.size_bytes),
        ]
        for metric in enabled_metrics:
            current, _, delta = metric_values(result, delta_reference, metric)
            values.append(format_float(current))
            values.append(format_float(delta))
        values.append(format_seconds(result.conversion_seconds))
        values.append(format_seconds(result.decode_seconds))
        values.append(format_seconds(result.eval_seconds))

        padded = [self._pad(values[idx], self.specs[idx]) for idx in range(len(self.specs))]
        padded[1] = style(padded[1], fg=FG_GREEN if result.success else FG_RED, bold=True, enabled=self.color)
        for metric_idx, metric in enumerate(enabled_metrics):
            delta_col = 5 + metric_idx * 2 + 1
            delta_raw = values[delta_col].strip()
            if delta_raw in {"n/a", "-"}:
                continue
            try:
                delta_value = float(delta_raw)
            except ValueError:
                continue
            improved = is_improvement(metric, delta_value)
            regressed = is_regression(metric, delta_value)
            color = FG_GREEN if improved else FG_RED if regressed else FG_GRAY
            padded[delta_col] = style(padded[delta_col], fg=color, bold=improved, enabled=self.color)
        return self._render_line(padded, terminal_width=terminal_width)


def encode_and_evaluate_with_running_row(
    *, progress: _ProgressTable, index: str, out: TextIO, table_width: int | None, **kwargs: Any
) -> VariantResult:
    """Run `encode_and_evaluate(**kwargs)` in a thread and redraw its running row on *out* until it ends.

    An exception of the thread is raised here, in the caller's thread.
    """

    state: dict[str, object] = {
        "phase": "conv",
        "conversion_seconds": None,
        "decode_seconds": None,
        "eval_seconds": None,
    }
    outcome: dict[str, Any] = {}

    def worker() -> None:
        try:
            outcome["result"] = encode_and_evaluate(progress=state, **kwargs)
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    frames = ["|", "/", "-", "\\"]
    frame_idx = 0
    while thread.is_alive():
        conversion_seconds = state.get("conversion_seconds")
        decode_seconds = state.get("decode_seconds")
        eval_seconds = state.get("eval_seconds")
        line = progress.format_running_row(
            index=index,
            format_name=kwargs["label"],
            frame=frames[frame_idx % len(frames)],
            phase=str(state.get("phase") or "run"),
            conversion_seconds=conversion_seconds if isinstance(conversion_seconds, int | float) else None,
            decode_seconds=decode_seconds if isinstance(decode_seconds, int | float) else None,
            eval_seconds=eval_seconds if isinstance(eval_seconds, int | float) else None,
            terminal_width=table_width,
        )
        clear_and_overwrite_line(out=out, line=line)
        thread.join(0.12)
        frame_idx += 1
    clear_and_overwrite_line(out=out, line="")
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]
