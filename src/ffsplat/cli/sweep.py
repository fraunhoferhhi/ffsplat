from __future__ import annotations

import copy
import csv
import json
import os
import re
import sys
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise, product
from pathlib import Path
from typing import Any

from jsonargparse import ArgumentParser

from ..cli.benchmark import (
    TABLE_METRICS,
    BaselineMetrics,
    VariantResult,
    _ProgressTable,
    build_summary_context,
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
from ..cli.convert import (
    EvaluationPayload,
    _collect_attribute_stats_from_output,
    _ingest_container_if_needed,
    _load_input_gaussians,
    _maybe_run_dataset_evaluation,
    _validate_input,
)
from ..cli.pretty import FG_GRAY, color_enabled, format_float, format_ratio, format_size_mb, style
from ..coding.scene_encoder import EncodingParams
from ..reports.evaluation import load_dataset
from ..reports.html import write_compare_summary_html, write_html_report
from ..utils.device import default_device
from .format_discovery import OUTPUT_FORMAT_HELP, check_output_format
from .input_format_infer import resolve_input_format

JSON_INDENT = 2
SURVEY_3DGSZIP_CSV_HEADERS = ["Submethod", "PSNR", "SSIM", "LPIPS", "Size [Bytes]", "#Gaussians"]


@dataclass
class SweepConfig:
    input: Path
    input_format: str
    output_root: Path
    output_format: str
    no_run_dir: bool
    dataset_path: Path
    eval_data_factor: int
    test_every: int
    report_html: Path | None
    export_3dgszip_csv: Path | None
    submethod: str | None
    no_lpips: bool
    no_dreamsim: bool
    no_progress: bool
    quiet: bool
    keep_going: bool
    device: str
    verbose: bool
    sweeps: list[SweepAxis]


@dataclass(frozen=True)
class SweepAxis:
    transform: str
    dotted_key: str
    input_fields: list[str] | None
    values: list[int | float | str]


@dataclass(frozen=True)
class SweepEntry:
    label: str
    output_dir: Path
    values: list[int | float | str]
    encoding_params: EncodingParams


def _get_enabled_metrics(cfg: SweepConfig) -> list[str]:
    enabled: list[str] = []
    for metric in TABLE_METRICS:
        if metric == "lpips" and cfg.no_lpips:
            continue
        if metric == "dreamsim" and cfg.no_dreamsim:
            continue
        enabled.append(metric)
    return enabled


def _format_sweep_value(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{value:g}"


def _format_sweep_value_any(value: int | float | str) -> str:
    if isinstance(value, int | float):
        return _format_sweep_value(value)
    return str(value)


def _normalize_sweep_input_fields(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    flattened: list[str] = []
    for entry in values:
        for item in entry.split(","):
            normalized = item.strip()
            if normalized:
                flattened.append(normalized)
    return flattened or None


def _normalize_sweep_values(values: list[str]) -> list[int | float | str]:
    flattened: list[str] = []
    for entry in values:
        for item in entry.split(","):
            normalized = item.strip()
            if normalized:
                flattened.append(normalized)

    parsed: list[int | float | str] = []
    for token in flattened:
        with suppress(ValueError):
            parsed.append(int(token))
            continue
        with suppress(ValueError):
            parsed.append(float(token))
            continue
        parsed.append(token)
    return parsed


def _op_matches_input_fields(op_input_fields: object, wanted: list[str] | None) -> bool:
    if not wanted:
        return True
    if isinstance(op_input_fields, list):
        return all(field in op_input_fields for field in wanted)
    if isinstance(op_input_fields, dict):
        prefix = op_input_fields.get("from_fields_with_prefix")
        if isinstance(prefix, str):
            return all(field.startswith(prefix) for field in wanted)
    return False


_SWEEP_KEY_INDEX_RE = re.compile(r"^(?P<name>[^\[\]]+)(?P<rest>(?:\[\d+\])*)$")
_SWEEP_KEY_INDEX_TOKEN_RE = re.compile(r"\[(?P<idx>\d+)\]")


def _parse_sweep_key(dotted_key: str) -> list[str | int]:
    parts: list[str | int] = []
    for raw_part in (part for part in dotted_key.split(".") if part):
        if raw_part.isdigit():
            parts.append(int(raw_part))
            continue
        match = _SWEEP_KEY_INDEX_RE.match(raw_part)
        if match is None:
            parts.append(raw_part)
            continue
        name = match.group("name")
        parts.append(name)
        rest = match.group("rest")
        for idx_match in _SWEEP_KEY_INDEX_TOKEN_RE.finditer(rest):
            parts.append(int(idx_match.group("idx")))
    return parts


def _apply_sweep_override(
    params: EncodingParams,
    *,
    transform: str,
    dotted_key: str,
    input_fields: list[str] | None,
    value: int | float | str,
) -> None:
    key_parts = _parse_sweep_key(dotted_key)
    if not key_parts:
        return
    for op in params.ops:
        if not isinstance(op, dict):
            continue
        if not _op_matches_input_fields(op.get("input_fields"), input_fields):
            continue
        transforms = op.get("transforms")
        if not isinstance(transforms, list):
            continue
        for transform_entry in transforms:
            if not isinstance(transform_entry, dict) or transform not in transform_entry:
                continue
            t_params = transform_entry.get(transform)
            if not isinstance(t_params, dict):
                continue
            cursor: Any = t_params
            for part, next_part in pairwise(key_parts):
                if isinstance(part, str) and cursor.get(part) is None:
                    cursor[part] = [] if isinstance(next_part, int) else {}
                cursor = cursor[part]

            cursor[key_parts[-1]] = value


def _write_baseline_metadata(root: Path, baseline: BaselineMetrics) -> None:
    destination = root / "baseline_metrics.json"
    destination.write_text(
        json.dumps(
            {
                "size_bytes": baseline.size_bytes,
                "metrics": baseline.metrics,
                "errors": baseline.errors,
                "warnings": baseline.warnings,
                "eval_seconds": baseline.eval_seconds,
            },
            indent=JSON_INDENT,
        ),
        encoding="utf-8",
    )


def _write_variant_metadata(result: VariantResult, *, sweep: list[dict[str, object]]) -> None:
    destination = result.output_dir / "sweep_variant.json"
    payload = {
        "variant": result.format_name,
        "sweep": sweep,
        "size_bytes": result.size_bytes,
        "metrics": result.metrics,
        "success": result.success,
        "conversion_seconds": result.conversion_seconds,
        "decode_seconds": result.decode_seconds,
        "eval_seconds": result.eval_seconds,
        "warnings": result.warnings,
        "errors": result.errors,
        "per_config_report_relpath": str(result.report_relpath) if result.report_relpath else None,
    }
    destination.write_text(json.dumps(payload, indent=JSON_INDENT), encoding="utf-8")


def _write_sweep_csv(
    root: Path,
    *,
    cfg: SweepConfig,
    baseline: BaselineMetrics,
    entries: list[SweepEntry],
    results: list[VariantResult],
) -> None:
    destination = root / "sweep_metrics.csv"
    headers = [
        "variant",
        "sweep",
        "size_bytes",
        "size_ratio_uncompressed",
        *TABLE_METRICS,
        *[f"delta_{metric}" for metric in TABLE_METRICS],
        "warnings",
        "errors",
        "output_dir",
        "per_config_report_relpath",
        "conversion_seconds",
        "decode_seconds",
        "eval_seconds",
    ]
    baseline_size = baseline.size_bytes
    sweep_value_by_label = {entry.label: entry.values for entry in entries}
    rows: list[list[str]] = []
    baseline_row = [
        "baseline",
        "",
        str(baseline.size_bytes or ""),
        format_ratio(baseline_size, baseline_size),
    ]
    baseline_metrics = baseline.metrics or {}
    for metric in TABLE_METRICS:
        baseline_row.append(format_float(baseline_metrics.get(metric)))
    for _ in TABLE_METRICS:
        baseline_row.append("n/a")
    baseline_row.extend([
        ";".join(baseline.warnings),
        ";".join(baseline.errors),
        str(root),
        "",
        "",
        "",
        str(baseline.eval_seconds) if baseline.eval_seconds is not None else "",
    ])
    rows.append(baseline_row)

    for result in results:
        sweep_values = sweep_value_by_label.get(result.format_name)
        sweep_description = (
            ";".join(
                f"{axis.transform}.{axis.dotted_key}={_format_sweep_value_any(value)}"
                for axis, value in zip(cfg.sweeps, sweep_values, strict=True)
            )
            if sweep_values is not None
            else ""
        )
        row = [
            result.format_name,
            sweep_description,
            str(result.size_bytes or ""),
            format_ratio(baseline_size, result.size_bytes),
        ]
        metric_entries = [metric_values(result, baseline.metrics, metric) for metric in TABLE_METRICS]
        for current, _, _ in metric_entries:
            row.append(format_float(current))
        for _, _, delta in metric_entries:
            row.append(format_float(delta))
        row.extend([
            ";".join(result.warnings),
            ";".join(result.errors),
            str(result.output_dir),
            result.report_relpath or "",
            str(result.conversion_seconds) if result.conversion_seconds is not None else "",
            str(result.decode_seconds) if result.decode_seconds is not None else "",
            str(result.eval_seconds) if result.eval_seconds is not None else "",
        ])
        rows.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_sweep_json(
    root: Path,
    *,
    cfg: SweepConfig,
    baseline: BaselineMetrics,
    entries: list[SweepEntry],
    results: list[VariantResult],
) -> None:
    destination = root / "sweep_metrics.json"
    sweep_value_by_label = {entry.label: entry.values for entry in entries}
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "command_line": " ".join(map(str, sys.argv)),
        "input": str(cfg.input),
        "input_format": cfg.input_format,
        "output_format": cfg.output_format,
        "sweeps": [
            {
                "transform": axis.transform,
                "key": axis.dotted_key,
                "input_fields": axis.input_fields,
                "values": axis.values,
            }
            for axis in cfg.sweeps
        ],
        "baseline": {
            "size_bytes": baseline.size_bytes,
            "metrics": baseline.metrics,
            "errors": baseline.errors,
            "warnings": baseline.warnings,
            "eval_seconds": baseline.eval_seconds,
        },
        "variants": [
            {
                "variant": result.format_name,
                "sweep": [
                    {
                        "transform": axis.transform,
                        "key": axis.dotted_key,
                        "input_fields": axis.input_fields,
                        "value": value,
                    }
                    for axis, value in zip(
                        cfg.sweeps,
                        (sweep_value_by_label.get(result.format_name) or []),
                        strict=True,
                    )
                ],
                "size_bytes": result.size_bytes,
                "metrics": result.metrics,
                "success": result.success,
                "conversion_seconds": result.conversion_seconds,
                "decode_seconds": result.decode_seconds,
                "eval_seconds": result.eval_seconds,
                "warnings": result.warnings,
                "errors": result.errors,
                "output_dir": str(result.output_dir),
                "per_config_report_relpath": str(result.report_relpath) if result.report_relpath else None,
            }
            for result in results
        ],
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=JSON_INDENT), encoding="utf-8")


def _survey_value(value: object | None) -> str:
    if value is None:
        return ""
    return str(value)


def _variant_row_key(
    *, submethod: str, output_format: str, axes: list[SweepAxis], values: list[int | float | str]
) -> str:
    suffix = "__".join(
        f"{axis.transform}.{axis.dotted_key}={_format_sweep_value_any(value)}"
        for axis, value in zip(axes, values, strict=True)
    )
    return f"{submethod}-{output_format}-sweep-{suffix}"


def _write_3dgszip_survey_csv(
    destination: Path,
    *,
    cfg: SweepConfig,
    baseline: BaselineMetrics,
    entries: list[SweepEntry],
    results: list[VariantResult],
    num_gaussians: int,
) -> None:
    if cfg.submethod is None:
        raise RuntimeError("Missing --submethod for 3DGS.zip survey CSV export.")
    if baseline.metrics is None:
        raise RuntimeError("Baseline metrics unavailable; cannot export 3DGS.zip survey CSV.")
    if any(not result.success for result in results):
        raise RuntimeError("One or more variants failed; cannot export 3DGS.zip survey CSV.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(SURVEY_3DGSZIP_CSV_HEADERS)

        baseline_metrics = baseline.metrics
        writer.writerow([
            f"{cfg.submethod}-uncompressed",
            _survey_value(baseline_metrics.get("psnr")),
            _survey_value(baseline_metrics.get("ssim")),
            _survey_value(baseline_metrics.get("lpips")),
            _survey_value(baseline.size_bytes),
            _survey_value(num_gaussians),
        ])

        sweep_value_by_label = {entry.label: entry.values for entry in entries}
        for result in results:
            sweep_values = sweep_value_by_label.get(result.format_name)
            if sweep_values is None:
                continue
            metrics = result.metrics or {}
            writer.writerow([
                _variant_row_key(
                    submethod=cfg.submethod,
                    output_format=cfg.output_format,
                    axes=cfg.sweeps,
                    values=sweep_values,
                ),
                _survey_value(metrics.get("psnr")),
                _survey_value(metrics.get("ssim")),
                _survey_value(metrics.get("lpips")),
                _survey_value(result.size_bytes),
                _survey_value(num_gaussians),
            ])


def run_sweep(cfg: SweepConfig) -> None:
    _validate_input(cfg.input)
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    run_dir, run_timestamp, run_shortid = create_run_directory(cfg.output_root, no_run_dir=cfg.no_run_dir)
    run_name = run_dir.name
    console_out = sys.stdout
    redirect_cm = None
    if not cfg.quiet and sys.stdout.isatty():
        redirect_cm = redirect_process_output_to_file(destination=run_dir / "console_output.log")
        console_out, _ = redirect_cm.__enter__()
    use_color = color_enabled(console_out) and not cfg.quiet
    if not cfg.quiet:
        print(f"Run directory: {run_dir}", file=console_out)

    report_root: Path | None = None
    per_config_html_root: Path | None = None
    if cfg.report_html:
        report_suffix = f"sweep_{run_timestamp}_{run_shortid}"
        report_root = cfg.report_html / report_suffix
        per_config_html_root = report_root / "formats"
        per_config_html_root.mkdir(parents=True, exist_ok=True)

    input_container = _ingest_container_if_needed(cfg.input, cfg.input_format)
    gaussians = _load_input_gaussians(
        input_path=cfg.input,
        input_format=cfg.input_format,
        device=cfg.device,
        verbose=cfg.verbose,
        container=input_container,
    )
    if gaussians is None:
        raise RuntimeError("Input Gaussians were not loaded")
    num_gaussians = gaussians.num_gaussians

    input_size_bytes = scene_size_bytes(cfg.input, input_container)
    if not cfg.quiet:
        loaded_note = (
            f"Loaded input: {cfg.input}  ({format_size_mb(input_size_bytes)} MB, {gaussians.num_gaussians} GS)"
        )
        print(style(loaded_note, fg=FG_GRAY, dim=True, enabled=use_color), file=console_out)

    dataset = load_dataset(
        cfg.dataset_path,
        quiet=cfg.quiet,
        factor=cfg.eval_data_factor,
        test_every=cfg.test_every,
        disable_progress=cfg.no_progress,
    )
    baseline = BaselineMetrics(size_bytes=input_size_bytes)
    enabled_metrics = _get_enabled_metrics(cfg)

    if not cfg.quiet:
        print(style("Evaluating baseline...", fg=FG_GRAY, dim=True, enabled=use_color), file=console_out)
    baseline_started = time.perf_counter()
    baseline_run = evaluate_baseline(gaussians=gaussians, dataset=dataset, cfg=cfg)
    baseline.eval_seconds = time.perf_counter() - baseline_started
    baseline.metrics = dict(baseline_run.mean_metrics)
    _write_baseline_metadata(run_dir, baseline)

    base_params = EncodingParams.from_template_yaml(cfg.output_format)
    axes = cfg.sweeps
    axis_values = [axis.values for axis in axes]
    combos = list(product(*axis_values))

    variant_labels = [
        "__".join(
            f"{axis.transform}.{axis.dotted_key}={_format_sweep_value_any(value)}"
            for axis, value in zip(axes, values, strict=True)
        )
        for values in combos
    ]
    planned = plan_variant_dirs(run_dir, variant_labels)
    entries: list[SweepEntry] = []
    for (label, output_dir), values in zip(planned, combos, strict=True):
        encoding_params = copy.deepcopy(base_params)
        for axis, value in zip(axes, values, strict=True):
            _apply_sweep_override(
                encoding_params,
                transform=axis.transform,
                dotted_key=axis.dotted_key,
                input_fields=axis.input_fields,
                value=value,
            )
        entries.append(
            SweepEntry(
                label=label,
                output_dir=output_dir,
                values=list(values),
                encoding_params=encoding_params,
            )
        )

    results: list[VariantResult] = []

    progress: _ProgressTable | None = None
    table_width: int | None = None
    if not cfg.quiet:
        progress = _ProgressTable(
            formats=[entry.label for entry in entries], metrics=enabled_metrics, total=len(entries), color=use_color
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

    sweep_completed = False
    try:
        for entry in entries:
            idx = len(results) + 1
            index = f"{idx}/{len(entries)}"
            result: VariantResult
            if progress is None or not console_out.isatty():
                result = encode_and_evaluate(
                    cfg=cfg,
                    gaussians=gaussians,
                    dataset=dataset,
                    label=entry.label,
                    output_dir=entry.output_dir,
                    encoding=entry.encoding_params,
                )
                if progress is not None:
                    print(
                        progress.format_result_row(
                            index=index,
                            result=result,
                            baseline=baseline,
                            delta_reference=baseline.metrics,
                            enabled_metrics=enabled_metrics,
                            terminal_width=table_width,
                        ),
                        file=console_out,
                    )
            else:
                result = encode_and_evaluate_with_running_row(
                    progress=progress,
                    index=index,
                    out=console_out,
                    table_width=table_width,
                    cfg=cfg,
                    gaussians=gaussians,
                    dataset=dataset,
                    label=entry.label,
                    output_dir=entry.output_dir,
                    encoding=entry.encoding_params,
                )
                print(
                    progress.format_result_row(
                        index=index,
                        result=result,
                        baseline=baseline,
                        delta_reference=baseline.metrics,
                        enabled_metrics=enabled_metrics,
                        terminal_width=table_width,
                    ),
                    file=console_out,
                )

            results.append(result)

            if (
                report_root
                and per_config_html_root
                and result.report_ctx is not None
                and result.eval_run is not None
                and result.output_container is not None
            ):
                per_variant_name = sanitize_dir_name(result.format_name)
                per_variant_dir = per_config_html_root / per_variant_name
                per_variant_dir.mkdir(parents=True, exist_ok=True)
                assets_root = per_variant_dir / "report_assets"
                payload = EvaluationPayload(runs=[baseline_run, result.eval_run], assets_root=assets_root)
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
                    destination=per_variant_dir,
                    input_path=cfg.input,
                    output_path=result.output_dir,
                    description=result.format_name,
                    container=result.output_container,
                )
                if html_path is not None:
                    result.report_path = html_path
                    result.report_relpath = os.path.relpath(html_path, start=report_root)

            _write_variant_metadata(
                result,
                sweep=[
                    {
                        "transform": axis.transform,
                        "key": axis.dotted_key,
                        "input_fields": axis.input_fields,
                        "value": value,
                    }
                    for axis, value in zip(cfg.sweeps, entry.values, strict=True)
                ],
            )
            result.output_container = None

            if not result.success and not cfg.keep_going:
                break
        sweep_completed = True
    finally:
        if not sweep_completed and redirect_cm is not None:
            redirect_cm.__exit__(None, None, None)
    failures = [result for result in results if not result.success]
    _write_sweep_csv(run_dir, cfg=cfg, baseline=baseline, entries=entries, results=results)
    _write_sweep_json(run_dir, cfg=cfg, baseline=baseline, entries=entries, results=results)
    if cfg.export_3dgszip_csv is not None:
        _write_3dgszip_survey_csv(
            cfg.export_3dgszip_csv,
            cfg=cfg,
            baseline=baseline,
            entries=entries,
            results=results,
            num_gaussians=num_gaussians,
        )

    if report_root:
        sweeps_description = ", ".join(f"{axis.transform}.{axis.dotted_key}" for axis in cfg.sweeps)
        summary_context = build_summary_context(
            run_name=run_name,
            description=f"Sweep generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            input_path=cfg.input,
            formats_description=f"{cfg.output_format} sweep ({sweeps_description})",
            dataset_path=cfg.dataset_path,
            baseline=baseline,
            results=results,
            enabled_metrics=enabled_metrics,
        )
        summary_path = write_compare_summary_html(context=summary_context, destination=report_root)
        print(f"Merged sweep report: {summary_path}", file=console_out)
    if failures and not cfg.keep_going:
        if not cfg.quiet:
            print(file=console_out)
            print("Failure summary:", file=console_out)
            for result in failures:
                print(f"  - {result.format_name}: {format_failure_details(result)}", file=console_out)
                if result.report_relpath:
                    print(f"      Report: {result.report_relpath}", file=console_out)
        if redirect_cm is not None:
            redirect_cm.__exit__(None, None, None)
        sys.exit(1)
    if redirect_cm is not None:
        redirect_cm.__exit__(None, None, None)


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Sweep a single output configuration over one or more parameters.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input scene file or directory")
    parser.add_argument("--input-format", type=str, default=None, help="Input scene format")
    parser.add_argument("--output", type=Path, required=True, help="Root directory for sweep outputs")
    parser.add_argument(
        "--no-run-dir",
        action="store_true",
        help="Write outputs directly under --output (skip creating a timestamped run_*/ directory).",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        required=True,
        help=f"Base output format to sweep: {OUTPUT_FORMAT_HELP}",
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
    parser.add_argument("--keep-going", action="store_true", help="Continue despite sweep failures")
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
        help="Device for encoding and evaluation (default: cuda if torch finds a GPU, else cpu); rendering needs cuda",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--sweep-transform",
        action="append",
        required=True,
        help="Transform name to modify (repeat; order must match --sweep-key/--sweep-values).",
    )
    parser.add_argument(
        "--sweep-key",
        action="append",
        required=True,
        help=(
            "Dotted key path inside the transform params to set (repeat; order must match --sweep-transform). "
            "Supports list indices as `.0` or `[0]` (e.g. `candidates[0].coding_params.method`)."
        ),
    )
    parser.add_argument(
        "--sweep-input-fields",
        nargs="*",
        action="append",
        help=(
            "Optional subset of input fields to target (repeat; order must match --sweep-transform). "
            "Matches against op.input_fields (list) or op.input_fields.from_fields_with_prefix (string). "
            "Accepts multiple values and/or comma-separated entries."
        ),
    )
    parser.add_argument(
        "--sweep-values",
        nargs="+",
        action="append",
        required=True,
        help="Sweep values to try (repeat; order must match --sweep-transform; accepts comma-separated entries).",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    check_output_format(parser, args.output_format)
    input_format = resolve_input_format(
        input_path=args.input,
        input_format=args.input_format,
        verbose=args.verbose,
        quiet=args.quiet,
    )
    if input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")
    if args.export_3dgszip_csv is not None and not args.submethod:
        parser.error("--submethod is required when --export-3dgszip-csv is set")
    sweep_input_fields = args.sweep_input_fields
    if sweep_input_fields is None:
        sweep_input_fields = [[] for _ in args.sweep_transform]

    sweeps = [
        SweepAxis(
            transform=transform,
            dotted_key=key,
            input_fields=_normalize_sweep_input_fields(fields),
            values=_normalize_sweep_values(values),
        )
        for transform, key, fields, values in zip(
            args.sweep_transform,
            args.sweep_key,
            sweep_input_fields,
            args.sweep_values,
            strict=True,
        )
    ]

    config = SweepConfig(
        input=args.input,
        input_format=input_format,
        output_root=args.output,
        output_format=args.output_format,
        no_run_dir=args.no_run_dir,
        dataset_path=args.dataset_path,
        eval_data_factor=args.eval_data_factor,
        test_every=args.test_every,
        report_html=args.report_html,
        export_3dgszip_csv=args.export_3dgszip_csv,
        submethod=args.submethod,
        no_lpips=args.no_lpips,
        no_dreamsim=args.no_dreamsim,
        no_progress=args.no_progress,
        quiet=args.quiet,
        keep_going=args.keep_going,
        device=args.device,
        verbose=args.verbose,
        sweeps=sweeps,
    )
    run_sweep(config)
