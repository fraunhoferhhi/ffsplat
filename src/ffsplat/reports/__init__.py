"""Reporting utilities for ffsplat encoders."""

from .cli import render_cli_report, render_trace_cli
from .context import Artifact, OpEvent, ReportContext, ViewComparison
from .evaluation import (
    EvaluationConfig,
    EvaluationRun,
    ViewSample,
    evaluate_gaussians,
    load_dataset,
    save_diff_image,
    write_metrics_csv,
)
from .html import generate_html_report, render_html_report, write_html_report
from .timings import TimingRecorder, build_timing_groups, build_timing_rows, write_compare_timing_csv, write_timing_csv
from .transform_stats import collect_transform_stats, register_cli_renderer, render_transform_stats_cli

__all__ = [
    "Artifact",
    "EvaluationConfig",
    "EvaluationRun",
    "OpEvent",
    "ReportContext",
    "TimingRecorder",
    "ViewComparison",
    "ViewSample",
    "build_timing_groups",
    "build_timing_rows",
    "collect_transform_stats",
    "evaluate_gaussians",
    "generate_html_report",
    "load_dataset",
    "register_cli_renderer",
    "render_cli_report",
    "render_html_report",
    "render_trace_cli",
    "render_transform_stats_cli",
    "save_diff_image",
    "write_compare_timing_csv",
    "write_html_report",
    "write_metrics_csv",
    "write_timing_csv",
]
