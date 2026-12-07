from __future__ import annotations

import csv
import json
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .context import OpEvent, ReportContext

TIMING_CSV_HEADERS = [
    "format",
    "event_index",
    "config_op_index",
    "config_transform_index",
    "timing_label",
    "timing_label_source",
    "transform",
    "elapsed_ms",
    "cuda_elapsed_ms",
    "started_ms",
    "ended_ms",
    "category",
    "cache_hit",
    "input_fields",
    "output_fields",
    "step",
    "stage",
    "phase",
    "source",
    "method",
    "to_field",
    "src_field",
    "index_field",
    "labels",
    "params_json",
]


@dataclass
class _PendingCudaTiming:
    event: OpEvent
    start_event: Any
    end_event: Any


class TimingRecorder:
    """Small adapter that records coarse timings into the normal report timeline."""

    def __init__(self, report: ReportContext | None) -> None:
        self.report = report
        self._scopes: list[dict[str, Any]] = []
        self._pending_cuda: list[_PendingCudaTiming] = []

    @contextmanager
    def scope(self, **params: Any) -> Iterator[None]:
        self._scopes.append({key: value for key, value in params.items() if value is not None})
        try:
            yield
        finally:
            self._scopes.pop()

    @contextmanager
    def record(
        self,
        timing_label: str,
        *,
        op_type: str,
        params: dict[str, Any] | None = None,
        category: str | None = "compute",
        cuda: bool = False,
    ) -> Iterator[None]:
        if self.report is None:
            yield
            return

        merged_params = self._merged_params(params)
        start_event = None
        end_event = None
        if cuda:
            import torch

            if torch.cuda.is_available():
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()

        start_perf = time.perf_counter()
        try:
            yield
        finally:
            if end_event is not None:
                end_event.record()
            end_perf = time.perf_counter()
            self.report.add_op_event(
                op_type=op_type,
                params=merged_params,
                start_perf=start_perf,
                end_perf=end_perf,
                stats={},
                category=category,
                timing_label=timing_label,
            )
            if start_event is not None and end_event is not None:
                self._pending_cuda.append(
                    _PendingCudaTiming(
                        event=self.report.ops[-1],
                        start_event=start_event,
                        end_event=end_event,
                    )
                )

    def add_duration(
        self,
        timing_label: str,
        *,
        op_type: str,
        elapsed_seconds: float,
        params: dict[str, Any] | None = None,
        category: str | None = "compute",
    ) -> None:
        if self.report is None or elapsed_seconds <= 0.0:
            return
        end_perf = time.perf_counter()
        self.report.add_op_event(
            op_type=op_type,
            params=self._merged_params(params),
            start_perf=end_perf - float(elapsed_seconds),
            end_perf=end_perf,
            category=category,
            timing_label=timing_label,
        )

    def resolve_cuda_events(self) -> None:
        if not self._pending_cuda:
            return
        import torch

        torch.cuda.synchronize()
        for pending in self._pending_cuda:
            if pending.event.stats is None:
                pending.event.stats = {}
            pending.event.stats["cuda_elapsed_ms"] = float(pending.start_event.elapsed_time(pending.end_event))
        self._pending_cuda.clear()

    def _merged_params(self, params: dict[str, Any] | None) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for scope in self._scopes:
            merged.update(scope)
        if params:
            merged.update({key: value for key, value in params.items() if value is not None})
        return merged


def resolved_timing_label(event: OpEvent) -> str:
    if event.timing_label:
        return event.timing_label
    inputs = ", ".join(event.input_fields) if event.input_fields else "none"
    return f"{event.op_type}: {inputs}"


def build_timing_rows(report: ReportContext, *, format_name: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in report.ops:
        params = event.params
        stats = event.stats or {}
        rows.append({
            "format": format_name,
            "event_index": event.index,
            "config_op_index": event.config_op_index,
            "config_transform_index": event.config_transform_index,
            "timing_label": resolved_timing_label(event),
            "timing_label_source": "explicit" if event.timing_label else "generated",
            "transform": event.op_type,
            "elapsed_ms": event.elapsed_ms,
            "cuda_elapsed_ms": stats.get("cuda_elapsed_ms"),
            "started_ms": event.started_ms,
            "ended_ms": event.ended_ms,
            "category": event.category,
            "cache_hit": event.cache_hit,
            "input_fields": list(event.input_fields),
            "output_fields": list(event.output_fields),
            "step": params.get("step"),
            "stage": params.get("stage"),
            "phase": params.get("phase"),
            "source": params.get("source"),
            "method": params.get("method"),
            "to_field": params.get("to_field"),
            "src_field": params.get("src_field"),
            "index_field": params.get("index_field"),
            "labels": params.get("labels"),
            "params": params,
        })
    return rows


def build_timing_groups(report: ReportContext, *, format_name: str | None = None) -> list[dict[str, Any]]:
    grouped: OrderedDict[str, dict[str, Any]] = OrderedDict()
    for event in report.ops:
        label = resolved_timing_label(event)
        group = grouped.setdefault(
            label,
            {
                "format": format_name,
                "timing_label": label,
                "timing_label_source": "explicit" if event.timing_label else "generated",
                "elapsed_ms": 0.0,
                "cuda_elapsed_ms": 0.0,
                "cuda_event_count": 0,
                "event_count": 0,
                "event_indices": [],
                "transforms": [],
            },
        )
        group["elapsed_ms"] += event.elapsed_ms
        stats = event.stats or {}
        if stats.get("cuda_elapsed_ms") is not None:
            group["cuda_elapsed_ms"] += float(stats["cuda_elapsed_ms"])
            group["cuda_event_count"] += 1
        group["event_count"] += 1
        group["event_indices"].append(event.index)
        if event.op_type not in group["transforms"]:
            group["transforms"].append(event.op_type)
        if event.timing_label:
            group["timing_label_source"] = "explicit"
    return sorted(grouped.values(), key=lambda row: float(row["elapsed_ms"]), reverse=True)


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def write_timing_csv(
    *,
    report: ReportContext,
    destination: Path,
    format_name: str | None = None,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = build_timing_rows(report, format_name=format_name)
    with destination.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(TIMING_CSV_HEADERS)
        for row in rows:
            writer.writerow([
                _csv_value(row.get("format")),
                _csv_value(row.get("event_index")),
                _csv_value(row.get("config_op_index")),
                _csv_value(row.get("config_transform_index")),
                _csv_value(row.get("timing_label")),
                _csv_value(row.get("timing_label_source")),
                _csv_value(row.get("transform")),
                _csv_value(row.get("elapsed_ms")),
                _csv_value(row.get("cuda_elapsed_ms")),
                _csv_value(row.get("started_ms")),
                _csv_value(row.get("ended_ms")),
                _csv_value(row.get("category")),
                _csv_value(row.get("cache_hit")),
                _csv_value(row.get("input_fields")),
                _csv_value(row.get("output_fields")),
                _csv_value(row.get("step")),
                _csv_value(row.get("stage")),
                _csv_value(row.get("phase")),
                _csv_value(row.get("source")),
                _csv_value(row.get("method")),
                _csv_value(row.get("to_field")),
                _csv_value(row.get("src_field")),
                _csv_value(row.get("index_field")),
                _csv_value(row.get("labels")),
                _csv_value(row.get("params")),
            ])
    return destination


def write_compare_timing_csv(*, destination: Path, results: list[Any]) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(TIMING_CSV_HEADERS)
        for result in results:
            report = getattr(result, "report_ctx", None)
            if report is None:
                continue
            for row in build_timing_rows(report, format_name=str(result.format_name)):
                writer.writerow([
                    _csv_value(row.get("format")),
                    _csv_value(row.get("event_index")),
                    _csv_value(row.get("config_op_index")),
                    _csv_value(row.get("config_transform_index")),
                    _csv_value(row.get("timing_label")),
                    _csv_value(row.get("timing_label_source")),
                    _csv_value(row.get("transform")),
                    _csv_value(row.get("elapsed_ms")),
                    _csv_value(row.get("cuda_elapsed_ms")),
                    _csv_value(row.get("started_ms")),
                    _csv_value(row.get("ended_ms")),
                    _csv_value(row.get("category")),
                    _csv_value(row.get("cache_hit")),
                    _csv_value(row.get("input_fields")),
                    _csv_value(row.get("output_fields")),
                    _csv_value(row.get("step")),
                    _csv_value(row.get("stage")),
                    _csv_value(row.get("phase")),
                    _csv_value(row.get("source")),
                    _csv_value(row.get("method")),
                    _csv_value(row.get("to_field")),
                    _csv_value(row.get("src_field")),
                    _csv_value(row.get("index_field")),
                    _csv_value(row.get("labels")),
                    _csv_value(row.get("params")),
                ])
    return destination
