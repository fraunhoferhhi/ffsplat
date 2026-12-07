from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..utils.units import bytes_to_megabytes


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _summarize_params(params: dict[str, Any], *, limit: int = 160) -> str:
    try:
        summary = json.dumps(params, sort_keys=True, default=str)
    except TypeError:
        summary = repr(params)
    summary = summary.replace("\n", " ")
    return summary if len(summary) <= limit else summary[: limit - 3] + "..."


@dataclass
class OpEvent:
    index: int
    op_type: str
    params: dict[str, Any]
    params_summary: str
    started_ms: float
    ended_ms: float
    elapsed_ms: float
    stats: dict[str, Any] | None = None
    category: str | None = None
    cache_hit: bool | None = None
    input_fields: tuple[str, ...] = field(default_factory=tuple)
    output_fields: tuple[str, ...] = field(default_factory=tuple)
    trace: dict[str, Any] | None = None
    config_op_index: int | None = None
    config_transform_index: int | None = None
    timing_label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "op_type": self.op_type,
            "params": self.params,
            "params_summary": self.params_summary,
            "started_ms": self.started_ms,
            "ended_ms": self.ended_ms,
            "elapsed_ms": self.elapsed_ms,
            "stats": self.stats,
        }
        if self.category is not None:
            data["category"] = self.category
        if self.cache_hit is not None:
            data["cache_hit"] = self.cache_hit
        if self.input_fields:
            data["input_fields"] = list(self.input_fields)
        if self.output_fields:
            data["output_fields"] = list(self.output_fields)
        if self.trace is not None:
            data["trace"] = self.trace
        if self.config_op_index is not None:
            data["config_op_index"] = self.config_op_index
        if self.config_transform_index is not None:
            data["config_transform_index"] = self.config_transform_index
        if self.timing_label is not None:
            data["timing_label"] = self.timing_label
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OpEvent:
        params_raw = data.get("params")
        cache_hit_raw = data.get("cache_hit")
        if isinstance(cache_hit_raw, bool):
            cache_hit_value = cache_hit_raw
        elif cache_hit_raw is None:
            cache_hit_value = None
        else:
            cache_hit_value = str(cache_hit_raw).lower() == "true"
        return cls(
            index=int(data.get("index", 0)),
            op_type=str(data.get("op_type", "")),
            params=copy.deepcopy(params_raw) if isinstance(params_raw, dict) else {},
            params_summary=str(data.get("params_summary", "")),
            started_ms=float(data.get("started_ms", 0.0) or 0.0),
            ended_ms=float(data.get("ended_ms", 0.0) or 0.0),
            elapsed_ms=float(data.get("elapsed_ms", 0.0) or 0.0),
            stats=data.get("stats"),
            category=data.get("category"),
            cache_hit=cache_hit_value,
            input_fields=tuple(str(value) for value in data.get("input_fields", []) if value is not None),
            output_fields=tuple(str(value) for value in data.get("output_fields", []) if value is not None),
            trace=data.get("trace") if isinstance(data.get("trace"), dict) else None,
            config_op_index=int(data["config_op_index"]) if data.get("config_op_index") is not None else None,
            config_transform_index=int(data["config_transform_index"])
            if data.get("config_transform_index") is not None
            else None,
            timing_label=str(data["timing_label"]) if data.get("timing_label") is not None else None,
        )


@dataclass
class Artifact:
    path: str
    bytes: int
    field: str | None = None
    kind: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "path": self.path,
            "bytes": self.bytes,
        }
        if self.field is not None:
            data["field"] = self.field
        if self.kind is not None:
            data["kind"] = self.kind
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Artifact:
        return cls(
            path=str(data.get("path", "")),
            bytes=int(data.get("bytes", 0) or 0),
            field=data.get("field"),
            kind=data.get("kind"),
        )


@dataclass
class ViewComparison:
    index: int
    name: str
    dataset_path: str | None
    images: dict[str, str]
    metrics: dict[str, dict[str, float]]
    elapsed_seconds: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "dataset_path": self.dataset_path,
            "images": self.images,
            "metrics": self.metrics,
            "elapsed_seconds": self.elapsed_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ViewComparison:
        images = {str(key): str(value) for key, value in (data.get("images") or {}).items() if value is not None}
        metrics_raw = data.get("metrics") or {}
        metrics: dict[str, dict[str, float]] = {}
        for variant, variant_metrics in metrics_raw.items():
            metrics[str(variant)] = {str(metric): float(value) for metric, value in (variant_metrics or {}).items()}
        elapsed_raw = data.get("elapsed_seconds") or {}
        elapsed: dict[str, float] = {str(key): float(value) for key, value in elapsed_raw.items()}
        dataset_path = data.get("dataset_path")
        return cls(
            index=int(data.get("index", 0)),
            name=str(data.get("name", "")),
            dataset_path=str(dataset_path) if dataset_path is not None else None,
            images=images,
            metrics=metrics,
            elapsed_seconds=elapsed,
        )


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


@dataclass
class ReportContext:
    profile: str
    profile_version: str
    output_path: str
    level: str = "off"
    started_at: datetime = field(default_factory=_now_utc)
    _start_perf: float = field(default_factory=time.perf_counter, init=False)
    finished_at: datetime | None = None
    _end_perf: float | None = None
    ops: list[OpEvent] = field(default_factory=list)
    artifacts: list[Artifact] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    assets_root: str | None = None
    metric_summary: dict[str, dict[str, float]] = field(default_factory=dict)
    views: list[ViewComparison] = field(default_factory=list)
    view_metrics_csv: str | None = None
    attribute_stats: list[dict[str, Any]] = field(default_factory=list)
    attribute_stats_total: int | None = None
    raw_field_bytes: dict[str, Any] | None = None
    encoding_config_name: str | None = None
    encoding_config_yaml: str | None = None
    base_fields: tuple[str, ...] | None = None
    size_by_field: dict[str, Any] | None = None
    best_of_image_groups: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.level = self.level.lower()
        if self.level not in {"off", "stats", "full"}:
            raise ValueError(f"Invalid report level: {self.level}")
        self._output_root = Path(self.output_path)
        self._assets_root_path: Path | None = None
        if self.base_fields is not None:
            normalized = tuple(str(item).lower() for item in self.base_fields if item)
            self.base_fields = normalized or None

    # ------------------------------------------------------------------
    # Operation timing helpers
    # ------------------------------------------------------------------
    def add_op_event(
        self,
        *,
        op_type: str,
        params: dict[str, Any],
        start_perf: float,
        end_perf: float,
        stats: dict[str, Any] | None = None,
        trace: dict[str, Any] | None = None,
        category: str | None = None,
        cache_hit: bool | None = None,
        input_fields: Iterable[str] | None = None,
        output_fields: Iterable[str] | None = None,
        config_op_index: int | None = None,
        config_transform_index: int | None = None,
        timing_label: str | None = None,
    ) -> None:
        elapsed_ms = max((end_perf - start_perf) * 1000.0, 0.0)
        started_ms = max((start_perf - self._start_perf) * 1000.0, 0.0)
        ended_ms = started_ms + elapsed_ms
        normalized_inputs = tuple(str(field) for field in (input_fields or []))
        normalized_outputs = tuple(str(field) for field in (output_fields or []))
        params_summary = _summarize_params(params)
        trace_payload = copy.deepcopy(trace) if trace is not None else None
        if trace_payload is not None and "params_summary" not in trace_payload:
            trace_payload["params_summary"] = params_summary
        event = OpEvent(
            index=len(self.ops),
            op_type=op_type,
            params=copy.deepcopy(params),
            params_summary=params_summary,
            started_ms=started_ms,
            ended_ms=ended_ms,
            elapsed_ms=elapsed_ms,
            stats=stats,
            category=category,
            cache_hit=cache_hit,
            input_fields=normalized_inputs,
            output_fields=normalized_outputs,
            trace=trace_payload,
            config_op_index=config_op_index,
            config_transform_index=config_transform_index,
            timing_label=timing_label,
        )
        self.ops.append(event)

    def finish(self, *, final_perf: float | None = None) -> None:
        self.finished_at = _now_utc()
        self._end_perf = final_perf if final_perf is not None else time.perf_counter()

    @property
    def total_elapsed_ms(self) -> float:
        if self._end_perf is not None:
            return max((self._end_perf - self._start_perf) * 1000.0, 0.0)
        if self.ops:
            return max(self.ops[-1].ended_ms, 0.0)
        return 0.0

    def top_events(self, limit: int = 3) -> list[OpEvent]:
        return sorted(self.ops, key=lambda event: event.elapsed_ms, reverse=True)[:limit]

    # ------------------------------------------------------------------
    # Level helpers
    # ------------------------------------------------------------------
    @property
    def is_off(self) -> bool:
        return self.level == "off"

    @property
    def allow_basic(self) -> bool:
        return self.level in {"stats", "full"}

    @property
    def allow_full(self) -> bool:
        return self.level == "full"

    # ------------------------------------------------------------------
    # Artifact helpers
    # ------------------------------------------------------------------
    def add_artifact(
        self,
        *,
        path: Path,
        bytes_size: int,
        field: str | None = None,
        kind: str | None = None,
    ) -> None:
        if not self.allow_basic:
            return
        try:
            rel_path = path.relative_to(self._output_root)
        except ValueError:
            rel_path = path
        self.artifacts.append(
            Artifact(
                path=str(rel_path).replace("\\", "/"),
                bytes=bytes_size,
                field=field,
                kind=kind,
            )
        )

    def total_artifact_bytes(self) -> int:
        return sum(artifact.bytes for artifact in self.artifacts)

    def ensure_size_by_field(
        self,
        *,
        container: SceneContainer | None = None,
        artifact_entries: list[tuple[Artifact, int]] | None = None,
    ) -> dict[str, Any] | None:
        if self.size_by_field is not None and container is None:
            return self.size_by_field
        from .size_breakdown import compute_size_by_field

        breakdown = compute_size_by_field(
            self,
            container=container,
            artifact_entries=artifact_entries,
        )
        self.size_by_field = breakdown
        return breakdown

    # ------------------------------------------------------------------
    # Warning helpers
    # ------------------------------------------------------------------
    def add_warning(self, warning: str) -> None:
        if warning not in self.warnings:
            self.warnings.append(warning)

    def extend_warnings(self, warnings: Iterable[str]) -> None:
        for warning in warnings:
            self.add_warning(warning)

    # ------------------------------------------------------------------
    # Evaluation assets helpers
    # ------------------------------------------------------------------
    def set_assets_root(self, path: Path) -> None:
        if not self.allow_basic:
            return
        self.assets_root = str(path)
        self._assets_root_path = path

    def _relativize_path(self, path: Path) -> str:
        if self._assets_root_path is not None:
            try:
                rel = path.relative_to(self._assets_root_path)
                return str(rel).replace("\\", "/")
            except ValueError:
                pass
        try:
            rel = path.relative_to(self._output_root)
            return str(rel).replace("\\", "/")
        except ValueError:
            return str(path)

    def _relativize_optional(self, path: Path | None) -> str | None:
        if path is None:
            return None
        return self._relativize_path(path)

    def add_view_comparison(
        self,
        *,
        index: int,
        name: str,
        dataset_path: Path | None,
        images: dict[str, Path | None],
        metrics: dict[str, dict[str, float]],
        elapsed: dict[str, float] | None = None,
    ) -> None:
        if not self.allow_basic:
            return
        image_map: dict[str, str] = {}
        for variant, path_value in images.items():
            rel = self._relativize_optional(path_value)
            if rel is not None:
                image_map[variant] = rel
        record = ViewComparison(
            index=index,
            name=name,
            dataset_path=str(dataset_path) if dataset_path else None,
            images=image_map,
            metrics=metrics,
            elapsed_seconds=elapsed or {},
        )
        self.views.append(record)

    def update_metric_summary(self, variant: str, metrics: dict[str, float]) -> None:
        if not self.allow_basic:
            return
        self.metric_summary[variant] = metrics

    def set_view_metrics_csv(self, path: Path) -> None:
        if not self.allow_basic:
            return
        self.view_metrics_csv = self._relativize_path(path)

    def set_attribute_stats(self, rows: list[dict[str, Any]], *, total: int | None = None) -> None:
        if not self.allow_basic:
            return
        self.attribute_stats = rows
        self.attribute_stats_total = int(total) if total is not None else None

    def set_raw_field_bytes(self, payload: dict[str, Any] | None) -> None:
        if not self.allow_basic or payload is None:
            return
        self.raw_field_bytes = payload

    def set_encoding_config(self, *, name: str | None, yaml_text: str | None) -> None:
        if not self.allow_basic:
            return
        if name:
            self.encoding_config_name = str(name)
        if yaml_text:
            self.encoding_config_yaml = str(yaml_text)

    def add_best_of_image_group(self, payload: dict[str, Any]) -> None:
        if not self.allow_basic:
            return
        self.best_of_image_groups.append(payload)

    # ------------------------------------------------------------------
    # Presentation helpers
    # ------------------------------------------------------------------
    def format_summary(self, top_k: int = 3) -> str:
        total_ms = self.total_elapsed_ms
        lines: list[str] = [
            f"[ffsplat] profile={self.profile} v{self.profile_version} -> {self.output_path}",
            f"  total_ops={len(self.ops)} total_time={total_ms / 1000.0:.3f}s",
        ]
        top = self.top_events(limit=top_k)
        if top:
            lines.append("  slowest_ops:")
            for event in top:
                lines.append(
                    f"    #{event.index:02d} {event.op_type:<14} {event.elapsed_ms:.2f} ms | params={event.params_summary}"
                )
        if self.allow_basic and self.artifacts:
            total_bytes = self.total_artifact_bytes()
            lines.append(f"  total_artifact_bytes={total_bytes}")
        if self.allow_basic and self.metric_summary:
            lines.append("  metrics_summary:")
            for variant, metrics in self.metric_summary.items():
                parts: list[str] = []
                for key, value in metrics.items():
                    if key == "size_bytes":
                        parts.append(f"size_mb={bytes_to_megabytes(value):.3f}")
                    else:
                        parts.append(f"{key}={value:.3f}")
                formatted = " ".join(parts)
                lines.append(f"    - {variant}: {formatted}")
        if self.warnings:
            lines.append("  warnings:")
            for warning in self.warnings:
                lines.append(f"    - {warning}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        if self.allow_basic and self.size_by_field is None:
            self.ensure_size_by_field()
        from .timings import build_timing_groups

        data: dict[str, Any] = {
            "profile": self.profile,
            "profile_version": self.profile_version,
            "output_path": self.output_path,
            "level": self.level,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "total_elapsed_ms": self.total_elapsed_ms,
            "ops": [event.to_dict() for event in self.ops],
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "warnings": list(self.warnings),
            "assets_root": self.assets_root,
            "metric_summary": self.metric_summary,
            "view_metrics_csv": self.view_metrics_csv,
            "views": [view.to_dict() for view in self.views],
            "attribute_stats": self.attribute_stats,
            "attribute_stats_total": self.attribute_stats_total,
            "timing_groups": build_timing_groups(self),
        }
        if self.base_fields is not None:
            data["base_fields"] = list(self.base_fields)
        if self.size_by_field is not None:
            data["size_by_field"] = self.size_by_field
        if self.raw_field_bytes is not None:
            data["raw_field_bytes"] = self.raw_field_bytes
        if self.best_of_image_groups:
            data["best_of_image_groups"] = self.best_of_image_groups
        if self.encoding_config_name is not None:
            data["encoding_config_name"] = self.encoding_config_name
        if self.encoding_config_yaml is not None:
            data["encoding_config_yaml"] = self.encoding_config_yaml
        return data

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReportContext:
        report = cls(
            profile=str(data.get("profile", "")),
            profile_version=str(data.get("profile_version", "")),
            output_path=str(data.get("output_path", "")),
            level=str(data.get("level", "off")),
        )
        started = _parse_datetime(data.get("started_at"))
        if started is not None:
            report.started_at = started
        finished = _parse_datetime(data.get("finished_at"))
        report.finished_at = finished

        total_elapsed_ms = float(data.get("total_elapsed_ms", 0.0) or 0.0)
        report._start_perf = 0.0
        report._end_perf = total_elapsed_ms / 1000.0

        report.ops = [OpEvent.from_dict(item) for item in data.get("ops", [])]
        report.artifacts = [Artifact.from_dict(item) for item in data.get("artifacts", [])]
        report.warnings = list(dict.fromkeys(data.get("warnings", []) or []))

        assets_root = data.get("assets_root")
        if assets_root:
            report.assets_root = str(assets_root)
            report._assets_root_path = Path(report.assets_root)

        metric_summary_raw = data.get("metric_summary") or {}
        report.metric_summary = {
            str(variant): {str(metric): float(value) for metric, value in metrics.items()}
            for variant, metrics in metric_summary_raw.items()
        }
        view_metrics_csv = data.get("view_metrics_csv")
        report.view_metrics_csv = str(view_metrics_csv) if view_metrics_csv is not None else None
        report.views = [ViewComparison.from_dict(item) for item in data.get("views", [])]
        attribute_rows = data.get("attribute_stats") or []
        if isinstance(attribute_rows, list):
            report.attribute_stats = [
                {
                    "label": str(row.get("label", "")),
                    "depth": int(row.get("depth", 0) or 0),
                    "input": row.get("input") or {},
                    "output": row.get("output") or {},
                }
                for row in attribute_rows
            ]
        total = data.get("attribute_stats_total")
        if isinstance(total, int):
            report.attribute_stats_total = total
        elif isinstance(total, float) and not math.isnan(total):
            report.attribute_stats_total = int(total)
        base_fields = data.get("base_fields")
        if isinstance(base_fields, list):
            report.base_fields = tuple(str(value).lower() for value in base_fields if value)
        size_by_field = data.get("size_by_field")
        if isinstance(size_by_field, dict):
            report.size_by_field = size_by_field
        raw_field_bytes = data.get("raw_field_bytes")
        if isinstance(raw_field_bytes, dict):
            report.raw_field_bytes = raw_field_bytes
        best_of_groups = data.get("best_of_image_groups")
        if isinstance(best_of_groups, list):
            report.best_of_image_groups = [dict(item) for item in best_of_groups if isinstance(item, dict)]
        config_name = data.get("encoding_config_name")
        if isinstance(config_name, str):
            report.encoding_config_name = config_name
        config_yaml = data.get("encoding_config_yaml")
        if isinstance(config_yaml, str):
            report.encoding_config_yaml = config_yaml
        return report


if TYPE_CHECKING:
    from ..storage import SceneContainer
