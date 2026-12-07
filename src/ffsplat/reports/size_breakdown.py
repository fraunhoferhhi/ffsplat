from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from ..storage import SceneContainer
from .context import Artifact, ReportContext

DEFAULT_BASE_FIELDS = ("means", "covariances", "quaternions", "scales", "opacities", "sh")
_META_FILENAMES = {"container_meta.yaml"}
_ACTIVE_MASK_TOKENS = ("active_mask", "activemask")
_SINGLE_INPUT_PARENT_OPS = {
    "flatten",
    "permute",
    "reshape",
    "to_dtype",
    "to_uv_grid",
    "pack_f32_as_rgba",
    "tile_feature_grid",
}


def collect_artifact_entries(
    report: ReportContext,
    container: SceneContainer | None,
) -> list[tuple[Artifact, int]]:
    size_cache: dict[str, int | None] = {}
    entries: list[tuple[Artifact, int]] = []
    for artifact in report.artifacts:
        size = artifact.bytes
        if container is not None:
            key = artifact.path
            if key not in size_cache:
                try:
                    size_cache[key] = container.size_bytes(key)
                except (KeyError, ValueError):
                    size_cache[key] = None
            cached = size_cache[key]
            if cached is not None:
                size = cached
        entries.append((artifact, int(size)))
    return entries


def compute_size_by_field(
    report: ReportContext,
    *,
    container: SceneContainer | None = None,
    artifact_entries: list[tuple[Artifact, int]] | None = None,
) -> dict[str, Any] | None:
    if not report.artifacts:
        return None

    entries = artifact_entries or collect_artifact_entries(report, container)
    base_fields = _resolve_base_fields(report)
    filtered_fields = [field for field in base_fields if field not in {"quaternions", "scales"}]
    base_field_set = set(filtered_fields)
    if "covariances" not in base_field_set:
        filtered_fields.append("covariances")
        base_field_set.add("covariances")
    base_fields = filtered_fields
    parent_of, residual_to_base = _build_lineage(report)
    totals: dict[str, int] = dict.fromkeys(base_fields, 0)
    members: dict[str, list[tuple[str, int]]] = {field: [] for field in base_fields}
    total_bytes = 0
    sh_dc_rest: dict[str, int] = defaultdict(int)
    sh_bands: dict[str, int] = defaultdict(int)
    cov_quat_scale: dict[str, int] = defaultdict(int)
    cov_parts: dict[str, int] = defaultdict(int)
    misc_entries: list[tuple[str, int]] = []
    misc_details: list[dict[str, Any]] = []

    raw_fields = _normalize_raw_fields(report.raw_field_bytes)

    for artifact, size in entries:
        if size <= 0:
            continue
        if _is_metadata_artifact(artifact):
            _record_misc_entry(
                artifact=artifact,
                size=size,
                misc_entries=misc_entries,
                misc_details=misc_details,
            )
            total_bytes += size
            continue
        base_field = _resolve_base_field(
            artifact.field,
            parent_map=parent_of,
            residual_map=residual_to_base,
            base_fields=base_field_set,
        )
        bucket, cov_mode, cov_key = _coerce_bucket(base_field, artifact.field)
        if bucket is None:
            _record_misc_entry(
                artifact=artifact,
                size=size,
                misc_entries=misc_entries,
                misc_details=misc_details,
            )
            total_bytes += size
            continue
        if bucket not in base_field_set:
            base_fields.append(bucket)
            base_field_set.add(bucket)
            totals[bucket] = 0
            members[bucket] = []
        totals[bucket] += size
        members[bucket].append((artifact.path, size))
        total_bytes += size
        if bucket == "sh":
            mode, sh_bucket = _classify_sh_bucket(artifact.field)
            if mode == "dc_rest" and sh_bucket is not None:
                sh_dc_rest[sh_bucket] += size
            elif mode == "bands" and sh_bucket is not None:
                sh_bands[sh_bucket] += size
        elif bucket == "covariances" and cov_mode and cov_key:
            if cov_mode == "quat_scale":
                cov_quat_scale[cov_key] += size
            elif cov_mode == "cov_parts":
                cov_parts[cov_key] += size

    sh_mode = _determine_sh_mode(sh_bands, sh_dc_rest)
    sh_values = _materialize_sh_values(sh_mode, sh_bands, sh_dc_rest)
    cov_modes_payload: list[dict[str, Any]] = []
    if cov_parts:
        cov_modes_payload.append({
            "mode": "cov_parts",
            "values": {key: value for key, value in sorted(cov_parts.items()) if value > 0},
        })
    if cov_quat_scale:
        cov_modes_payload.append({
            "mode": "quat_scale",
            "values": {key: value for key, value in sorted(cov_quat_scale.items()) if value > 0},
        })
    if len(cov_modes_payload) > 1:
        report.add_warning(
            "Covariance bucket includes both quaternion/scale inputs and covariance_* artifacts;"
            " verify the pipeline configuration."
        )

    fields_payload: list[dict[str, Any]] = []
    denominator = float(total_bytes) if total_bytes > 0 else 0.0
    for field in base_fields:
        field_total = totals.get(field, 0)
        percent = (field_total / denominator) if denominator > 0 else 0.0
        file_entries = [
            {"path": path, "bytes": bytes_value}
            for path, bytes_value in sorted(members[field], key=lambda item: item[1], reverse=True)
        ]
        payload: dict[str, Any] = {
            "name": field,
            "bytes": field_total,
            "percent": percent,
            "files": file_entries,
        }
        raw_entry = raw_fields.get(field)
        if raw_entry:
            payload["raw_bytes"] = raw_entry.get("raw_bytes")
            if raw_entry.get("modes"):
                payload["raw_modes"] = raw_entry["modes"]
        sub_payloads: list[dict[str, Any]] = []
        if field == "sh" and sh_mode is not None and sh_values:
            sub_payloads.append({"mode": sh_mode, "values": sh_values})
        elif field == "covariances" and cov_modes_payload:
            sub_payloads.extend(cov_modes_payload)
        if sub_payloads:
            payload["sub_buckets"] = sub_payloads
        fields_payload.append(payload)

    if misc_entries:
        misc_total = sum(size for _, size in misc_entries)
        misc_percent = (misc_total / denominator) if denominator > 0 else 0.0
        payload = {
            "name": "misc",
            "bytes": misc_total,
            "percent": misc_percent,
            "files": [
                {"path": path, "bytes": size}
                for path, size in sorted(misc_entries, key=lambda item: item[1], reverse=True)
            ],
            "detail_files": misc_details,
        }
        fields_payload.append(payload)

    return {
        "total_bytes": total_bytes,
        "fields": fields_payload,
    }


def _resolve_base_fields(report: ReportContext) -> list[str]:
    candidates = list(report.base_fields or [])
    normalized: list[str] = []
    seen: set[str] = set()
    for name in [*candidates, *DEFAULT_BASE_FIELDS]:
        if not name:
            continue
        lower = name.lower()
        if lower in seen:
            continue
        seen.add(lower)
        normalized.append(lower)
    return normalized


def _is_metadata_artifact(artifact: Artifact) -> bool:
    if artifact.kind and artifact.kind.lower() == "meta":
        return True
    normalized = artifact.path.lower()
    return normalized in _META_FILENAMES


def _is_active_mask_artifact(artifact: Artifact) -> bool:
    field = (artifact.field or "").lower()
    path = artifact.path.lower()
    return any(token in field or token in path for token in _ACTIVE_MASK_TOKENS)


def _record_misc_entry(
    *,
    artifact: Artifact,
    size: int,
    misc_entries: list[tuple[str, int]],
    misc_details: list[dict[str, Any]],
) -> None:
    misc_entries.append((artifact.path, size))
    tags: list[str] = []
    if _is_metadata_artifact(artifact):
        tags.append("meta")
    if _is_active_mask_artifact(artifact):
        tags.append("active mask")
    misc_details.append({
        "path": artifact.path,
        "bytes": size,
        "tags": tags,
    })


def _parse_params_summary(summary: str | None) -> dict[str, Any]:
    if not summary:
        return {}
    try:
        parsed = json.loads(summary)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _build_lineage(report: ReportContext) -> tuple[dict[str, str], dict[str, str]]:
    parent_of: dict[str, str] = {}
    residual_to_base: dict[str, str] = {}
    for event in report.ops:
        op_type = (event.op_type or "").lower()
        outputs = [name for name in event.output_fields if name]
        if not outputs:
            continue
        inputs = [name for name in event.input_fields if name]
        params = _parse_params_summary(event.params_summary)
        if op_type == "split" or op_type == "split_bytes":
            _assign_parent(outputs, inputs[:1], parent_of)
        elif op_type == "codebook_quantize":
            _assign_parent(outputs, inputs[:1], parent_of)
            residual_field = params.get("residual_field")
            accumulate_field = params.get("accumulate_to_field")
            if isinstance(residual_field, str) and isinstance(accumulate_field, str):
                residual_to_base[residual_field] = accumulate_field
        elif op_type == "reindex":
            src_field = params.get("src_field")
            if isinstance(src_field, str):
                for child in outputs:
                    if child != src_field:
                        parent_of.setdefault(child, src_field)
        elif op_type in _SINGLE_INPUT_PARENT_OPS or op_type == "cluster":
            _assign_parent(outputs, inputs[:1], parent_of)
    return parent_of, residual_to_base


def _coerce_bucket(
    base_field: str | None,
    artifact_field: str | None,
) -> tuple[str | None, str | None, str | None]:
    lowered_artifact = (artifact_field or "").lower()
    if base_field is None:
        if lowered_artifact.startswith("covariances_"):
            suffix = lowered_artifact.split("_", 1)[1]
            return ("covariances", "cov_parts", suffix)
        if lowered_artifact == "covariances":
            return ("covariances", None, None)
        return (None, None, None)

    lowered = base_field.lower()
    if lowered in {"quaternions", "scales"}:
        return ("covariances", "quat_scale", lowered)
    if lowered == "covariances":
        if lowered_artifact in {"quaternions", "scales"}:
            return ("covariances", "quat_scale", lowered_artifact)
        if lowered_artifact.startswith("covariances_"):
            suffix = lowered_artifact.split("_", 1)[1]
            return ("covariances", "cov_parts", suffix)
        return ("covariances", None, None)
    if lowered_artifact.startswith("covariances_"):
        suffix = lowered_artifact.split("_", 1)[1]
        return ("covariances", "cov_parts", suffix)
    return (lowered, None, None)


def _assign_parent(children: list[str], parents: list[str], parent_of: dict[str, str]) -> None:
    parent = parents[0] if parents else None
    if not parent:
        return
    for child in children:
        if not child or child == parent:
            continue
        parent_of.setdefault(child, parent)


def _resolve_base_field(
    field_name: str | None,
    *,
    parent_map: dict[str, str],
    residual_map: dict[str, str],
    base_fields: set[str],
) -> str | None:
    if not field_name:
        return None
    current = field_name
    visited: set[str] = set()
    while current:
        lowered = current.lower()
        if lowered in visited:
            return None
        visited.add(lowered)
        if lowered in base_fields:
            return lowered
        fallback = _fallback_base_field(lowered)
        if fallback is not None and fallback in base_fields:
            return fallback
        override = residual_map.get(current)
        if override:
            current = override
            continue
        parent = parent_map.get(current)
        if parent is None:
            break
        current = parent
    return current.lower() if current and current.lower() in base_fields else None


def _fallback_base_field(field_name: str) -> str | None:
    if field_name.startswith("means_bytes"):
        return "means"
    if field_name in {"quaternions", "scales"}:
        return "covariances"
    if field_name in {"opacities"}:
        return "opacities"
    if field_name in {"f_dc", "f_rest_labels", "f_rest_centroids"}:
        return "sh"
    if field_name.startswith("covariances_"):
        return "covariances"
    return None


def _classify_sh_bucket(field_name: str | None) -> tuple[str | None, str | None]:
    if not field_name:
        return (None, None)
    lowered = field_name.lower()
    if lowered.startswith("f_dc"):
        return ("dc_rest", "dc")
    if lowered.startswith("f_rest"):
        return ("dc_rest", "rest")
    band_match = re.match(r"sh[_-]?([0-3])", lowered)
    if band_match:
        return ("bands", band_match.group(1))
    derived_match = re.match(r"sh([0-3])[a-z_]", lowered)
    if derived_match:
        return ("bands", derived_match.group(1))
    return (None, None)


def _determine_sh_mode(
    band_totals: dict[str, int],
    dc_rest_totals: dict[str, int],
) -> str | None:
    if sum(band_totals.values()):
        return "bands"
    if sum(dc_rest_totals.values()):
        return "dc_rest"
    return None


def _materialize_sh_values(
    mode: str | None,
    band_totals: dict[str, int],
    dc_rest_totals: dict[str, int],
) -> dict[str, int]:
    if mode == "bands":
        return {label: band_totals.get(label, 0) for label in ("0", "1", "2", "3") if band_totals.get(label, 0) > 0}
    if mode == "dc_rest":
        return {label: dc_rest_totals.get(label, 0) for label in ("dc", "rest") if dc_rest_totals.get(label, 0) > 0}
    return {}


def _normalize_raw_fields(raw_payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not isinstance(raw_payload, dict):
        return {}
    fields_raw = raw_payload.get("fields")
    if isinstance(fields_raw, dict):
        items = list(fields_raw.items())
    elif isinstance(fields_raw, list):
        items = [(entry.get("name"), entry) for entry in fields_raw if isinstance(entry, dict)]
    else:
        return {}
    normalized: dict[str, dict[str, Any]] = {}
    for name, entry in items:
        if not name or not isinstance(entry, dict):
            continue
        lowered = str(name).lower()
        raw_bytes = int(entry.get("raw_bytes", 0) or 0)
        modes_payload = entry.get("modes") or {}
        normalized_modes: dict[str, dict[str, int]] = {}
        if isinstance(modes_payload, dict):
            for mode, values in modes_payload.items():
                if not isinstance(values, dict):
                    continue
                cleaned: dict[str, int] = {}
                for key, value in values.items():
                    if isinstance(value, int | float) and value > 0:
                        cleaned[str(key)] = int(value)
                if cleaned:
                    normalized_modes[str(mode)] = cleaned
        normalized[lowered] = {"raw_bytes": raw_bytes, "modes": normalized_modes}
    return normalized


__all__ = [
    "DEFAULT_BASE_FIELDS",
    "collect_artifact_entries",
    "compute_size_by_field",
]
