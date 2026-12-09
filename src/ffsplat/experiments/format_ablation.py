from __future__ import annotations

# Leave-one-out (LOO) modes discussed (targeting SOG-XT):
# - means remap: signed-log vs linear (before quantization)
# - means quant: uint16 vs float32 bit-exact (RGBA/WebP)
# - f_dc quant: u8 vs float32 bit-exact (RGBA/WebP)
# - quaternions quant: q99_u8 vs float32 bit-exact (RGBA/WebP)
# - scales quant: u8 vs float32 bit-exact (RGBA/WebP)
# - opacities quant: u8 vs float32 bit-exact (RGBA/WebP)
# - grid+mask: remove mask by pruning to next-lower square (lossy, affects PLAS)
# - primitive PLAS sort: keep grid, raster order (no PLAS)
# - f_rest clustering: store f_rest directly (no codebook), quantized+WebP
# - centroid quantization: q100_u8 vs float32 bit-exact (RGBA/WebP)
# - label packing: UV packing vs raw uint16 labels (2x u8 bytes)
# - centroid PLAS sort: PLAS vs raster-order codebook grid
# - covariance symmetry: enable vs disable
import csv
import json
import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ..cli.benchmark import (
    BaselineMetrics,
    VariantResult,
    _ProgressTable,
    redirect_process_output_to_file,
    terminal_width,
)
from ..cli.pretty import color_enabled
from ..coding.scene_decoder import decode_gaussians
from ..coding.scene_encoder import EncodingParams, encode_gaussians_to_memory
from ..reports.evaluation import EvaluationConfig, evaluate_gaussians, load_dataset
from ..storage import SceneContainer, write_container_to_path

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StepSpec:
    id: str
    label: str
    template: str


@dataclass(frozen=True, slots=True)
class Manifest:
    base_format: str
    steps: tuple[StepSpec, ...]
    leave_one_out: tuple[StepSpec, ...] = ()


@dataclass(frozen=True, slots=True)
class AblationConfig:
    input_path: Path
    input_format: str
    dataset_path: Path
    output_root: Path
    manifest_path: Path | None
    eval_data_factor: int
    test_every: int
    device: str
    compute_lpips: bool
    compute_dreamsim: bool
    csv_path: Path | None
    quiet: bool = False
    verbose: bool = False


def _timestamp_id() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _default_manifest_path() -> Path:
    from importlib import resources

    with resources.as_file(resources.files("ffsplat.conf.ablation").joinpath("SOG-XT.yaml")) as path:
        return path


def _load_manifest(path: Path | None) -> Manifest:
    manifest_path = _default_manifest_path() if path is None else path
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    base_format = str(payload["base_format"])
    steps_payload = payload.get("steps") or []
    steps: list[StepSpec] = []
    for item in steps_payload:
        steps.append(
            StepSpec(
                id=str(item["id"]),
                label=str(item.get("label") or item["id"]),
                template=str(item["template"]),
            )
        )
    loo_payload = payload.get("leave_one_out") or []
    loo_steps: list[StepSpec] = []
    for item in loo_payload:
        loo_steps.append(
            StepSpec(
                id=str(item["id"]),
                label=str(item.get("label") or item["id"]),
                template=str(item["template"]),
            )
        )
    return Manifest(base_format=base_format, steps=tuple(steps), leave_one_out=tuple(loo_steps))


def _format_template_placeholders(value: Any, *, input_format: str) -> Any:
    match value:
        case str() as text:
            return text.format(input_format=input_format)
        case list() as items:
            return [_format_template_placeholders(item, input_format=input_format) for item in items]
        case dict() as payload:
            return {k: _format_template_placeholders(v, input_format=input_format) for k, v in payload.items()}
        case other:
            return other


def _load_template_yaml(*, template: str, input_format: str) -> dict[str, Any]:
    template_file = template if template.endswith(".yaml") else f"{template}.yaml"
    with resources.as_file(resources.files("ffsplat.conf.ablation.templates").joinpath(template_file)) as path:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Template '{template_file}' must be a YAML mapping at the top-level.")
    return _format_template_placeholders(payload, input_format=input_format)


def _resolve_step_template(step: StepSpec, *, input_format: str) -> dict[str, Any]:
    return _load_template_yaml(template=step.template, input_format=input_format)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_report(run_dir: Path, report: Any) -> None:
    path = run_dir / "report.json"
    if report is None:
        return
    to_dict = getattr(report, "to_dict", None)
    if callable(to_dict):
        _write_json(path, to_dict())
        return
    if isinstance(report, dict):
        _write_json(path, report)


def _write_manifest(run_dir: Path, container: SceneContainer) -> None:
    path = run_dir / "manifest.json"
    entries: list[dict[str, Any]] = []
    for key, entry in sorted(container.manifest_items().items()):
        entries.append({
            "path": key,
            "fingerprint": entry.fingerprint,
            "size_bytes": entry.size_bytes,
        })
    payload: dict[str, Any] = {
        "total_size_bytes": int(container.total_size_bytes()),
        "entries": entries,
    }
    _write_json(path, payload)


def _artifact_group(field: str | None, path: str) -> str:
    if path in {"container_meta.yaml", "compare_format.json"}:
        return "meta"
    if field is None:
        return "misc"
    if field.startswith("means"):
        return "means"
    if field.startswith("opacities"):
        return "opacities"
    if field.startswith("scales"):
        return "scales"
    if field.startswith("quaternions"):
        return "quaternions"
    if field.startswith("f_rest_labels"):
        return "f_rest_labels"
    if field.startswith("f_rest_centroids"):
        return "f_rest_centroids"
    if field.startswith("f_dc"):
        return "f_dc"
    if field == "sh":
        return "sh"
    return field


def _raw_bytes_for_artifact(path: Path) -> int:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        return int(array.nbytes)
    if suffix in {".png", ".webp", ".jpeg", ".avif", ".jxl"}:
        from PIL import Image

        with Image.open(path) as img:
            arr = np.array(img)
        return int(arr.nbytes)
    return 0


def _summarize_artifacts(*, container_dir: Path, report: Any) -> tuple[dict[str, int], dict[str, int]]:
    encoded_by_group: dict[str, int] = {}
    raw_by_group: dict[str, int] = {}
    for artifact in getattr(report, "artifacts", []):
        group = _artifact_group(getattr(artifact, "field", None), getattr(artifact, "path", ""))
        encoded_by_group[group] = encoded_by_group.get(group, 0) + int(getattr(artifact, "bytes", 0))
        raw_path = container_dir / artifact.path
        raw_by_group[group] = raw_by_group.get(group, 0) + _raw_bytes_for_artifact(raw_path)

    # Some formats split SH into multiple fields (e.g. f_dc + f_rest, or codebook
    # labels + centroids). For ablation plots/tables we still want a stable
    # `*_sh_bytes` column that reflects the total SH payload size.
    sh_parts = ("f_dc", "f_rest", "f_rest_labels", "f_rest_centroids")
    if "sh" not in encoded_by_group:
        encoded_by_group["sh"] = sum(encoded_by_group.get(part, 0) for part in sh_parts)
    if "sh" not in raw_by_group:
        raw_by_group["sh"] = sum(raw_by_group.get(part, 0) for part in sh_parts)
    return encoded_by_group, raw_by_group


def run_format_ablation(cfg: AblationConfig) -> None:
    cfg.output_root.mkdir(parents=True, exist_ok=True)
    run_id = _timestamp_id()
    run_dir = cfg.output_root / f"run_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest(cfg.manifest_path)
    csv_path = cfg.csv_path or (run_dir / "ablation.csv")

    console_out = sys.stdout
    redirect_cm = None
    if not cfg.quiet and sys.stdout.isatty():
        redirect_cm = redirect_process_output_to_file(destination=run_dir / "console_output.log")
        console_out, _ = redirect_cm.__enter__()
    use_color = color_enabled(console_out) and not cfg.quiet

    try:
        if not cfg.quiet:
            print(f"Run directory: {run_dir}", file=console_out, flush=True)

        LOGGER.info("[ffsplat] Loading baseline scene: %s", cfg.input_path)
        baseline_gaussians = decode_gaussians(
            cfg.input_path,
            cfg.input_format,
            verbose=cfg.verbose,
        ).to(cfg.device)

        dataset = load_dataset(
            cfg.dataset_path, quiet=cfg.quiet, factor=cfg.eval_data_factor, test_every=cfg.test_every
        )
        eval_cfg = EvaluationConfig(
            device=cfg.device,
            compute_lpips=cfg.compute_lpips,
            compute_dreamsim=cfg.compute_dreamsim,
            save_images=False,
            quiet=cfg.quiet,
        )

        enabled_metrics = ["psnr", "ssim"]
        if cfg.compute_lpips:
            enabled_metrics.append("lpips")
        if cfg.compute_dreamsim:
            enabled_metrics.append("dreamsim")

        LOGGER.info("[ffsplat] Evaluating baseline (uncompressed)")
        baseline_eval_start = time.perf_counter()
        baseline_run = evaluate_gaussians(
            gaussians=baseline_gaussians,
            dataset=dataset,
            config=eval_cfg,
        )
        baseline_eval_seconds = time.perf_counter() - baseline_eval_start
        baseline_metrics: dict[str, float | None] = {
            metric: baseline_run.mean_metrics.get(metric) for metric in enabled_metrics
        }
        baseline_size = int(cfg.input_path.stat().st_size)

        baseline = BaselineMetrics(
            size_bytes=baseline_size,
            metrics={k: float(v) for k, v in baseline_metrics.items() if v is not None},
            eval_seconds=float(baseline_eval_seconds),
        )
        delta_reference = baseline.metrics
        loo_reference: BaselineMetrics | None = None

        ladder_steps = list(manifest.steps)
        loo_steps = list(manifest.leave_one_out)
        all_steps: list[tuple[str, StepSpec]] = [("ladder", step) for step in ladder_steps] + [
            ("loo", step) for step in loo_steps
        ]

        progress: _ProgressTable | None = None
        table_width: int | None = None
        if not cfg.quiet:
            progress = _ProgressTable(
                formats=[step.id for _, step in all_steps],
                metrics=enabled_metrics,
                total=len(all_steps),
                color=use_color,
            )
            table_width = terminal_width(console_out)
            progress.print_header(out=console_out, width=table_width)
            print(
                progress.format_baseline_row(
                    baseline=baseline,
                    enabled_metrics=enabled_metrics,
                    baseline_name="3DGS-INRIA.ply",
                    terminal_width=table_width,
                ),
                file=console_out,
                flush=True,
            )

        rows: list[dict[str, Any]] = []
        rows.append({
            "variant": "baseline",
            "variant_label": "3DGS-INRIA.ply",
            "step_id": "",
            "ablation_kind": "baseline",
            "size_bytes": baseline_size,
            "psnr": baseline_metrics.get("psnr"),
            "ssim": baseline_metrics.get("ssim"),
            "lpips": baseline_metrics.get("lpips"),
        })

        for idx, (kind, step) in enumerate(all_steps, start=1):
            variant_name = f"{idx:02d}_{kind}_{step.id}"
            variant_dir = run_dir / "variants" / variant_name
            variant_dir.mkdir(parents=True, exist_ok=True)
            container_dir = variant_dir / "container"

            template = _resolve_step_template(step, input_format=cfg.input_format)
            (variant_dir / "encoding.yaml").write_text(yaml.safe_dump(template, sort_keys=False), encoding="utf-8")
            encoding_params = EncodingParams(
                profile=str(template["profile"]),
                profile_version=str(template["profile_version"]),
                scene=dict(template["scene"]),
                ops=list(template["ops"]),
            )

            LOGGER.info("[ffsplat] Encoding step=%s (%s)", step.id, step.label)
            start = time.perf_counter()
            encoded_scene = encode_gaussians_to_memory(
                gaussians=baseline_gaussians,
                encoding_params=encoding_params,
                verbose=cfg.verbose,
                report="stats",
                report_output_path=container_dir,
            )
            encode_seconds = time.perf_counter() - start

            write_container_to_path(encoded_scene.container, container_dir)
            _write_report(variant_dir, encoded_scene.report)
            _write_manifest(variant_dir, encoded_scene.container)

            decode_start = time.perf_counter()
            compressed_gaussians = decode_gaussians(
                encoded_scene.container,
                "smurfx",
                verbose=cfg.verbose,
            ).to(cfg.device)
            decode_seconds = time.perf_counter() - decode_start

            LOGGER.info("[ffsplat] Evaluating step=%s", step.id)
            eval_start = time.perf_counter()
            run = evaluate_gaussians(
                gaussians=compressed_gaussians,
                dataset=dataset,
                config=eval_cfg,
            )
            eval_seconds = time.perf_counter() - eval_start

            metrics: dict[str, float | None] = {metric: run.mean_metrics.get(metric) for metric in enabled_metrics}
            size_bytes = int(encoded_scene.container.total_size_bytes())
            encoded_by_group, raw_by_group = _summarize_artifacts(
                container_dir=container_dir, report=encoded_scene.report
            )

            row: dict[str, Any] = {
                "variant": variant_name,
                "variant_label": step.label,
                "step_id": step.id,
                "ablation_kind": kind,
                "encode_seconds": float(encode_seconds),
                "decode_seconds": float(decode_seconds),
                "eval_seconds": float(eval_seconds),
                "size_bytes": size_bytes,
                "psnr": metrics.get("psnr"),
                "ssim": metrics.get("ssim"),
                "lpips": metrics.get("lpips"),
            }
            for group, bytes_value in sorted(encoded_by_group.items()):
                row[f"encoded_{group}_bytes"] = int(bytes_value)
            for group, bytes_value in sorted(raw_by_group.items()):
                row[f"raw_{group}_bytes"] = int(bytes_value)
            rows.append(row)

            if progress is not None:
                table_baseline = baseline
                table_delta_reference = delta_reference
                if kind == "loo" and loo_reference is not None:
                    table_baseline = loo_reference
                    table_delta_reference = loo_reference.metrics
                result = VariantResult(
                    format_name=step.id,
                    output_dir=variant_dir,
                    size_bytes=size_bytes,
                    metrics={k: float(v) for k, v in metrics.items() if v is not None},
                    success=True,
                    conversion_seconds=float(encode_seconds),
                    decode_seconds=float(decode_seconds),
                    eval_seconds=float(eval_seconds),
                )
                print(
                    progress.format_result_row(
                        index=f"{idx}/{len(all_steps)}",
                        result=result,
                        baseline=table_baseline,
                        delta_reference=table_delta_reference,
                        enabled_metrics=enabled_metrics,
                        terminal_width=table_width,
                    ),
                    file=console_out,
                    flush=True,
                )

            if kind == "ladder" and step.id == manifest.base_format:
                loo_reference = BaselineMetrics(
                    size_bytes=size_bytes,
                    metrics={k: float(v) for k, v in metrics.items() if v is not None},
                    eval_seconds=float(eval_seconds),
                )
                if progress is not None and not cfg.quiet:
                    print(
                        f"LOO reference set to '{manifest.base_format}'.",
                        file=console_out,
                        flush=True,
                    )

        LOGGER.info("[ffsplat] Writing CSV: %s", csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: list[str] = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        LOGGER.info("[ffsplat] Done: %s", csv_path)
    finally:
        if redirect_cm is not None:
            redirect_cm.__exit__(None, None, None)
