import os
import shutil
import sys
from argparse import ArgumentParser
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ..coding.scene_decoder import CONTAINER_INPUT_FORMATS, decode_gaussians
from ..coding.scene_encoder import encode_gaussians_to_memory
from ..coding.scene_encoder import encode_gaussians_to_path as _encode_gaussians_to_path
from ..containers import write_container
from ..models.gaussians import Gaussians
from ..reports import (
    EvaluationConfig,
    EvaluationRun,
    ReportContext,
    ViewSample,
    evaluate_gaussians,
    load_dataset,
    render_cli_report,
    render_trace_cli,
    save_diff_image,
    write_html_report,
    write_metrics_csv,
)
from ..reports.attribute_stats import compute_attribute_stats, compute_raw_field_bytes
from ..storage import SceneContainer, ingest_container, tensor_to_bytes
from ..utils.device import default_device
from ..utils.units import bytes_to_megabytes
from .format_discovery import OUTPUT_FORMAT_HELP, check_output_format
from .input_format_infer import resolve_input_format

_REPORT_LEVEL_CHOICES = ("off", "stats", "full")
PLY_FILE = "point_cloud.ply"  # the one file a ply format writes

encode_gaussians_to_path = _encode_gaussians_to_path


@dataclass
class EvaluationPayload:
    runs: list[EvaluationRun]
    assets_root: Path
    metrics_csv: Path | None = None


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Convert between different scene formats",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input file or directory path")
    parser.add_argument(
        "--input-format",
        type=str,
        default=None,
        help="Input format (e.g., 3DGS-INRIA.ply)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path: one file for the .ply formats and SOG-XT (a ZIP, see --folder), a directory for the other formats",
    )
    parser.add_argument(
        "--folder",
        action="store_true",
        help="SOG-XT: write the scene as a folder (planes + meta.json) instead of one ZIP file",
    )
    parser.add_argument("--output-format", type=str, required=True, help=f"Output format: {OUTPUT_FORMAT_HELP}")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help=(
            "Device for decoding and encoding (default: cuda if torch finds a GPU, else cpu); on the CPU only the "
            "ply formats and SOG-lossless encode, the others need a GPU for k-means"
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed of each random step of the encode (PLAS sorts, k-means; default: 0)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )
    parser.add_argument(
        "--report-level",
        choices=_REPORT_LEVEL_CHOICES,
        default="off",
        help=(
            "Report detail level: 'off' skips reporting, 'stats' writes the full HTML/JSON without saving rendered view images, "
            "and 'full' includes rendered view images. Levels 'stats' and 'full' always emit the per-transform trace/narration. "
            "Default: 'off', or 'full' with --report-html, or 'stats' with --report-json or --dataset-path."
        ),
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help=(
            "Write conversion report JSON to the given path (defaults the report level to 'stats' unless "
            "--report-level is specified)."
        ),
    )
    parser.add_argument(
        "--report-html",
        type=Path,
        help=(
            "Directory for the HTML report output (timestamped file plus assets). Defaults the report level to 'full' "
            "unless --report-level is set explicitly."
        ),
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress CLI report output while still writing JSON/HTML assets.",
    )
    parser.add_argument(
        "--dataset-path",
        type=Path,
        help="Optional COLMAP/Blender dataset for evaluation (enables reporting assets).",
    )
    parser.add_argument(
        "--eval-data-factor",
        type=int,
        default=-1,
        help=(
            "COLMAP downsample factor used when --dataset-path is set. "
            "-1 enables auto-resize to max side=1600px; values >1 use images_<factor> (created from images/ if missing)."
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
    parser.add_argument(
        "--no-lpips",
        action="store_true",
        help="Skip LPIPS metric during dataset evaluation.",
    )
    parser.add_argument(
        "--no-dreamsim",
        action="store_true",
        help="Skip DreamSim metric during dataset evaluation.",
    )
    parser.add_argument(
        "--report-assets-dir",
        type=Path,
        help="Directory for report assets (renders, metrics). Defaults next to the output artifact.",
    )
    return parser


def _run(cfg: Any) -> None:
    """Execute conversion using the provided configuration."""

    _validate_input(cfg.input)
    _log_device(cfg.device, cfg.verbose)
    report_level = _resolve_report_level(
        level=cfg.report_level,
        report_json=cfg.report_json,
        dataset_path=cfg.dataset_path,
        report_html=cfg.report_html,
    )
    _ensure_output_directory(cfg.output)

    input_container = _ingest_container_if_needed(cfg.input, cfg.input_format)

    gaussians = _load_input_gaussians(
        input_path=cfg.input,
        input_format=cfg.input_format,
        device=cfg.device,
        verbose=cfg.verbose,
        container=input_container,
    )

    encoded_scene = encode_gaussians_to_memory(
        gaussians=gaussians,
        output_format=cfg.output_format,
        verbose=cfg.verbose,
        report=report_level,
        report_output_path=cfg.output,
        config_name=str(cfg.output_format),
        seed=cfg.seed,
    )
    profile = encoded_scene.decoding_params.profile  # the format's own name, also when --output-format is a path
    _write_output(encoded_scene.container, cfg.output, profile, folder=cfg.folder)
    report = encoded_scene.report
    if report is not None and profile.endswith(".ply"):
        # the decoding template stays in memory (evaluation decodes with it) but is not written
        report.artifacts = [artifact for artifact in report.artifacts if artifact.kind != "meta"]

    if report is not None and cfg.dataset_path is None:
        _collect_attribute_stats_from_output(
            report=report,
            baseline_gaussians=gaussians,
            output_path=cfg.output,
            device=cfg.device,
            verbose=cfg.verbose,
            output_container=encoded_scene.container,
        )

    _maybe_run_dataset_evaluation(
        cfg=cfg,
        gaussians=gaussians,
        report=report,
        input_container=input_container,
        output_container=encoded_scene.container,
    )

    if report is not None:
        report.ensure_size_by_field(container=encoded_scene.container)

    _maybe_write_report_json(report=report, destination=cfg.report_json)
    _maybe_write_report_html(
        report=report,
        destination=cfg.report_html,
        input_path=cfg.input,
        output_path=cfg.output,
        container=encoded_scene.container,
    )
    _emit_cli_report(cfg=cfg, report=report)
    _log_success(cfg.input, cfg.output)


def _written_size_bytes(container: SceneContainer) -> int:
    """Bytes convert writes for an encoded container: a ply format writes only its ply."""
    if PLY_FILE in container.list():
        return container.size_bytes(PLY_FILE)
    return container.total_size_bytes()


def _write_output(container: SceneContainer, destination: Path, output_format: str, *, folder: bool) -> None:
    """A ply format is one file, written at destination; every other format is a container (folder or ZIP)."""
    if output_format.endswith(".ply"):
        destination.write_bytes(tensor_to_bytes(container.get(PLY_FILE, device="cpu")))
    else:
        write_container(container, destination, output_format=output_format, folder=folder)


def _default_assets_root(output_path: Path) -> Path:
    name = output_path.stem if output_path.suffix else output_path.name
    return output_path.parent / f"{name}_report"


def _clear_render_assets(root: Path) -> None:
    if not root.exists():
        return
    for subdir in ("uncompressed", "compressed", "diff", "ground_truth"):
        candidate = root / subdir
        if candidate.exists():
            shutil.rmtree(candidate, ignore_errors=True)
    for pattern in ("compressed_*.png", "uncompressed_*.png", "diff_*.png", "view_*.png", "render_*.png"):
        for path in root.glob(pattern):
            try:
                path.unlink()
            except OSError:
                continue


def _strip_render_assets_from_runs(runs: Iterable[EvaluationRun]) -> list[EvaluationRun]:
    sanitized: list[EvaluationRun] = []
    for run in runs:
        sanitized_samples = [replace(sample, render_path=None) for sample in run.per_view]
        sanitized.append(
            EvaluationRun(
                variant=run.variant,
                per_view=sanitized_samples,
                mean_metrics=dict(run.mean_metrics),
                mean_elapsed_seconds=run.mean_elapsed_seconds,
                assets_dir=None,
            )
        )
    return sanitized


def _mirror_metrics_csv(source: Path | None, destination_root: Path) -> Path | None:
    if source is None or not source.exists():
        return None
    mirrored = destination_root / "view_metrics.csv"
    if source.resolve() != mirrored.resolve():
        mirrored.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, mirrored)
    return mirrored


def _compute_size_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return None
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for filename in files:
            file_path = Path(root) / filename
            try:
                total += file_path.stat().st_size
            except OSError:
                continue
    return total


def _ingest_container_if_needed(input_path: Path, input_format: str) -> SceneContainer | None:
    if input_format not in CONTAINER_INPUT_FORMATS:
        return None
    return ingest_container(input_path)


def _validate_input(path: Path) -> None:
    if path.exists():
        return
    print(f"Error: Input path not found: {path}", file=sys.stderr)
    sys.exit(1)


def _log_device(device: str, verbose: bool) -> None:
    if verbose:
        print(f"Using device: {device}")


def _resolve_report_level(
    *,
    level: str,
    report_json: Path | None,
    dataset_path: Path | None,
    report_html: Path | None,
) -> str:
    normalized = level
    if report_html is not None:
        if normalized == "off":
            return "full"
        return normalized
    if normalized == "off" and any(item is not None for item in (report_json, dataset_path)):
        normalized = "stats"
    return normalized


def _ensure_output_directory(output_path: Path) -> None:
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        print(f"Error: Cannot create output directory: {output_path.parent}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Error creating output directory: {exc}", file=sys.stderr)
        sys.exit(1)


def _load_input_gaussians(
    *,
    input_path: Path,
    input_format: str,
    device: str,
    verbose: bool,
    container: SceneContainer | None,
) -> Gaussians:
    decode_source: Path | SceneContainer = container if container is not None else input_path
    gaussians = decode_gaussians(
        path=decode_source,
        input_format=input_format,
        verbose=verbose,
    ).to(device)
    return gaussians


def _maybe_run_dataset_evaluation(
    *,
    cfg: Any,
    gaussians: Gaussians,
    report: ReportContext | None,
    input_container: SceneContainer | None,
    output_container: SceneContainer | None,
    precomputed: EvaluationPayload | None = None,
) -> EvaluationPayload | None:
    if cfg.dataset_path is None:
        return None

    assets_root = cfg.report_assets_dir or _default_assets_root(cfg.output)

    if precomputed is None:
        payload = _run_dataset_evaluation(
            dataset_path=cfg.dataset_path,
            eval_data_factor=cfg.eval_data_factor,
            test_every=cfg.test_every,
            report=report,
            baseline_gaussians=gaussians,
            input_path=cfg.input,
            output_path=cfg.output,
            device=cfg.device,
            verbose=cfg.verbose,
            assets_root=assets_root,
            compute_lpips=not cfg.no_lpips,
            compute_dreamsim=not cfg.no_dreamsim,
            baseline_container=input_container,
            output_container=output_container,
            quiet=cfg.quiet,
        )
    else:
        payload = _reuse_dataset_evaluation(
            payload=precomputed,
            report=report,
            target_assets_root=assets_root,
            input_path=cfg.input,
            output_path=cfg.output,
            baseline_container=input_container,
            output_container=output_container,
        )

    if payload is not None and payload.runs and report is not None:
        metrics_csv = payload.metrics_csv
        if metrics_csv is None:
            metrics_csv = payload.assets_root / "view_metrics.csv"
            write_metrics_csv(metrics_csv, payload.runs)
            payload.metrics_csv = metrics_csv
        report.set_view_metrics_csv(metrics_csv)

    if report is not None and not report.attribute_stats:
        _collect_attribute_stats_from_output(
            report=report,
            baseline_gaussians=gaussians,
            output_path=cfg.output,
            device=cfg.device,
            verbose=cfg.verbose,
            output_container=output_container,
        )

    return payload


def _maybe_write_report_json(*, report: ReportContext | None, destination: Path | None) -> None:
    if destination is None or report is None or report.is_off:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report.to_json(), encoding="utf-8")


def _maybe_write_report_html(
    *,
    report: ReportContext | None,
    destination: Path | None,
    input_path: Path | None,
    output_path: Path | None,
    container: SceneContainer,
) -> None:
    if destination is None or report is None or report.is_off:
        return
    report_dir = destination
    description: str | None
    if destination.suffix.lower() == ".html":
        description = destination.stem
        report_dir = destination.parent if destination.parent != destination else Path(".")
    else:
        description = None
    if not description:
        description = report.profile
    write_html_report(
        report=report,
        destination=report_dir,
        input_path=input_path,
        output_path=output_path,
        description=description,
        container=container,
    )


def _emit_cli_report(*, cfg: Any, report: ReportContext | None) -> None:
    if report is None:
        return
    show_cli_report = not cfg.quiet and not report.is_off
    trace_text = render_trace_cli(report) if cfg.verbose else ""
    if show_cli_report:
        summary = render_cli_report(
            report,
            input_path=cfg.input,
            output_path=cfg.output,
        )
        if trace_text:
            summary = f"{summary}\n\n{trace_text}"
        print(summary)
    elif cfg.verbose:
        print(report.format_summary())
        if trace_text:
            print()
            print(trace_text)


def _log_success(input_path: Path, output_path: Path) -> None:
    bytes_written = _compute_size_bytes(output_path)
    if bytes_written is None:
        print(f"Successfully converted {input_path} to {output_path}")
        return
    print(f"Successfully converted {input_path} to {output_path} ({bytes_to_megabytes(bytes_written):.2f} MB)")


def _collect_view_images(
    *,
    include_images: bool,
    baseline_variant: str,
    compressed_variant: str,
    base_sample: ViewSample,
    comp_sample: ViewSample,
    diff_dir: Path | None,
    ground_truth_dir: Path | None,
) -> dict[str, Path | None]:
    if not include_images:
        return {}

    images: dict[str, Path | None] = {}

    if base_sample.render_path:
        images[baseline_variant] = base_sample.render_path
    if comp_sample.render_path:
        images[compressed_variant] = comp_sample.render_path

    if diff_dir is not None and base_sample.render_path is not None and comp_sample.render_path is not None:
        diff_path = diff_dir / f"diff_{base_sample.index:04d}.png"
        save_diff_image(base_sample.render_path, comp_sample.render_path, diff_path)
        images["diff"] = diff_path

    if ground_truth_dir is not None:
        dataset_source = base_sample.dataset_path or comp_sample.dataset_path
        if dataset_source and dataset_source.exists():
            destination = ground_truth_dir / dataset_source.name
            if not destination.exists():
                shutil.copy2(dataset_source, destination)
            images["ground_truth"] = destination

    return images


def _load_compressed_gaussians(
    *,
    output_path: Path,
    verbose: bool,
    device: str,
) -> tuple[Gaussians | None, str | None]:
    try:
        container = ingest_container(output_path)
    except Exception as exc:  # pragma: no cover - defensive
        return None, f"Failed to ingest output container at {output_path}: {exc}"

    try:
        gaussians = decode_gaussians(
            path=container,
            input_format="smurfx",
            verbose=verbose,
        ).to(device)
    except Exception as exc:  # pragma: no cover - defensive
        return None, str(exc)
    return gaussians, None


def _resolve_output_gaussians(
    *,
    output_path: Path,
    verbose: bool,
    device: str,
    output_container: SceneContainer | None,
) -> tuple[Gaussians | None, str | None]:
    if output_container is not None:
        try:
            decoded = decode_gaussians(
                path=output_container,
                input_format="smurfx",
                verbose=verbose,
            ).to(device)
        except Exception as exc:  # pragma: no cover - defensive
            return None, str(exc)
        return decoded, None
    return _load_compressed_gaussians(
        output_path=output_path,
        verbose=verbose,
        device=device,
    )


def _record_attribute_stats(
    *,
    report: ReportContext | None,
    baseline_gaussians: Gaussians,
    compressed_gaussians: Gaussians,
) -> None:
    if report is None or report.is_off:
        return
    try:
        rows = compute_attribute_stats(baseline_gaussians, compressed_gaussians)
        raw_bytes = compute_raw_field_bytes(baseline_gaussians)
    except Exception as exc:  # pragma: no cover - defensive
        report.add_warning(f"Failed to compute attribute statistics: {exc}")
        return
    total = getattr(baseline_gaussians, "num_gaussians", None)
    if total is None:
        total = int(baseline_gaussians.means.data.shape[0])
    report.set_attribute_stats(rows, total=int(total))
    if raw_bytes:
        report.set_raw_field_bytes(raw_bytes)


def _collect_attribute_stats_from_output(
    *,
    report: ReportContext | None,
    baseline_gaussians: Gaussians,
    output_path: Path,
    device: str,
    verbose: bool,
    output_container: SceneContainer | None,
) -> None:
    if report is None or report.is_off:
        return
    try:
        compressed_gaussians, decode_error = _resolve_output_gaussians(
            output_path=output_path,
            verbose=verbose,
            device=device,
            output_container=output_container,
        )
    except Exception as exc:  # pragma: no cover - defensive
        report.add_warning(f"Failed to decode output for attribute statistics: {exc}")
        return
    if compressed_gaussians is None:
        if decode_error:
            report.add_warning(f"Failed to decode output for attribute statistics: {decode_error}")
        return
    _record_attribute_stats(
        report=report,
        baseline_gaussians=baseline_gaussians,
        compressed_gaussians=compressed_gaussians,
    )


def _attach_view_comparisons(
    *,
    report: ReportContext | None,
    baseline: EvaluationRun,
    compressed: EvaluationRun,
    assets_root: Path,
) -> None:
    if report is None or report.is_off:
        return
    include_images = report.level == "full"
    diff_dir = assets_root / "diff" if include_images else None
    ground_truth_dir = assets_root / "ground_truth" if include_images else None
    if diff_dir is not None:
        diff_dir.mkdir(parents=True, exist_ok=True)
    if ground_truth_dir is not None:
        ground_truth_dir.mkdir(parents=True, exist_ok=True)
    for base_sample, comp_sample in zip(baseline.per_view, compressed.per_view, strict=False):
        metrics = {
            baseline.variant: base_sample.metrics,
            compressed.variant: comp_sample.metrics,
        }
        elapsed = {
            baseline.variant: base_sample.elapsed_seconds,
            compressed.variant: comp_sample.elapsed_seconds,
        }
        images = _collect_view_images(
            include_images=include_images,
            baseline_variant=baseline.variant,
            compressed_variant=compressed.variant,
            base_sample=base_sample,
            comp_sample=comp_sample,
            diff_dir=diff_dir,
            ground_truth_dir=ground_truth_dir,
        )
        report.add_view_comparison(
            index=base_sample.index,
            name=base_sample.name,
            dataset_path=base_sample.dataset_path or comp_sample.dataset_path,
            images=images,
            metrics=metrics,
            elapsed=elapsed,
        )


def _run_dataset_evaluation(
    *,
    dataset_path: Path,
    eval_data_factor: int,
    test_every: int,
    report: ReportContext | None,
    baseline_gaussians: Gaussians,
    input_path: Path,
    output_path: Path,
    device: str,
    verbose: bool,
    assets_root: Path,
    compute_lpips: bool,
    compute_dreamsim: bool,
    baseline_container: SceneContainer | None,
    output_container: SceneContainer | None,
    quiet: bool,
) -> EvaluationPayload:
    dataset = load_dataset(dataset_path, quiet=quiet, factor=eval_data_factor, test_every=test_every)
    save_renders = report is not None and report.level == "full"

    assets_root.mkdir(parents=True, exist_ok=True)
    if not save_renders:
        _clear_render_assets(assets_root)

    if report is not None:
        report.set_assets_root(assets_root)

    baseline_config = EvaluationConfig(
        device=device,
        compute_lpips=compute_lpips,
        compute_dreamsim=compute_dreamsim,
        save_images=save_renders,
        image_dir=(assets_root / "uncompressed") if save_renders else None,
        image_name_prefix="uncompressed_",
        image_layout="render",
        quiet=quiet,
    )
    baseline_run = evaluate_gaussians(
        gaussians=baseline_gaussians,
        dataset=dataset,
        config=baseline_config,
    )
    runs: list[EvaluationRun] = [baseline_run]

    compressed_gaussians, decode_error = _resolve_output_gaussians(
        output_path=output_path,
        verbose=verbose,
        device=device,
        output_container=output_container,
    )
    if decode_error and report is not None:
        report.add_warning(f"Failed to decode output for evaluation: {decode_error}")

    if compressed_gaussians is not None:
        compressed_config = EvaluationConfig(
            device=device,
            compute_lpips=compute_lpips,
            compute_dreamsim=compute_dreamsim,
            save_images=save_renders,
            image_dir=(assets_root / "compressed") if save_renders else None,
            image_name_prefix="compressed_",
            image_layout="render",
            quiet=quiet,
        )
        compressed_run = evaluate_gaussians(
            gaussians=compressed_gaussians,
            dataset=dataset,
            config=compressed_config,
        )
        runs.append(compressed_run)
        _record_attribute_stats(
            report=report,
            baseline_gaussians=baseline_gaussians,
            compressed_gaussians=compressed_gaussians,
        )
    elif report is not None:
        report.add_warning("Output format unsupported for compressed evaluation; only uncompressed metrics recorded.")

    _populate_report_from_runs(
        report=report,
        runs=runs,
        assets_root=assets_root,
        input_path=input_path,
        output_path=output_path,
        baseline_container=baseline_container,
        output_container=output_container,
    )

    metrics_csv = assets_root / "view_metrics.csv"
    write_metrics_csv(metrics_csv, runs)

    return EvaluationPayload(runs=runs, assets_root=assets_root, metrics_csv=metrics_csv)


def _reuse_dataset_evaluation(
    *,
    payload: EvaluationPayload,
    report: ReportContext | None,
    target_assets_root: Path,
    input_path: Path,
    output_path: Path,
    baseline_container: SceneContainer | None,
    output_container: SceneContainer | None,
) -> EvaluationPayload:
    save_renders = report is not None and report.level == "full"
    target_assets_root.mkdir(parents=True, exist_ok=True)

    if not save_renders:
        _clear_render_assets(target_assets_root)
        runs = _strip_render_assets_from_runs(payload.runs)
    else:
        runs = _materialize_evaluation_runs(payload.runs, target_assets_root)

    _populate_report_from_runs(
        report=report,
        runs=runs,
        assets_root=target_assets_root,
        input_path=input_path,
        output_path=output_path,
        baseline_container=baseline_container,
        output_container=output_container,
    )

    metrics_csv = _mirror_metrics_csv(payload.metrics_csv, target_assets_root)

    return EvaluationPayload(runs=runs, assets_root=target_assets_root, metrics_csv=metrics_csv)


def _populate_report_from_runs(
    *,
    report: ReportContext | None,
    runs: Iterable[EvaluationRun],
    assets_root: Path,
    input_path: Path,
    output_path: Path,
    baseline_container: SceneContainer | None,
    output_container: SceneContainer | None,
) -> None:
    if report is None or report.is_off:
        return

    runs = list(runs)
    if not runs:
        return

    report.set_assets_root(assets_root)

    baseline_run = _find_run(runs, prefix="uncompressed")
    compressed_run = _find_run(runs, prefix="compressed")
    if baseline_run is None:
        baseline_run = runs[0]

    _update_metric_summary(
        report=report,
        run=baseline_run,
        size_bytes=(
            baseline_container.total_size_bytes() if baseline_container is not None else _compute_size_bytes(input_path)
        ),
    )

    if compressed_run is not None:
        _update_metric_summary(
            report=report,
            run=compressed_run,
            size_bytes=(
                _written_size_bytes(output_container)
                if output_container is not None
                else (report.total_artifact_bytes() if report.artifacts else _compute_size_bytes(output_path))
            ),
        )
        _attach_view_comparisons(
            report=report,
            baseline=baseline_run,
            compressed=compressed_run,
            assets_root=assets_root,
        )


def _find_run(runs: Iterable[EvaluationRun], *, prefix: str) -> EvaluationRun | None:
    for run in runs:
        if run.variant == prefix or run.variant.startswith(prefix + "_"):
            return run
    return None


def _update_metric_summary(*, report: ReportContext, run: EvaluationRun, size_bytes: int | None) -> None:
    metrics = dict(run.mean_metrics)
    if size_bytes is not None:
        metrics["size_bytes"] = int(size_bytes)
    report.update_metric_summary(run.variant, metrics)


def _materialize_evaluation_runs(runs: Iterable[EvaluationRun], target_root: Path) -> list[EvaluationRun]:
    materialized: list[EvaluationRun] = []
    for run in runs:
        variant_dir = target_root / run.variant
        variant_dir.mkdir(parents=True, exist_ok=True)

        updated_samples: list[ViewSample] = []
        for sample in run.per_view:
            new_path: Path | None = None
            if sample.render_path is not None:
                src = Path(sample.render_path)
                if src.exists():
                    destination = variant_dir / src.name
                    try:
                        if destination.resolve() != src.resolve():
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(src, destination)
                    except FileNotFoundError:
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, destination)
                    new_path = destination
                else:
                    new_path = variant_dir / src.name
            updated_samples.append(replace(sample, render_path=new_path))

        materialized.append(
            EvaluationRun(
                variant=run.variant,
                per_view=updated_samples,
                mean_metrics=dict(run.mean_metrics),
                mean_elapsed_seconds=run.mean_elapsed_seconds,
                assets_dir=variant_dir,
            )
        )

    return materialized


def main() -> None:
    """Convert between different scene formats with optional reporting."""
    parser = _build_parser()
    cfg = parser.parse_args()
    check_output_format(parser, cfg.output_format)
    cfg.input_format = resolve_input_format(
        input_path=cfg.input,
        input_format=cfg.input_format,
        verbose=cfg.verbose,
        quiet=cfg.quiet,
    )
    if cfg.input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")
    _run(cfg)


if __name__ == "__main__":
    main()
