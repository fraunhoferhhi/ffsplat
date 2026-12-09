from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from ..cli.benchmark import (
    RUN_ID_TIMESTAMP_FORMAT,
    TABLE_METRICS,
    BaselineMetrics,
    VariantResult,
    _ProgressTable,
    metric_values,
    sanitize_dir_name,
    terminal_width,
)
from ..cli.metrics import format_metric_label
from ..cli.pretty import FG_GRAY, color_enabled, format_float, format_ratio, format_size_mb, style
from ..coding.scene_decoder import CONTAINER_INPUT_FORMATS, decode_gaussians
from ..datasets.dataset import Dataset
from ..reports.context import ReportContext
from ..reports.evaluation import (
    EvaluationConfig,
    EvaluationRun,
    ViewSample,
    evaluate_gaussians,
    load_dataset,
    save_diff_image,
    write_metrics_csv,
)
from ..reports.html import write_html_report
from ..storage import SceneContainer, ingest_container
from ..utils.device import default_device
from .input_format_infer import resolve_input_format

JSON_INDENT = 2
SURVEY_3DGSZIP_CSV_HEADERS = ["Submethod", "PSNR", "SSIM", "LPIPS", "Size [Bytes]", "#Gaussians"]


@dataclass(frozen=True)
class EvalInputEntry:
    input_path: Path
    input_format: str
    label: str


@dataclass(frozen=True)
class EvalResult:
    result: VariantResult
    num_gaussians: int


def get_directory_size(path: Path, container: SceneContainer | None = None) -> int:
    if container is not None:
        return container.total_size_bytes()
    if path.is_file():
        return path.stat().st_size
    total_size = 0
    for file_path in path.rglob("*"):
        if file_path.is_file():
            total_size += file_path.stat().st_size
    return total_size


def _prepare_decode_source(input_path: Path, input_format: str) -> tuple[SceneContainer | None, Path | SceneContainer]:
    if input_format in CONTAINER_INPUT_FORMATS:
        container = ingest_container(input_path)
        return container, container
    return None, input_path


def _get_compressed_size_bytes(input_path: Path, external_compression: str) -> int:
    compression_stats = json.loads((input_path / "compression_stats.json").read_text(encoding="utf-8"))
    return int(compression_stats[external_compression]["compressed_size_bytes"])


def _resolve_input_formats(
    *,
    input_paths: list[Path],
    input_formats: list[str] | None,
    parser: ArgumentParser,
    verbose: bool,
    quiet: bool,
) -> list[str]:
    if not input_formats:
        resolved: list[str] = []
        for path in input_paths:
            inferred = resolve_input_format(
                input_path=path,
                input_format=None,
                verbose=verbose,
                quiet=quiet,
            )
            if inferred is None:
                parser.error(f"--input-format is required when it cannot be inferred from --input ({path}).")
            resolved.append(inferred)
        return resolved
    if len(input_formats) == 1:
        return input_formats * len(input_paths)
    if len(input_formats) == len(input_paths):
        return input_formats
    parser.error(
        "--input-format must be provided either once (global) or once per --input "
        "(same number of --input-format and --input arguments)."
    )
    raise AssertionError("parser.error should exit")


def _resolve_labels(*, input_paths: list[Path], labels: list[str] | None, parser: ArgumentParser) -> list[str]:
    if labels is None:
        resolved = [path.stem if path.suffix else path.name for path in input_paths]
        if len(set(resolved)) != len(resolved):  # same file names (scene.sog-xt, ft/scene.sog-xt): the paths
            resolved = [str(path) for path in input_paths]
    else:
        if len(labels) != len(input_paths):
            parser.error("When --label is provided it must be specified once per --input.")
        resolved = labels
    if len(set(resolved)) != len(resolved):
        parser.error("Input labels must be unique.")
    return resolved


def _resolve_variant(
    *,
    value: str | None,
    labels: list[str],
    parser: ArgumentParser,
    flag: str,
) -> str | None:
    if value is None:
        return None
    if value in labels:
        return value
    if value.isdigit():
        index = int(value)
        if 1 <= index <= len(labels):
            return labels[index - 1]
    parser.error(f"{flag} must be one of {labels} or a 1-based input index.")
    raise AssertionError("parser.error should exit")


def _reorder_inputs(entries: list[EvalInputEntry], reference_label: str) -> list[EvalInputEntry]:
    reference = next(entry for entry in entries if entry.label == reference_label)
    others = [entry for entry in entries if entry.label != reference_label]
    return [reference, *others]


def _get_enabled_metrics(*, no_lpips: bool, no_dreamsim: bool) -> list[str]:
    enabled: list[str] = []
    for metric in TABLE_METRICS:
        if metric == "lpips" and no_lpips:
            continue
        if metric == "dreamsim" and no_dreamsim:
            continue
        enabled.append(metric)
    return enabled


def _write_eval_csv(
    *,
    root: Path,
    baseline: BaselineMetrics,
    baseline_label: str,
    baseline_input_path: Path,
    results: list[VariantResult],
) -> None:
    destination = root / "eval_metrics.csv"
    headers = [
        "label",
        "size_bytes",
        "size_ratio_reference",
        *TABLE_METRICS,
        *[f"delta_{metric}" for metric in TABLE_METRICS],
        "decode_seconds",
        "eval_seconds",
        "input_path",
    ]
    baseline_size = baseline.size_bytes
    rows: list[list[str]] = []
    baseline_metrics = baseline.metrics or {}
    rows.append([
        baseline_label,
        str(baseline.size_bytes or ""),
        format_ratio(baseline_size, baseline_size),
        *[format_float(baseline_metrics.get(metric)) for metric in TABLE_METRICS],
        *(["n/a"] * len(TABLE_METRICS)),
        "",
        f"{baseline.eval_seconds:.6f}" if baseline.eval_seconds is not None else "",
        str(baseline_input_path),
    ])
    for result in results:
        metric_entries = [metric_values(result, baseline.metrics, metric) for metric in TABLE_METRICS]
        rows.append([
            result.format_name,
            str(result.size_bytes or ""),
            format_ratio(baseline_size, result.size_bytes),
            *[format_float(current) for current, _, _ in metric_entries],
            *[format_float(delta) for _, _, delta in metric_entries],
            f"{result.decode_seconds:.6f}" if result.decode_seconds is not None else "",
            f"{result.eval_seconds:.6f}" if result.eval_seconds is not None else "",
            str(result.output_dir),
        ])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_eval_json(*, root: Path, dataset_path: Path, reference_label: str, results: list[EvalResult]) -> None:
    destination = root / "eval_metrics.json"
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "command_line": " ".join(map(str, sys.argv)),
        "dataset_path": str(dataset_path),
        "reference_label": reference_label,
        "rows": [
            {
                "label": item.result.format_name,
                "input_path": str(item.result.output_dir),
                "size_bytes": item.result.size_bytes,
                "num_gaussians": item.num_gaussians,
                "metrics": item.result.metrics,
                "decode_seconds": item.result.decode_seconds,
                "eval_seconds": item.result.eval_seconds,
            }
            for item in results
        ],
    }
    destination.write_text(json.dumps(payload, indent=JSON_INDENT), encoding="utf-8")


def _clone_run_with_variant(run: EvaluationRun, variant: str) -> EvaluationRun:
    return EvaluationRun(
        variant=variant,
        per_view=[
            ViewSample(
                index=sample.index,
                name=sample.name,
                dataset_path=sample.dataset_path,
                metrics=dict(sample.metrics),
                render_path=sample.render_path,
                elapsed_seconds=sample.elapsed_seconds,
            )
            for sample in run.per_view
        ],
        mean_metrics=dict(run.mean_metrics),
        mean_elapsed_seconds=run.mean_elapsed_seconds,
        assets_dir=run.assets_dir,
    )


def _copy_ground_truth(*, sample: ViewSample, destination_dir: Path) -> Path | None:
    if sample.dataset_path is None:
        return None
    source = sample.dataset_path
    if not source.exists():
        return None
    destination_dir.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix if source.suffix else ".png"
    destination = destination_dir / f"{sample.name}{suffix}"
    if not destination.exists():
        shutil.copy2(source, destination)
    return destination


def _populate_report_views(
    *,
    report: ReportContext,
    runs_by_label: dict[str, EvaluationRun],
    labels_in_order: list[str],
    reference_label: str,
    compare_label: str,
    assets_root: Path,
) -> None:
    if reference_label not in runs_by_label:
        return
    reference_run = runs_by_label[reference_label]
    if not reference_run.per_view:
        return

    common_views = min(len(run.per_view) for run in runs_by_label.values())
    ground_truth_dir = assets_root / "ground_truth"
    diff_dir = assets_root / "diff"
    diff_gt_root = assets_root / "diff_gt"
    diff_ref_root = assets_root / "diff_ref"
    diff_dir.mkdir(parents=True, exist_ok=True)
    diff_gt_root.mkdir(parents=True, exist_ok=True)
    diff_ref_root.mkdir(parents=True, exist_ok=True)

    for index in range(common_views):
        reference_sample = reference_run.per_view[index]
        images: dict[str, Path | None] = {}
        metrics: dict[str, dict[str, float]] = {}
        elapsed: dict[str, float] = {}
        for label in labels_in_order:
            run = runs_by_label[label]
            sample = run.per_view[index]
            images[label] = sample.render_path
            metrics[label] = sample.metrics
            elapsed[label] = sample.elapsed_seconds

        ground_truth = _copy_ground_truth(sample=reference_sample, destination_dir=ground_truth_dir)
        if ground_truth is not None:
            images["ground_truth"] = ground_truth

        if ground_truth is not None:
            for label in labels_in_order:
                render_path = images.get(label)
                if render_path is None:
                    continue
                safe_label = sanitize_dir_name(label)
                diff_path = diff_gt_root / safe_label / f"{reference_sample.name}.png"
                diff_path.parent.mkdir(parents=True, exist_ok=True)
                if not diff_path.exists():
                    save_diff_image(render_path, ground_truth, diff_path)
                images[f"diff_gt::{label}"] = diff_path

        for label in labels_in_order:
            if label == reference_label:
                continue
            render_path = images.get(label)
            if render_path is None or reference_sample.render_path is None:
                continue
            safe_label = sanitize_dir_name(label)
            diff_path = diff_ref_root / safe_label / f"{reference_sample.name}.png"
            diff_path.parent.mkdir(parents=True, exist_ok=True)
            if not diff_path.exists():
                save_diff_image(render_path, reference_sample.render_path, diff_path)
            images[f"diff_ref::{label}"] = diff_path

        if compare_label != reference_label and compare_label in runs_by_label:
            compare_sample = runs_by_label[compare_label].per_view[index]
            diff_ref = images.get(f"diff_ref::{compare_label}")
            if diff_ref is not None:
                images["diff"] = diff_ref
            elif reference_sample.render_path is not None and compare_sample.render_path is not None:
                diff_path = diff_dir / f"{reference_sample.name}.png"
                if not diff_path.exists():
                    save_diff_image(compare_sample.render_path, reference_sample.render_path, diff_path)
                images["diff"] = diff_path

        report.add_view_comparison(
            index=reference_sample.index,
            name=reference_sample.name,
            dataset_path=reference_sample.dataset_path,
            images=images,
            metrics=metrics,
            elapsed=elapsed,
        )


def _write_eval_html(
    *,
    run_dir: Path,
    dataset_path: Path,
    reference_input: Path,
    ordered_results: list[EvalResult],
    reference_label: str,
    compare_label: str,
) -> Path | None:
    assets_root = run_dir / "report_assets"
    assets_root.mkdir(parents=True, exist_ok=True)

    report = ReportContext(
        profile="eval",
        profile_version="1",
        output_path=str(run_dir),
        level="full",
    )
    report.set_assets_root(assets_root)

    runs: list[EvaluationRun] = []
    labels: list[str] = []
    for result in ordered_results:
        if result.result.eval_run is None:
            continue
        run = _clone_run_with_variant(result.result.eval_run, result.result.format_name)
        runs.append(run)
        labels.append(result.result.format_name)
        metrics = dict(run.mean_metrics)
        if result.result.size_bytes is not None:
            metrics["size_bytes"] = int(result.result.size_bytes)
        report.update_metric_summary(result.result.format_name, metrics)

    runs_by_label = {run.variant: run for run in runs}
    _populate_report_views(
        report=report,
        runs_by_label=runs_by_label,
        labels_in_order=labels,
        reference_label=reference_label,
        compare_label=compare_label,
        assets_root=assets_root,
    )

    metrics_csv = assets_root / "view_metrics.csv"
    write_metrics_csv(metrics_csv, runs)
    report.set_view_metrics_csv(metrics_csv)
    report.finish()

    html_path = write_html_report(
        report=report,
        destination=run_dir,
        input_path=reference_input,
        output_path=None,
        description=run_dir.name,
        view_summary_compare_variant=compare_label,
        view_primary_variant=compare_label,
        view_hover_variant=reference_label,
        extra_context={
            "eval_dataset_path": str(dataset_path),
            "view_summary_baseline_label": reference_label,
            "view_summary_compare_label": compare_label,
        },
    )
    if html_path is None:
        return None
    index_path = run_dir / "index.html"
    if index_path.resolve() != html_path.resolve():
        shutil.copy2(html_path, index_path)
    return index_path


def _evaluate_entry(
    *,
    entry: EvalInputEntry,
    dataset: Dataset,
    device: str,
    compute_lpips: bool,
    compute_dreamsim: bool,
    image_dir: Path | None,
    quiet: bool,
    verbose: bool,
    external_compression: str | None,
) -> EvalResult:
    container, decode_source = _prepare_decode_source(entry.input_path, entry.input_format)
    if external_compression is not None:
        container = None
        decode_source = entry.input_path / "decompressed" / f"point_cloud_{external_compression}.ply"
    decode_started = time.perf_counter()
    gaussians = decode_gaussians(
        path=decode_source,
        input_format=entry.input_format,
        verbose=verbose and not quiet,
    ).to(device)
    decode_seconds = time.perf_counter() - decode_started

    num_gaussians = int(gaussians.num_gaussians)
    config = EvaluationConfig(
        device=device,
        compute_lpips=compute_lpips,
        compute_dreamsim=compute_dreamsim,
        save_images=image_dir is not None,
        image_dir=image_dir,
        image_name_prefix=f"{sanitize_dir_name(entry.label)}_",
        image_layout="render",
        quiet=quiet,
    )
    eval_started = time.perf_counter()
    run = evaluate_gaussians(gaussians=gaussians, dataset=dataset, config=config)
    eval_seconds = time.perf_counter() - eval_started
    size_bytes = (
        _get_compressed_size_bytes(entry.input_path, external_compression)
        if external_compression is not None
        else get_directory_size(entry.input_path, container=container)
    )

    result = VariantResult(
        format_name=entry.label,
        output_dir=entry.input_path,
        size_bytes=size_bytes,
        metrics=dict(run.mean_metrics),
        success=True,
        conversion_seconds=None,
        decode_seconds=decode_seconds,
        eval_seconds=eval_seconds,
        eval_run=run,
    )
    return EvalResult(result=result, num_gaussians=num_gaussians)


def _fail_if_label_collisions(labels: list[str]) -> None:
    sanitized = [sanitize_dir_name(label) for label in labels]
    groups: dict[str, list[str]] = defaultdict(list)
    for label, safe in zip(labels, sanitized, strict=False):
        groups[safe].append(label)
    collisions = {safe: originals for safe, originals in groups.items() if len(originals) > 1}
    if not collisions:
        return
    lines = ["Error: input labels collide after sanitization (would overwrite report assets):"]
    for safe, originals in sorted(collisions.items()):
        lines.append(f"  - {safe}: {', '.join(originals)}")
    lines.append("Use --label to disambiguate the colliding entries.")
    print("\n".join(lines), file=sys.stderr)
    sys.exit(1)


def _write_3dgszip_survey_csv(
    *,
    destination: Path,
    results: list[EvalResult],
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(SURVEY_3DGSZIP_CSV_HEADERS)
        for item in results:
            metrics = item.result.metrics or {}
            writer.writerow([
                item.result.format_name,
                metrics.get("psnr"),
                metrics.get("ssim"),
                metrics.get("lpips"),
                item.result.size_bytes,
                item.num_gaussians,
            ])


def main() -> None:
    parser = ArgumentParser(description="Evaluate one or more Gaussian scenes against a dataset.")
    parser.add_argument("--dataset-path", type=Path, required=True, help="Dataset directory (COLMAP or Blender).")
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
    parser.add_argument("--input", type=Path, action="append", required=True, help="Input file or directory path.")
    parser.add_argument(
        "--input-format",
        type=str,
        action="append",
        default=None,
        help=(
            "Input format. Provide once to apply globally, or once per --input. Inferred when omitted. "
            "Supports SOG-XT (a folder or a .sog-xt archive with meta.json; unzip a published scene first), "
            "smurfx (any ffsplat container) and 3DGS-INRIA.ply."
        ),
    )
    parser.add_argument(
        "--label",
        type=str,
        dest="labels",
        action="append",
        help="Optional display label for each --input (repeat once per input). Defaults to input filename stem.",
    )
    parser.add_argument(
        "--reference",
        type=str,
        help="Reference input for delta metrics (label or 1-based index). Defaults to the first input.",
    )
    parser.add_argument(
        "--view-variant",
        type=str,
        help=(
            "Variant shown against the reference in the HTML per-view summary table and primary image "
            "(label or 1-based index). Defaults to the first non-reference input."
        ),
    )
    parser.add_argument(
        "--report-html",
        type=Path,
        help="Directory for HTML report outputs. Creates eval_<timestamp>_<id>/ with index.html and assets.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Directory for eval_metrics.json and eval_metrics.csv (--report-html writes them into its run too).",
    )
    parser.add_argument(
        "--external-compression",
        type=str,
        default=None,
        help=(
            "Evaluate an externally-compressed scene directory. Each --input is expected to contain "
            "'decompressed/point_cloud_<method>.ply' and a 'compression_stats.json' with 'compressed_size_bytes'."
        ),
    )
    parser.add_argument(
        "--export-3dgszip-csv",
        type=Path,
        help=(
            "Export results to a CSV matching the 3DGS.zip compression survey format "
            "(Submethod, PSNR, SSIM, LPIPS, Size [Bytes], #Gaussians). Fails if the file already exists."
        ),
    )
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS computation.")
    parser.add_argument("--dreamsim", action="store_true", help="Also compute DreamSim (slow, downloads weights).")
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars during dataset loading.")
    parser.add_argument("--quiet", action="store_true", help="Print one line per input instead of the table.")
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="Device for decoding and evaluation (default: cuda if torch finds a GPU, else cpu); rendering needs cuda",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging.")
    args = parser.parse_args()

    input_formats = _resolve_input_formats(
        input_paths=args.input,
        input_formats=args.input_format,
        parser=parser,
        verbose=args.verbose,
        quiet=args.quiet,
    )
    labels = _resolve_labels(input_paths=args.input, labels=args.labels, parser=parser)
    _fail_if_label_collisions(labels)
    entries = [
        EvalInputEntry(input_path=input_path, input_format=input_format, label=label)
        for input_path, input_format, label in zip(args.input, input_formats, labels, strict=False)
    ]

    reference_label = _resolve_variant(value=args.reference, labels=labels, parser=parser, flag="--reference")
    if reference_label is None:
        reference_label = labels[0]
    ordered_entries = _reorder_inputs(entries, reference_label)
    reference_input_path = ordered_entries[0].input_path

    view_variant = _resolve_variant(value=args.view_variant, labels=labels, parser=parser, flag="--view-variant")
    if view_variant is None:
        non_reference_labels = [entry.label for entry in ordered_entries if entry.label != reference_label]
        view_variant = non_reference_labels[0] if non_reference_labels else reference_label
    if len(ordered_entries) > 1 and view_variant == reference_label:
        parser.error("--view-variant must differ from --reference when evaluating multiple inputs.")

    report_run_dir: Path | None = None
    if args.report_html is not None:
        report_suffix = datetime.now().strftime(RUN_ID_TIMESTAMP_FORMAT)
        report_run_dir = args.report_html / f"eval_{report_suffix}_{uuid4().hex[:6]}"
        report_run_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(
        args.dataset_path,
        quiet=args.quiet,
        factor=args.eval_data_factor,
        test_every=args.test_every,
        disable_progress=args.no_progress,
    )
    enabled_metrics = _get_enabled_metrics(
        no_lpips=args.no_lpips,
        no_dreamsim=not args.dreamsim,
    )

    ordered_results: list[EvalResult] = []
    for entry in ordered_entries:
        image_dir = None
        if report_run_dir is not None:
            image_dir = report_run_dir / "report_assets" / sanitize_dir_name(entry.label)
        item = _evaluate_entry(
            entry=entry,
            dataset=dataset,
            device=args.device,
            compute_lpips=not args.no_lpips,
            compute_dreamsim=args.dreamsim,
            image_dir=image_dir,
            quiet=args.quiet,
            verbose=args.verbose,
            external_compression=args.external_compression,
        )
        ordered_results.append(item)

    reference_result = ordered_results[0].result
    baseline = BaselineMetrics(
        size_bytes=reference_result.size_bytes,
        metrics=dict(reference_result.metrics or {}),
        eval_seconds=reference_result.eval_seconds,
    )
    comparison_results = [item.result for item in ordered_results[1:]]

    if not args.quiet:
        use_color = color_enabled(sys.stdout)
        if report_run_dir is not None:
            print(f"Run directory: {report_run_dir}")
        loaded_note = (
            f"Loaded inputs: {len(ordered_entries)}  ·  Dataset: {args.dataset_path}  ·  Reference: {reference_label}"
        )
        print(style(loaded_note, fg=FG_GRAY, dim=True, enabled=use_color))

        table = _ProgressTable(
            formats=[reference_label, *[result.format_name for result in comparison_results]],
            metrics=enabled_metrics,
            total=max(len(comparison_results), 1),
            color=use_color,
        )
        width = terminal_width(sys.stdout)
        table.print_header(out=sys.stdout, width=width)
        print(
            table.format_baseline_row(
                baseline=baseline,
                enabled_metrics=enabled_metrics,
                baseline_name=reference_label,
                terminal_width=width,
            )
        )
        for index, result in enumerate(comparison_results, start=1):
            print(
                table.format_result_row(
                    index=f"{index}/{len(comparison_results)}",
                    result=result,
                    baseline=baseline,
                    delta_reference=baseline.metrics,
                    enabled_metrics=enabled_metrics,
                    terminal_width=width,
                )
            )

    for metrics_dir in [d for d in (args.output, report_run_dir) if d is not None]:
        metrics_dir.mkdir(parents=True, exist_ok=True)
        _write_eval_csv(
            root=metrics_dir,
            baseline=baseline,
            baseline_label=reference_label,
            baseline_input_path=reference_input_path,
            results=comparison_results,
        )
        _write_eval_json(
            root=metrics_dir,
            dataset_path=args.dataset_path,
            reference_label=reference_label,
            results=ordered_results,
        )

    if report_run_dir is not None:
        html_path = _write_eval_html(
            run_dir=report_run_dir,
            dataset_path=args.dataset_path,
            reference_input=reference_input_path,
            ordered_results=ordered_results,
            reference_label=reference_label,
            compare_label=view_variant,
        )
        if html_path is not None:
            print(f"Merged eval report: {html_path}")

    if args.export_3dgszip_csv is not None:
        _write_3dgszip_survey_csv(destination=args.export_3dgszip_csv, results=ordered_results)

    if args.quiet:
        for item in ordered_results:
            metrics = item.result.metrics or {}
            metric_values = [
                f"{format_metric_label(metric, with_arrow=False)}={format_float(metrics.get(metric))}"
                for metric in enabled_metrics
            ]
            size_text = f"Size={format_size_mb(item.result.size_bytes)}MB"
            print("  ".join([item.result.format_name, *metric_values, size_text]))


if __name__ == "__main__":
    main()
