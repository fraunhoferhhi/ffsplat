from __future__ import annotations

import csv
import json
import logging
import math
import time
from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ..coding.scene_decoder import decode_gaussians
from ..coding.scene_encoder import EncodingParams, encode_gaussians_to_memory
from ..datasets.dataset import Dataset
from ..io.images import decode_image_bytes
from ..models.gaussians import Gaussians
from ..models.transformations.sort_ops import PLAS
from ..reports.evaluation import (
    EvaluationConfig,
    EvaluationRun,
    evaluate_gaussians,
    load_dataset,
)
from ..storage import SceneContainer
from ..utils.device import default_device
from .dataset_args import GPU_DEVICE_HELP, add_dataset_args
from .format_discovery import INPUT_FORMAT_HELP, OUTPUT_FORMAT_HELP, check_output_format
from .input_format_infer import resolve_input_format

LOGGER = logging.getLogger(__name__)

FIELD_CHOICES: tuple[str, ...] = ("means", "quaternions", "scales", "opacities", "sh")
METRIC_ORDER: tuple[str, ...] = ("psnr", "ssim", "lpips", "dreamsim")
HIGHER_IS_BETTER = {"psnr", "ssim"}
LOWER_IS_BETTER = {"lpips", "dreamsim"}
EPS = 1e-6


@dataclass(slots=True)
class AnalyzerConfig:
    dataset_path: Path
    model_path: Path
    output_dir: Path
    input_format: str | None = None  # None: decode_gaussians infers it
    output_format: str = "SOG-codebook-align"
    fields: tuple[str, ...] = FIELD_CHOICES
    eval_split: str = "test"
    eval_data_factor: int = -1
    test_every: int = 8
    eval_stride: int = 1
    eval_max_images: int = -1
    eval_device: str = default_device()
    measure_lpips: bool = True
    measure_dreamsim: bool = False
    save_images: bool = False
    quiet: bool = False


@dataclass(slots=True)
class VariantResult:
    name: str
    label: str
    kind: str
    field: str | None
    metrics: dict[str, float | None]
    deltas_vs_clean: dict[str, float | None]
    eval_seconds: float
    num_views: int
    encode_seconds: float | None = None
    total_bytes: int | None = None


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Compare per-field quality impact by encoding a Gaussian scene, swapping fields, and re-evaluating.",
    )
    parser.add_argument("--input", type=Path, required=True, help="Input scene file or directory")
    parser.add_argument(
        "--input-format",
        type=str,
        default=None,
        help=INPUT_FORMAT_HELP,
    )
    parser.add_argument(
        "--output-format",
        default="SOG-codebook-align",
        help=(
            f"Format of the lossy snapshot: {OUTPUT_FORMAT_HELP}. It must store inverse_sorted_indices, so that the "
            "swapped attributes belong to the same Gaussians (default: SOG-codebook-align, made for this). A format "
            "that keeps only a square number of Gaussians, as SOG-codebook-align does, is analyzed on the ones it keeps."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for the result tables (results.jsonl, results.csv, results.md) and, with --save-images, renders/.",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        choices=FIELD_CHOICES,
        default=list(FIELD_CHOICES),
        help="Attribute fields to swap from the encoded scene (default: all primary fields).",
    )
    parser.add_argument(
        "--eval-split",
        choices=("train", "test"),
        default="test",
        help="Views to measure on: the test views (default) or the training views.",
    )
    add_dataset_args(parser)
    parser.add_argument(
        "--eval-stride",
        type=int,
        default=1,
        help="Use every N-th evaluation view (default: 1, all views).",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=-1,
        help="Cap the number of evaluation images after stride (default: no cap).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help=GPU_DEVICE_HELP,
    )
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS metric during evaluation.")
    parser.add_argument("--dreamsim", action="store_true", help="Also compute DreamSim (slow, downloads weights).")
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Save rendered views for each variant under <output>/renders.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide the progress log and the messages of the dataset reader, encoder and decoder; the table stays.",
    )
    return parser


def _configure_dataset_indices(dataset: Dataset, *, split: str, stride: int, max_images: int) -> None:
    split_indices = dataset.parser.train_indices if split == "train" else dataset.parser.test_indices
    indices = np.array(split_indices, copy=True)

    if stride > 1:
        indices = indices[::stride]
    if max_images > 0:
        indices = indices[:max_images]
    dataset.indices = indices


def _determine_scene_id(dataset_path: Path) -> str:
    parts = [part for part in dataset_path.parts if part not in {"", "."}]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    if parts:
        return parts[-1]
    return dataset_path.name


def _square_pruning_field(output_format: str) -> str | None:
    """The attribute by which the format keeps only a square number of Gaussians (prune_by of its sort), if any."""
    for op in EncodingParams.from_template_yaml(output_format).ops:
        for transform in op["transforms"]:
            prune_by = (transform.get("sort") or {}).get("prune_by")
            if prune_by in FIELD_CHOICES:
                return prune_by
    return None


def _clone_components(gaussians: Gaussians) -> dict[str, torch.Tensor]:
    return {name: tensor.clone() for name, tensor in gaussians.to_tensor_components().items()}


def _build_field_variant(
    base_components: dict[str, torch.Tensor],
    encoded_components: dict[str, torch.Tensor],
    field: str,
) -> Gaussians:
    tensors = {name: tensor.clone() for name, tensor in base_components.items()}
    tensors[field].copy_(encoded_components[field])
    return Gaussians.from_tensor_components(
        means=tensors["means"],
        quaternions=tensors["quaternions"],
        scales=tensors["scales"],
        opacities=tensors["opacities"],
        sh=tensors["sh"],
    )


def _load_inverse_indices(container: SceneContainer, *, key: str = "inverse_sorted_indices.png") -> torch.Tensor | None:
    try:
        png_bytes = container.get(key, device="cpu")
    except (KeyError, ValueError):
        return None
    image = decode_image_bytes(png_bytes, "png").to("cpu").to(torch.uint8)
    if image.ndim == 2:
        image = image.unsqueeze(-1)
    num_bytes = image.shape[-1]
    dtype = torch.int64 if num_bytes > 4 else torch.int32
    flattened = image.reshape(-1, num_bytes)
    values = torch.zeros(flattened.shape[0], dtype=dtype)
    for idx in range(num_bytes):
        values |= flattened[:, idx].to(dtype) << (idx * 8)
    return values


def _reorder_gaussians(gaussians: Gaussians, order: torch.Tensor) -> Gaussians:
    order = order.to(torch.long)
    components = gaussians.to_tensor_components()
    reordered = {name: tensor.index_select(0, order.to(tensor.device)) for name, tensor in components.items()}
    return Gaussians.from_tensor_components(
        means=reordered["means"],
        quaternions=reordered["quaternions"],
        scales=reordered["scales"],
        opacities=reordered["opacities"],
        sh=reordered["sh"],
    )


def _extract_metrics(run: EvaluationRun) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {}
    for metric in METRIC_ORDER:
        value = run.mean_metrics.get(metric)
        metrics[metric] = float(value) if value is not None else None
    return metrics


def _compute_delta(metric: str, value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    if metric in HIGHER_IS_BETTER:
        return value - baseline
    if metric in LOWER_IS_BETTER:
        return baseline - value
    return None


def _format_metric(metric: str, value: float | None, delta: float | None) -> str:
    if value is None or math.isnan(value):
        return "n/a"
    if delta is None or math.isnan(delta):
        return f"{value:.4f}"
    arrow = "→"
    if delta > EPS:
        arrow = "↑"
    elif delta < -EPS:
        arrow = "↓"
    return f"{value:.4f} ({arrow}{abs(delta):.4f})"


def _print_table(results: Sequence[VariantResult], metric_names: Sequence[str]) -> None:
    headers = ["Variant", *[name.upper() for name in metric_names]]
    column_widths = [len(header) for header in headers]

    table_rows: list[list[str]] = []
    for result in results:
        row = [result.label]
        for metric in metric_names:
            value = result.metrics.get(metric)
            delta = result.deltas_vs_clean.get(metric)
            cell = _format_metric(metric, value, delta)
            row.append(cell)
        table_rows.append(row)

    for row in table_rows:
        for idx, cell in enumerate(row):
            column_widths[idx] = max(column_widths[idx], len(cell))

    def _fmt_row(row: Sequence[str]) -> str:
        return "  ".join(cell.ljust(column_widths[idx]) for idx, cell in enumerate(row))

    print("\nField swap quality comparison (baseline = clean input):")
    print(_fmt_row(headers))
    print("-" * (sum(column_widths) + 2 * (len(headers) - 1)))
    for row in table_rows:
        print(_fmt_row(row))
    print(
        "\nLegend: ↑ improvement vs baseline, ↓ regression, → no meaningful change. "
        "PSNR/SSIM higher is better; LPIPS/DreamSim lower is better."
    )


def _write_jsonl(path: Path, scene: str, cfg: AnalyzerConfig, results: Sequence[VariantResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for result in results:
            record = {
                "scene": scene,
                "dataset_path": str(cfg.dataset_path),
                "model_path": str(cfg.model_path),
                "input_format": cfg.input_format,
                "output_format": cfg.output_format,
                "variant": result.name,
                "label": result.label,
                "kind": result.kind,
                "field": result.field,
                "metrics": result.metrics,
                "delta_vs_clean": result.deltas_vs_clean,
                "eval_seconds": result.eval_seconds,
                "num_views": result.num_views,
                "encode_seconds": result.encode_seconds,
                "total_bytes": result.total_bytes,
            }
            handle.write(json.dumps(record) + "\n")


def _write_csv(path: Path, results: Sequence[VariantResult], metric_names: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "variant",
        "label",
        "kind",
        "field",
        *list(metric_names),
        *[f"delta_{metric}_vs_clean" for metric in metric_names],
        "eval_seconds",
        "num_views",
        "encode_seconds",
        "total_bytes",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                "variant": result.name,
                "label": result.label,
                "kind": result.kind,
                "field": result.field or "",
                "eval_seconds": f"{result.eval_seconds:.6f}",
                "num_views": result.num_views,
                "encode_seconds": f"{result.encode_seconds:.6f}" if result.encode_seconds is not None else "",
                "total_bytes": result.total_bytes or "",
            }
            for metric in metric_names:
                value = result.metrics.get(metric)
                row[metric] = f"{value:.6f}" if value is not None else ""
                delta = result.deltas_vs_clean.get(metric)
                row[f"delta_{metric}_vs_clean"] = f"{delta:.6f}" if delta is not None else ""
            writer.writerow(row)


def _write_markdown(path: Path, results: Sequence[VariantResult], metric_names: Sequence[str]) -> None:
    headers = ["Variant", *[name.upper() for name in metric_names]]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for result in results:
        cells = [result.label]
        for metric in metric_names:
            value = result.metrics.get(metric)
            delta = result.deltas_vs_clean.get(metric)
            cells.append(_format_metric(metric, value, delta))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("_↑ improvement vs baseline, ↓ regression, → no meaningful change._")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _evaluate_variant(
    *,
    label: str,
    gaussians: Gaussians,
    dataset: Dataset,
    base_config: EvaluationConfig,
    output_dir: Path,
    save_images: bool,
) -> EvaluationRun:
    image_dir = (output_dir / "renders" / label) if save_images else None
    run_config = replace(
        base_config,
        image_dir=image_dir,
        image_name_prefix=f"{label}_",
    )
    return evaluate_gaussians(
        gaussians=gaussians,
        dataset=dataset,
        config=run_config,
    )


def run_field_swap_analysis(cfg: AnalyzerConfig) -> list[VariantResult]:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    fields = tuple(dict.fromkeys(cfg.fields))  # preserve order, remove duplicates

    dataset = load_dataset(cfg.dataset_path, quiet=cfg.quiet, factor=cfg.eval_data_factor, test_every=cfg.test_every)
    _configure_dataset_indices(dataset, split=cfg.eval_split, stride=cfg.eval_stride, max_images=cfg.eval_max_images)
    scene_id = _determine_scene_id(cfg.dataset_path)

    base_eval_config = EvaluationConfig(
        device=cfg.eval_device,
        compute_lpips=cfg.measure_lpips,
        compute_dreamsim=cfg.measure_dreamsim,
        save_images=cfg.save_images,
        image_dir=None,
        image_name_prefix="",
        image_layout="render",
        quiet=cfg.quiet,
    )

    LOGGER.info("Decoding baseline gaussians from %s", cfg.model_path)
    baseline_gaussians = decode_gaussians(
        cfg.model_path,
        cfg.input_format,
        verbose=not cfg.quiet,
    )
    prune_by = _square_pruning_field(cfg.output_format)
    keep = PLAS.primitive_filter_pruning_to_square_shape(baseline_gaussians.to_dict()[prune_by]) if prune_by else None
    if keep is not None:  # the swaps need every encoded Gaussian matched to an input one: all rows use the kept ones
        print(
            f"{cfg.output_format} keeps only a square number of Gaussians, by {prune_by}: the baseline, the encoding "
            f"and the swaps use these {keep.numel()}, {baseline_gaussians.num_gaussians - keep.numel()} are left out"
        )
        baseline_gaussians = _reorder_gaussians(baseline_gaussians, keep)

    LOGGER.info("Running baseline evaluation (clean input)")
    baseline_run = _evaluate_variant(
        label="baseline_clean",
        gaussians=baseline_gaussians,
        dataset=dataset,
        base_config=base_eval_config,
        output_dir=cfg.output_dir,
        save_images=cfg.save_images,
    )

    baseline_result = VariantResult(
        name="baseline_clean",
        label="G (clean)",
        kind="baseline",
        field=None,
        metrics=_extract_metrics(baseline_run),
        deltas_vs_clean={},
        eval_seconds=baseline_run.mean_elapsed_seconds,
        num_views=len(baseline_run.per_view),
    )

    LOGGER.info("Encoding baseline with %s", cfg.output_format)
    start = time.perf_counter()
    encoded_scene = encode_gaussians_to_memory(
        baseline_gaussians.to(cfg.eval_device),
        output_format=cfg.output_format,
        verbose=not cfg.quiet,
        config_name=str(cfg.output_format),
    )
    encode_seconds = time.perf_counter() - start
    total_bytes = int(encoded_scene.container.total_size_bytes())
    LOGGER.info("Encoded container size: %.2f MiB", total_bytes / (1024**2))

    encoded_gaussians = decode_gaussians(
        encoded_scene.container,
        "smurfx",
        verbose=False,
    )
    if encoded_gaussians.num_gaussians != baseline_gaussians.num_gaussians:
        raise RuntimeError(
            "Encoded container changed the gaussian count "
            f"({encoded_gaussians.num_gaussians} vs {baseline_gaussians.num_gaussians}): {cfg.output_format} keeps "
            "only a square number of Gaussians (a format without an active mask); the swaps need every Gaussian back, "
            "so use a format that keeps all of them or an input with a square count."
        )

    LOGGER.info("Running evaluation on fully encoded gaussians")
    encoded_run = _evaluate_variant(
        label="encoded_full",
        gaussians=encoded_gaussians,
        dataset=dataset,
        base_config=base_eval_config,
        output_dir=cfg.output_dir,
        save_images=cfg.save_images,
    )

    encoded_result = VariantResult(
        name="encoded_full",
        label="G' (full encoded)",
        kind="encoded",
        field=None,
        metrics=_extract_metrics(encoded_run),
        deltas_vs_clean={},
        eval_seconds=encoded_run.mean_elapsed_seconds,
        num_views=len(encoded_run.per_view),
        encode_seconds=encode_seconds,
        total_bytes=total_bytes,
    )

    base_components = _clone_components(baseline_gaussians)
    encoded_components = _clone_components(encoded_gaussians)
    aligned_result: VariantResult | None = None

    inverse_indices = _load_inverse_indices(encoded_scene.container)
    if inverse_indices is None:
        raise RuntimeError(
            f"{cfg.output_format} stores no inverse_sorted_indices: the swaps cannot be matched to the Gaussians they "
            "come from. Use a format that stores them, such as SOG-codebook-align."
        )
    num_gaussians = baseline_gaussians.num_gaussians
    sorted_indices = torch.argsort(inverse_indices)
    # pad_to_grid_with_mask appends the padding after the Gaussians: the real ones are the indices below the count
    sorted_indices = sorted_indices[sorted_indices < num_gaussians]
    if not torch.equal(torch.sort(sorted_indices).values, torch.arange(num_gaussians, dtype=sorted_indices.dtype)):
        raise RuntimeError(
            f"{cfg.output_format} stores {inverse_indices.numel()} inverse_sorted_indices for {num_gaussians} "
            "Gaussians that do not permute them: the swaps cannot be matched to the Gaussians they come from."
        )
    LOGGER.info("Applying PLAS permutation to create aligned baseline")
    baseline_aligned = _reorder_gaussians(baseline_gaussians, sorted_indices)
    encoded_aligned = _reorder_gaussians(encoded_gaussians, sorted_indices)
    aligned_run = _evaluate_variant(
        label="baseline_aligned",
        gaussians=baseline_aligned,
        dataset=dataset,
        base_config=base_eval_config,
        output_dir=cfg.output_dir,
        save_images=cfg.save_images,
    )
    aligned_result = VariantResult(
        name="baseline_aligned",
        label="G (aligned)",
        kind="aligned",
        field=None,
        metrics=_extract_metrics(aligned_run),
        deltas_vs_clean={},
        eval_seconds=aligned_run.mean_elapsed_seconds,
        num_views=len(aligned_run.per_view),
    )
    base_components = _clone_components(baseline_aligned)
    encoded_components = _clone_components(encoded_aligned)

    swap_results: list[VariantResult] = []
    for field in fields:
        LOGGER.info("Evaluating swap for field '%s'", field)
        variant_gaussians = _build_field_variant(base_components, encoded_components, field)
        run = _evaluate_variant(
            label=f"swap_{field}",
            gaussians=variant_gaussians,
            dataset=dataset,
            base_config=base_eval_config,
            output_dir=cfg.output_dir,
            save_images=cfg.save_images,
        )
        result = VariantResult(
            name=f"swap_{field}",
            label=f"G + {field}'",
            kind="swap",
            field=field,
            metrics=_extract_metrics(run),
            deltas_vs_clean={},
            eval_seconds=run.mean_elapsed_seconds,
            num_views=len(run.per_view),
        )
        swap_results.append(result)

    results: list[VariantResult] = [baseline_result]
    if aligned_result is not None:
        results.append(aligned_result)
    results.extend(swap_results)
    results.append(encoded_result)

    baseline_metrics = baseline_result.metrics
    for result in results:
        result.deltas_vs_clean = {
            metric: _compute_delta(metric, result.metrics.get(metric), baseline_metrics.get(metric))
            for metric in METRIC_ORDER
        }

    metric_names = [metric for metric in METRIC_ORDER if any(r.metrics.get(metric) is not None for r in results)]
    _print_table(results, metric_names)

    _write_jsonl(cfg.output_dir / "results.jsonl", scene_id, cfg, results)
    _write_csv(cfg.output_dir / "results.csv", results, metric_names)
    _write_markdown(cfg.output_dir / "results.md", results, metric_names)

    return results


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    check_output_format(parser, args.output_format)
    input_format = resolve_input_format(input_path=args.input, input_format=args.input_format, verbose=False)
    if input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")

    logging.basicConfig(level=logging.INFO if not args.quiet else logging.WARNING)

    cfg = AnalyzerConfig(
        dataset_path=Path(args.dataset_path).expanduser().resolve(),
        model_path=Path(args.input).expanduser().resolve(),
        output_dir=Path(args.output).expanduser().resolve(),
        input_format=input_format,
        output_format=str(args.output_format),
        fields=tuple(args.fields),
        eval_split=str(args.eval_split),
        eval_data_factor=args.eval_data_factor,
        test_every=args.test_every,
        eval_stride=max(1, int(args.eval_stride)),
        eval_max_images=int(args.max_images),
        eval_device=str(args.device),
        measure_lpips=not args.no_lpips,
        measure_dreamsim=bool(args.dreamsim),
        save_images=bool(args.save_images),
        quiet=bool(args.quiet),
    )

    run_field_swap_analysis(cfg)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
