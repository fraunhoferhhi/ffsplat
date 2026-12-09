"""Codebook quantization ablation runner built on top of ffsplat primitives."""

from __future__ import annotations

import copy
import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TextIO

import torch
import yaml

from ..coding.scene_decoder import decode_gaussians
from ..coding.scene_encoder import (
    EncodedScene,
    EncodingParams,
    encode_gaussians_to_memory,
    process_operation,
)
from ..datasets.dataset import Dataset
from ..models.gaussians import Gaussians
from ..reports.context import ReportContext
from ..reports.evaluation import EvaluationConfig, evaluate_gaussians, load_dataset
from ..storage import SceneContainer

LOGGER = logging.getLogger(__name__)

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PARTIALS_DIR = PACKAGE_ROOT / "conf" / "partials"

DEFAULT_BASE_FORMAT = "SOG-codebook"


DEFAULT_K_VALUES: tuple[int, ...] = (
    256,
    196,
    128,
    96,
    64,
    48,
    32,
    24,
    16,
    12,
    8,
    6,
    4,
    3,
    2,
    1,
)


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data


TransformPredicate = Callable[[dict, dict], bool]


class ConfigureAttributeFn(Protocol):
    def __call__(
        self,
        config: dict,
        *,
        attribute: str,
        K: int,
        quantizer_mode: str,
        init_mode: str | None,
    ) -> dict: ...


@dataclass(frozen=True)
class ProfileDescriptor:
    format_name: str
    format_path: Path
    attribute_choices: tuple[str, ...]
    configure_attribute: ConfigureAttributeFn
    base_template: dict

    def copy_template(self) -> dict:
        return copy.deepcopy(self.base_template)


MEANS_PARTIALS = {
    "means_residual": _load_yaml(PARTIALS_DIR / "means" / "residual_codebook.yaml"),
    "means_byte_split": _load_yaml(PARTIALS_DIR / "means" / "byte_split_codebook.yaml"),
}


@dataclass
class AblationConfig:
    dataset_path: Path
    model_path: Path
    output_dir: Path
    attributes: Sequence[str]
    k_values: Sequence[int]
    quantizers: Sequence[str]
    init_modes: Sequence[str]
    input_format: str = "3DGS-INRIA.ply"
    base_format: str = DEFAULT_BASE_FORMAT
    renderer_label: str = "ablation"
    measure_lpips: bool = True
    measure_dreamsim: bool = False
    ssim_mode: str = "torchmetrics"
    quiet: bool = False
    eval_data_factor: int = -1
    test_every: int = 8
    early_stop_drop: float = 2.0
    split: str = "val"
    eval_device: str = "cuda"
    eval_down_sample_factor: int = 1
    eval_max_images: int = -1
    baseline_dirname: str = "baseline"
    summary_name: str = "SUMMARY.jsonl"
    report_level: str = "stats"


def _copy_template(profile: ProfileDescriptor) -> dict:
    return profile.copy_template()


def _iter_transforms(ops: Sequence[dict], transform_type: str) -> Iterator[tuple[dict, dict]]:
    for op in ops:
        for transform in op.get("transforms", []):
            if transform_type in transform:
                yield op, transform[transform_type]


def _iter_input_fields(op: dict) -> Iterable[str]:
    fields = op.get("input_fields", [])
    if isinstance(fields, list):
        for value in fields:
            if isinstance(value, str):
                yield value
    elif isinstance(fields, dict):
        for value in fields.values():
            if isinstance(value, str):
                yield value
            elif isinstance(value, list):
                for entry in value:
                    if isinstance(entry, str):
                        yield entry


def _replace_means_block(config: dict, variant: str) -> None:
    ops = config["ops"]
    prefixes = ("means", "means_residual", "means_bytes")
    removal_indices = []
    insert_at: int | None = None
    for idx, op in enumerate(ops):
        if any(field.startswith(prefix) for field in _iter_input_fields(op) for prefix in prefixes):
            removal_indices.append(idx)
            if insert_at is None:
                insert_at = idx
    if not removal_indices:
        raise ValueError("Could not locate means block in encoding template")
    replacement_ops = copy.deepcopy(MEANS_PARTIALS[variant]["ops"])
    for idx in reversed(removal_indices):
        ops.pop(idx)
    ops[insert_at:insert_at] = replacement_ops


def _set_codebook_params(params: dict, *, K: int | None, quantizer_mode: str, init_mode: str | None) -> None:
    if K is not None:
        params["K"] = int(K)
    params["quantizer_mode"] = quantizer_mode
    if quantizer_mode == "lloyd":
        params["init_mode"] = init_mode or "random"
    else:
        params.pop("init_mode", None)


def _find_transform(
    ops: Sequence[dict],
    transform_type: str,
    predicate: TransformPredicate,
) -> dict | None:
    for op, params in _iter_transforms(ops, transform_type):
        if predicate(op, params):
            return params
    return None


def _configure_means_residual_partial(
    config: dict,
    *,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    ops = config["ops"]
    _replace_means_block(config, "means_residual")
    primary = _find_transform(
        ops,
        "codebook_quantize",
        lambda op, params: params.get("residual_field") == "means_residual",
    )
    residual = _find_transform(
        ops, "codebook_quantize", lambda op, params: op.get("input_fields") == ["means_residual"]
    )
    if primary is None or residual is None:
        raise ValueError("Missing means residual quantizers after replacement")
    _set_codebook_params(primary, K=None, quantizer_mode=quantizer_mode, init_mode=init_mode)
    _set_codebook_params(residual, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _configure_means_residual_native(
    config: dict,
    *,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    ops = config["ops"]
    primary = _find_transform(
        ops,
        "codebook_quantize",
        lambda _op, params: params.get("residual_field") == "means_residual",
    )
    residual_stage1 = _find_transform(
        ops,
        "codebook_quantize",
        lambda op, _params: op.get("input_fields") == ["means_residual"],
    )
    residual_stage2 = _find_transform(
        ops,
        "codebook_quantize",
        lambda op, _params: op.get("input_fields") == ["means_residual_stage2"],
    )
    if primary is None or residual_stage1 is None:
        raise ValueError("Missing means residual transforms in encoding template")
    _set_codebook_params(primary, K=None, quantizer_mode=quantizer_mode, init_mode=init_mode)
    _set_codebook_params(residual_stage1, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    if residual_stage2 is not None:
        _set_codebook_params(residual_stage2, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _configure_means_byte_split(
    config: dict,
    *,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    ops = config["ops"]
    _replace_means_block(config, "means_byte_split")
    target = _find_transform(ops, "codebook_quantize", lambda op, params: op.get("input_fields") == ["means"])
    if target is None:
        raise ValueError("Missing means byte-split quantizer after replacement")
    _set_codebook_params(target, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _configure_single_field(
    config: dict,
    *,
    attribute: str,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
    target_field: str | None = None,
) -> dict:
    ops = config["ops"]
    field_name = target_field or attribute
    target = _find_transform(ops, "codebook_quantize", lambda op, params: op.get("input_fields") == [field_name])
    if target is None:
        raise ValueError(f"Missing {attribute} codebook transform")
    _set_codebook_params(target, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _clamp_plas_min_block_size(sort_params: dict, grid_sidelen: int) -> None:
    if grid_sidelen <= 0:
        raise ValueError("grid_sidelen must be positive for PLAS sorting")
    current = sort_params.get("min_block_size")
    current_value = int(current) if current is not None else 16
    sort_params["min_block_size"] = max(1, min(current_value, grid_sidelen))


def _configure_f_rest(
    config: dict,
    *,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    ops = config["ops"]
    cluster = _find_transform(
        ops,
        "cluster",
        lambda _op, params: params.get("to_fields_with_prefix") == "f_rest_",
    )
    centroid_quantizer = _find_transform(
        ops,
        "codebook_quantize",
        lambda _op, params: _op.get("input_fields") == ["f_rest_centroids"],
    )
    sort_params = _find_transform(
        ops,
        "sort",
        lambda _op, params: params.get("to_field") == "f_rest_centroids_indices",
    )
    if cluster is None or centroid_quantizer is None:
        raise ValueError("Missing f_rest cluster or centroid quantizer transforms")
    cluster["num_clusters"] = int(K * K)
    cluster.setdefault("init_mode", "random")
    centroid_quantizer.setdefault("labels_field", "f_rest_centroids")
    if sort_params is not None:
        _clamp_plas_min_block_size(sort_params, grid_sidelen=max(1, K))
    _set_codebook_params(centroid_quantizer, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _configure_sh_band(
    config: dict,
    *,
    band: int,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    ops = config["ops"]
    prefix = f"sh{band}_"
    centroid_field = f"sh{band}_centroids"
    cluster = _find_transform(
        ops,
        "cluster",
        lambda _op, params: params.get("to_fields_with_prefix") == prefix,
    )
    centroid_quantizer = _find_transform(
        ops,
        "codebook_quantize",
        lambda _op, params: _op.get("input_fields") == [centroid_field],
    )
    sort_params = _find_transform(
        ops,
        "sort",
        lambda _op, params: params.get("to_field") == f"{prefix}centroids_indices",
    )
    if cluster is None or centroid_quantizer is None:
        raise ValueError(f"Missing sh{band} cluster or centroid quantizer transforms")
    cluster["num_clusters"] = int(K * K)
    cluster.setdefault("init_mode", "random")
    centroid_quantizer.setdefault("labels_field", centroid_field)
    if sort_params is not None:
        _clamp_plas_min_block_size(sort_params, grid_sidelen=max(1, K))
    _set_codebook_params(centroid_quantizer, K=K, quantizer_mode=quantizer_mode, init_mode=init_mode)
    return config


def _configure_attribute_codebook(
    config: dict,
    *,
    attribute: str,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    if attribute == "means_residual":
        return _configure_means_residual_partial(
            config,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute == "means_byte_split":
        return _configure_means_byte_split(
            config,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute == "f_rest":
        return _configure_f_rest(
            config,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute in {"f_dc", "scales", "opacities", "quaternions"}:
        return _configure_single_field(
            config,
            attribute=attribute,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    raise ValueError(f"Unsupported attribute '{attribute}'")


def _configure_attribute_codebook_hq(
    config: dict,
    *,
    attribute: str,
    K: int,
    quantizer_mode: str,
    init_mode: str | None,
) -> dict:
    if attribute == "means_residual":
        return _configure_means_residual_native(
            config,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute == "f_dc":
        return _configure_single_field(
            config,
            attribute=attribute,
            target_field="sh_0",
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute in {"sh1", "sh2", "sh3"}:
        band = int(attribute[2:])
        return _configure_sh_band(
            config,
            band=band,
            K=K,
            quantizer_mode=quantizer_mode,
            init_mode=init_mode,
        )

    if attribute == "means_byte_split":
        raise ValueError("means_byte_split is not supported for base format 'SOG-codebook-hq'")

    return _configure_attribute_codebook(
        config,
        attribute=attribute,
        K=K,
        quantizer_mode=quantizer_mode,
        init_mode=init_mode,
    )


def _make_profile_descriptor(
    format_name: str,
    *,
    attributes: tuple[str, ...],
    configure_attribute: ConfigureAttributeFn,
) -> ProfileDescriptor:
    format_path = PACKAGE_ROOT / "conf" / "format" / f"{format_name}.yaml"
    return ProfileDescriptor(
        format_name=format_name,
        format_path=format_path,
        attribute_choices=attributes,
        configure_attribute=configure_attribute,
        base_template=_load_yaml(format_path),
    )


PROFILE_DESCRIPTORS: dict[str, ProfileDescriptor] = {
    "SOG-codebook": _make_profile_descriptor(
        "SOG-codebook",
        attributes=(
            "means_residual",
            "means_byte_split",
            "f_dc",
            "f_rest",
            "scales",
            "opacities",
            "quaternions",
        ),
        configure_attribute=_configure_attribute_codebook,
    ),
    "SOG-codebook-hq": _make_profile_descriptor(
        "SOG-codebook-hq",
        attributes=(
            "means_residual",
            "f_dc",
            "scales",
            "opacities",
            "quaternions",
            "sh1",
            "sh2",
            "sh3",
        ),
        configure_attribute=_configure_attribute_codebook_hq,
    ),
}


def get_profile_descriptor(base_format: str) -> ProfileDescriptor:
    try:
        return PROFILE_DESCRIPTORS[base_format]
    except KeyError as exc:  # pragma: no cover - defensive guardrail
        raise ValueError(f"Unknown base format '{base_format}'") from exc


ATTRIBUTE_CHOICES = tuple(
    sorted({attribute for descriptor in PROFILE_DESCRIPTORS.values() for attribute in descriptor.attribute_choices})
)
PROFILE_CHOICES = tuple(sorted(PROFILE_DESCRIPTORS.keys()))


def _build_encoding_params(config: dict) -> EncodingParams:
    return EncodingParams(
        profile=config["profile"],
        profile_version=config["profile_version"],
        scene=copy.deepcopy(config["scene"]),
        ops=copy.deepcopy(config["ops"]),
    )


def _determine_scene_id(dataset_path: Path) -> str:
    parts = [part for part in dataset_path.parts if part]
    if len(parts) >= 2:
        return "/".join(parts[-2:])
    return parts[-1] if parts else dataset_path.name


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _write_manifest(path: Path, container: SceneContainer) -> None:
    entries = []
    for key, entry in sorted(container.manifest_items().items()):
        entries.append({
            "path": key,
            "fingerprint": entry.fingerprint,
            "size_bytes": entry.size_bytes,
        })
    payload = {
        "total_size_bytes": int(container.total_size_bytes()),
        "entries": entries,
    }
    _write_json(path, payload)


def _write_report(path: Path, report: ReportContext | None) -> None:
    if report is None or report.is_off:
        return
    _write_json(path, report.to_dict())


def _prepare_run_directory(root: Path, attribute: str, quantizer: str, init_mode: str | None, K: int) -> Path:
    parts = [attribute, quantizer]
    if quantizer == "lloyd" and init_mode is not None:
        parts.append(init_mode)
    parts.append(f"K{K}")
    run_dir = root.joinpath(*parts)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _extract_scope_and_remap(config: dict, attribute: str) -> tuple[str | None, str | None]:
    ops = config["ops"]

    def _scope_for(predicate: TransformPredicate) -> str | None:
        params = _find_transform(ops, "codebook_quantize", predicate)
        return None if params is None else params.get("codebook_scope")

    def _input_scope(field: str) -> TransformPredicate:
        def predicate(op: dict, params: dict) -> bool:
            return op.get("input_fields") == [field]

        return predicate

    scope_lookup = {
        "means_residual": _input_scope("means_residual"),
        "means_byte_split": _input_scope("means"),
        "f_rest": _input_scope("f_rest_centroids"),
    }
    if attribute.startswith("sh") and attribute[2:].isdigit():
        centroid_field = f"{attribute}_centroids"
        scope_lookup[attribute] = _input_scope(centroid_field)
    scope_predicate = scope_lookup.get(attribute, lambda op, params: op.get("input_fields") == [attribute])
    scope = _scope_for(scope_predicate)

    remap: str | None
    if attribute.startswith("means"):
        remap = "signed-log"
    elif attribute == "f_rest" or (attribute.startswith("sh") and attribute[2:].isdigit()):
        remap = None
    else:
        params = _find_transform(
            ops,
            "remapping",
            lambda op, _params: op.get("input_fields") == [attribute],
        )
        remap = params.get("method") if params is not None else None
    return scope, remap


def _encode_scene_with_retry(
    *,
    gaussians: Gaussians,
    encoding_params: EncodingParams,
    attribute: str,
    quantizer_mode: str,
    init_mode: str | None,
    K: int,
    run_dir: Path,
    report_level: str,
) -> tuple[EncodedScene, float, bool]:
    attempts = 0
    recovered = False
    while True:
        start = time.perf_counter()
        try:
            encoded_scene = encode_gaussians_to_memory(
                gaussians=gaussians,
                encoding_params=encoding_params,
                verbose=False,
                report=report_level,
                report_output_path=run_dir,
            )
        except torch.cuda.OutOfMemoryError:
            if attempts >= 1:
                LOGGER.exception(
                    "    CUDA OOM persists after cache purge (attribute=%s quantizer=%s init=%s K=%d)",
                    attribute,
                    quantizer_mode,
                    init_mode or "n/a",
                    K,
                )
                raise
            LOGGER.warning(
                "    CUDA OOM encountered (attribute=%s quantizer=%s init=%s K=%d); "
                "clearing process_operation cache and retrying once",
                attribute,
                quantizer_mode,
                init_mode or "n/a",
                K,
            )
            process_operation.cache_clear()
            torch.cuda.empty_cache()
            time.sleep(0.05)
            attempts += 1
            recovered = True
        else:
            elapsed = time.perf_counter() - start
            _write_report(run_dir / "report.json", encoded_scene.report)
            _write_manifest(run_dir / "manifest.json", encoded_scene.container)
            return encoded_scene, elapsed, recovered


def _sweep_attribute(
    *,
    attribute: str,
    quantizers: Sequence[str],
    init_modes: Sequence[str],
    sorted_k_values: Sequence[int],
    baseline_gaussians: Gaussians,
    baseline_psnr: float,
    dataset: Dataset,
    evaluation_options: EvaluationConfig,
    output_dir: Path,
    scene_id: str,
    summary_file: TextIO,
    config: AblationConfig,
    profile: ProfileDescriptor,
) -> int:
    LOGGER.info("[ffsplat] Sweeping attribute=%s", attribute)
    attribute_oom_recoveries = 0

    for quantizer_mode in quantizers:
        active_inits: Iterable[str | None] = init_modes if quantizer_mode == "lloyd" else (None,)
        for init_mode in active_inits:
            LOGGER.info("  variant quantizer=%s init=%s", quantizer_mode, init_mode or "n/a")
            prune_remaining = False
            for K in sorted_k_values:
                if prune_remaining:
                    LOGGER.debug("    skipping K=%s because branch already pruned", K)
                    continue

                template = _copy_template(profile)
                updated = profile.configure_attribute(
                    template,
                    attribute=attribute,
                    K=K,
                    quantizer_mode=quantizer_mode,
                    init_mode=init_mode,
                )
                scope, remap = _extract_scope_and_remap(updated, attribute)
                encoding_params = _build_encoding_params(updated)

                run_dir = _prepare_run_directory(output_dir, attribute, quantizer_mode, init_mode, K)
                config_yaml_path = run_dir / "encoding.yaml"
                config_yaml_path.write_text(
                    yaml.safe_dump(updated, sort_keys=False),
                    encoding="utf-8",
                )

                encoded_scene, elapsed, recovered = _encode_scene_with_retry(
                    gaussians=baseline_gaussians,
                    encoding_params=encoding_params,
                    attribute=attribute,
                    quantizer_mode=quantizer_mode,
                    init_mode=init_mode,
                    K=K,
                    run_dir=run_dir,
                    report_level=config.report_level,
                )
                if recovered:
                    attribute_oom_recoveries += 1

                compressed_gaussians = decode_gaussians(
                    encoded_scene.container,
                    "smurfx",
                    verbose=False,
                ).to("cuda")
                run = evaluate_gaussians(
                    gaussians=compressed_gaussians,
                    dataset=dataset,
                    config=evaluation_options,
                )

                metrics = {
                    "psnr": run.mean_metrics.get("psnr"),
                    "ssim": run.mean_metrics.get("ssim"),
                    "lpips": run.mean_metrics.get("lpips"),
                    "dreamsim": run.mean_metrics.get("dreamsim"),
                }
                metrics_path = run_dir / "metrics.json"
                payload = {
                    **metrics,
                    "total_bytes": int(encoded_scene.container.total_size_bytes()),
                    "elapsed_seconds": elapsed,
                }
                _write_json(metrics_path, payload)

                psnr_value = metrics.get("psnr")
                if psnr_value is None:
                    raise RuntimeError("Compressed evaluation did not produce a PSNR metric")
                psnr_drop = baseline_psnr - psnr_value
                prune_next = psnr_drop >= config.early_stop_drop
                if prune_next:
                    LOGGER.info(
                        "    pruning smaller K for attribute=%s quantizer=%s init=%s after K=%d (ΔPSNR=%.3f)",
                        attribute,
                        quantizer_mode,
                        init_mode or "n/a",
                        K,
                        psnr_drop,
                    )
                    prune_remaining = True

                summary_file.write(
                    json.dumps({
                        "scene": scene_id,
                        "attribute": attribute,
                        "K": K,
                        "quantizer_mode": quantizer_mode,
                        "init_mode": init_mode,
                        "codebook_scope": scope,
                        "remap": remap,
                        "psnr": metrics.get("psnr"),
                        "ssim": metrics.get("ssim"),
                        "lpips": metrics.get("lpips"),
                        "dreamsim": metrics.get("dreamsim"),
                        "total_bytes": payload["total_bytes"],
                        "config_path": str(config_yaml_path.resolve()),
                        "metrics_path": str(metrics_path.resolve()),
                        "elapsed_seconds": elapsed,
                        "pruned_next": prune_next,
                    })
                    + "\n"
                )
                summary_file.flush()

    return attribute_oom_recoveries


def run_codebook_ablation(config: AblationConfig) -> None:
    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    profile = get_profile_descriptor(config.base_format)
    LOGGER.info("[ffsplat] Using base format %s", profile.format_name)
    profile_attributes = set(profile.attribute_choices)
    invalid_attributes = [attribute for attribute in config.attributes if attribute not in profile_attributes]
    if invalid_attributes:
        raise ValueError(f"Attributes {invalid_attributes} are not supported by base format '{config.base_format}'")

    oom_recoveries = 0

    dataset = load_dataset(
        config.dataset_path, quiet=config.quiet, factor=config.eval_data_factor, test_every=config.test_every
    )
    evaluation_options = EvaluationConfig(
        device=config.eval_device,
        compute_lpips=config.measure_lpips,
        compute_dreamsim=config.measure_dreamsim,
        save_images=False,
        image_dir=None,
        image_name_prefix=config.renderer_label,
        image_layout="render",
        quiet=config.quiet,
    )

    baseline_gaussians = decode_gaussians(
        config.model_path,
        config.input_format,
        verbose=not config.quiet,
    ).to("cuda")
    baseline_run = evaluate_gaussians(gaussians=baseline_gaussians, dataset=dataset, config=evaluation_options)

    baseline_metrics = {
        "psnr": baseline_run.mean_metrics.get("psnr"),
        "ssim": baseline_run.mean_metrics.get("ssim"),
        "lpips": baseline_run.mean_metrics.get("lpips"),
        "dreamsim": baseline_run.mean_metrics.get("dreamsim"),
    }

    baseline_dir = output_dir / config.baseline_dirname
    _write_json(baseline_dir / "metrics.json", baseline_metrics)

    scene_id = _determine_scene_id(config.dataset_path)
    summary_path = output_dir / config.summary_name
    with summary_path.open("w", encoding="utf-8") as summary_file:
        summary_file.write(
            json.dumps({
                "scene": scene_id,
                "attribute": "baseline",
                "K": None,
                "quantizer_mode": None,
                "init_mode": None,
                "codebook_scope": None,
                "remap": None,
                "psnr": baseline_metrics.get("psnr"),
                "ssim": baseline_metrics.get("ssim"),
                "lpips": baseline_metrics.get("lpips"),
                "dreamsim": baseline_metrics.get("dreamsim"),
                "total_bytes": None,
                "config_path": None,
                "metrics_path": str((baseline_dir / "metrics.json").resolve()),
                "elapsed_seconds": 0.0,
                "pruned_next": False,
            })
            + "\n"
        )
        summary_file.flush()

        baseline_psnr = baseline_metrics["psnr"]
        if baseline_psnr is None:
            raise RuntimeError("Baseline evaluation did not produce a PSNR metric")

        sorted_k_values = sorted({int(k) for k in config.k_values}, reverse=True)
        quantizers = list(dict.fromkeys(config.quantizers))
        init_modes = list(dict.fromkeys(config.init_modes))

        for attribute in config.attributes:
            oom_recoveries += _sweep_attribute(
                attribute=attribute,
                quantizers=quantizers,
                init_modes=init_modes,
                sorted_k_values=sorted_k_values,
                baseline_gaussians=baseline_gaussians,
                baseline_psnr=baseline_psnr,
                dataset=dataset,
                evaluation_options=evaluation_options,
                output_dir=output_dir,
                scene_id=scene_id,
                summary_file=summary_file,
                config=config,
                profile=profile,
            )

    if oom_recoveries:
        LOGGER.warning(
            "[ffsplat] Cleared process_operation cache %d time(s) due to CUDA OOM during ablation",
            oom_recoveries,
        )

    cache_info = process_operation.cache_info()
    LOGGER.info(
        "[ffsplat] process_operation cache stats: maxsize=%s currsize=%d hits=%d misses=%d",
        cache_info.maxsize,
        cache_info.currsize,
        cache_info.hits,
        cache_info.misses,
    )
    if cache_info.hits == 0:
        LOGGER.warning(
            "[ffsplat] process_operation cache registered zero hits — verify caching assumptions for this run",
        )
