import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, override

import numpy as np
import torch
from plas import sort_with_plas
from torch import Tensor

from ..fields import Field
from .base import Transformation, minmax, standardize

if TYPE_CHECKING:
    from ..fields import Operation


@dataclass
class PLASConfig:
    """Configuration for PLAS sorting."""

    prune_by: str | None
    scaling_fn: str
    # activated: bool
    shuffle: bool
    improvement_break: float
    # this is not needed for plas, just to know where to store the result
    to_field: str
    weights: dict[str, float] = field(default_factory=dict)
    auto_weights: str | None = None
    min_block_size: int | None = None


class Sort(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        new_fields: dict[str, Field] = {}
        decoding_update: list[dict[str, Any]] = []

        if field_data is None:
            raise ValueError("Field data is None before sorting")
        to_field_name = params["to_field"]
        match params:
            case {"method": "lexicographic"}:
                # weight is effectively a boolean in this case
                plas_cfg = {
                    k: v for k, v in params.items() if k not in ["method", "labels", "emit_inverse", "inverse_field"]
                }
                plas_cfg["scaling_fn"] = "none"
                plas_cfg["shuffle"] = False
                plas_cfg.setdefault("improvement_break", 1e-4)
                plas_cfg.setdefault("prune_by", None)  # only reshapes to grid if not None
                preprocess_dict = PLAS.plas_preprocess(
                    plas_cfg=PLASConfig(**plas_cfg), fields=parentOp.input_fields, verbose=verbose
                )
                params_tensor = preprocess_dict["params_tensor"]
                sorted_indices = torch.tensor(
                    np.lexsort(params_tensor.permute(dims=(1, 0)).cpu().numpy()),
                    device=field_data.device,
                )

                if "labels" in params:
                    inverse_sorted_indices = torch.argsort(sorted_indices)
                    labels_name = params["labels"]
                    original_labels = input_fields[labels_name].data
                    original_labels_grid = PLAS.as_grid_img(original_labels)

                    updated_labels = inverse_sorted_indices[original_labels_grid]
                    new_fields[labels_name] = Field(updated_labels, parentOp)
                    decoding_update.append({
                        "input_fields": [labels_name],
                        "transforms": [{"flatten": {"start_dim": 0, "end_dim": 1}}],
                    })
                if "prune_by" in params:
                    sorted_indices = PLAS.as_grid_img(sorted_indices)

            case {"method": "plas"}:
                plas_cfg = {
                    k: v for k, v in params.items() if k not in ["method", "labels", "emit_inverse", "inverse_field"]
                }
                preprocess_dict = PLAS.plas_preprocess(
                    plas_cfg=PLASConfig(**plas_cfg),
                    fields=parentOp.input_fields,
                    verbose=verbose,
                )
                sorted_indices = PLAS.sort(**preprocess_dict)
                if "labels" in params:
                    labels_name = params["labels"]
                    labels_field = input_fields[labels_name].data

                    if torch.is_floating_point(labels_field):
                        raise ValueError("PLAS label remapping requires integer label tensor")

                    flat_sorted = sorted_indices.reshape(-1)

                    max_label_val = int(labels_field.max().item()) if labels_field.numel() > 0 else -1
                    if max_label_val >= flat_sorted.numel():
                        raise ValueError(
                            f"Label value {max_label_val} out of range for centroid permutation of length {flat_sorted.numel()}"
                        )

                    indices_range = torch.arange(
                        flat_sorted.numel(), device=flat_sorted.device, dtype=flat_sorted.dtype
                    )
                    inverse_sorted = torch.empty_like(flat_sorted)
                    inverse_sorted.scatter_(0, flat_sorted.to(torch.int64), indices_range)

                    remapped_labels = inverse_sorted[labels_field.to(torch.int64)]
                    remapped_labels = remapped_labels.to(labels_field.dtype)

                    new_fields[labels_name] = Field(remapped_labels, parentOp)

            case _:
                raise ValueError(f"Unknown Sort parameters: {params}")

        new_fields[to_field_name] = Field(sorted_indices, parentOp)

        if params.get("emit_inverse", False):
            inverse_field_name = params.get("inverse_field") or f"{to_field_name}_inverse"
            inverse_sorted = torch.argsort(sorted_indices.reshape(-1)).reshape(sorted_indices.shape)
            new_fields[inverse_field_name] = Field(inverse_sorted.to(sorted_indices.dtype), parentOp)

        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        method = params.get("method", "plas")
        to_field = params.get("to_field", "indices")
        if method == "lexicographic":
            return f"Sort tensors lexicographically and store ordering in {to_field}."
        return f"Sort tensors with PLAS heuristics and store ordering in {to_field}."

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        method = params.get("method", "plas")
        if method == "lexicographic":
            return "\n".join([
                "stacked = torch.stack(features, dim=-1)",
                "keys = stacked.moveaxis(-1, 0)",
                "order = torch.lexsort(keys)",
                "return order.reshape(target_shape)",
            ])
        if method == "plas":
            return "\n".join([
                "params = build_plas_features(fields, weights)",
                "scores = sort_with_plas(params)",
                "return scores.argsort(dim=-1)",
            ])
        return None

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""
        dynamic_params_config: list[dict[str, Any]] = []
        dynamic_params_config.append({
            "label": "method",
            "type": "dropdown",
            "values": ["lexicographic", "plas"],
        })
        if params.get("method") == "plas":
            dynamic_params_config.extend(PLAS.get_dynamic_params(params))

        if params.get("method") == "plas":
            params.setdefault("auto_weights", "none")
            dynamic_params_config.append({
                "label": "auto_weights",
                "type": "dropdown",
                "values": ["none", "per_channel"],
            })
            params.setdefault("emit_inverse", False)
            dynamic_params_config.append({
                "label": "emit_inverse",
                "type": "bool",
            })
            dynamic_params_config.append({
                "label": "inverse_field",
                "type": "text",
            })
            params.setdefault("min_block_size", 16)
            dynamic_params_config.append({
                "label": "min_block_size",
                "type": "number",
                "min": 2,
                "max": 64,
                "step": 2,
                "dtype": int,
            })

        weight_config: list[dict[str, Any]] = []

        for field_name in list(params["weights"].keys()):
            weight_config.append({
                "label": field_name,
                "type": "number",
                "min": 0.0,
                "max": 1.0,
                "step": 0.05,
                "dtype": float,
            })
        dynamic_params_config.append({
            "label": "weights",
            "type": "heading",
            "params": weight_config,
        })

        return dynamic_params_config

    @staticmethod
    def emit_stats(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        if level == "off":
            return None
        to_field_name = params.get("to_field")
        if to_field_name is None:
            return None
        result_field = outputs.get(to_field_name)
        if result_field is None:
            return None
        data = result_field.data
        if data.numel() == 0:
            return None
        flat = data.reshape(-1).to(torch.int64)
        baseline = torch.arange(flat.numel(), device=flat.device, dtype=torch.int64)
        displacement = (flat - baseline).abs().to(torch.float32)
        stats: dict[str, Any] = {
            "method": params.get("method", "unknown"),
            "num_elements": int(flat.numel()),
            "mean_shift": float(displacement.mean().item()),
            "max_shift": float(displacement.max().item()),
        }
        if data.ndim > 1:
            stats["grid_shape"] = list(data.shape)
        if level == "full":
            stats["shift_std"] = float(displacement.std(unbiased=False).item())
        return stats


class PLAS:
    @staticmethod
    def as_grid_img(tensor: Tensor) -> Tensor:
        num_primitives = tensor.shape[0]
        grid_sidelen = int(math.sqrt(num_primitives))
        if grid_sidelen * grid_sidelen != num_primitives:
            raise ValueError(
                f"Number of primitives {num_primitives} is not a perfect square. Cannot reshape to grid image."
            )
        tensor = tensor.reshape(grid_sidelen, grid_sidelen, *tensor.shape[1:])
        return tensor

    @staticmethod
    def primitive_filter_pruning_to_square_shape(data: Tensor) -> Tensor | None:
        """Returning None indicates that no primitives need to be pruned"""
        num_primitives = data.shape[0]

        grid_sidelen = int(math.sqrt(num_primitives))
        num_to_remove = num_primitives - grid_sidelen * grid_sidelen

        if num_to_remove == 0:
            return None

        # always printed: the format changes the number of Gaussians
        print(f"Keeping {grid_sidelen**2} of {num_primitives} Gaussians to fit a {grid_sidelen}x{grid_sidelen} grid")

        _, keep_indices = torch.topk(data.squeeze(), k=grid_sidelen * grid_sidelen)
        sorted_keep_indices = torch.sort(keep_indices)[0]
        return sorted_keep_indices

    @staticmethod
    def _normalization_fn(mode: str) -> Callable[[Tensor], Tensor]:
        match mode:
            case "standardize":
                return standardize
            case "minmax":
                return minmax
            case "none":
                return lambda x: x
            case _:
                raise ValueError(f"Unsupported scaling function: {mode}")

    @staticmethod
    def _attr_getter(fields: dict[str, Field], primitive_filter: Tensor | None) -> Callable[[str], Tensor]:
        if primitive_filter is None:
            return lambda name: fields[name].data
        return lambda name: fields[name].data[primitive_filter]

    @staticmethod
    def _collect_normalized_fields(
        *,
        plas_cfg: PLASConfig,
        attr_getter: Callable[[str], Tensor],
        normalization_fn: Callable[[Tensor], Tensor],
    ) -> dict[str, Tensor]:
        normalized_fields: dict[str, Tensor] = {}
        for attr_name, attr_weight in plas_cfg.weights.items():
            if attr_weight <= 0:
                continue
            attr_tensor = attr_getter(attr_name).to(torch.float32)
            normalized_fields[attr_name] = normalization_fn(attr_tensor).flatten(start_dim=1)
        return normalized_fields

    @staticmethod
    def _compute_effective_weights(*, plas_cfg: PLASConfig, normalized_fields: dict[str, Tensor]) -> dict[str, float]:
        auto_mode = (plas_cfg.auto_weights or "none").lower()
        effective_weights: dict[str, float] = {}
        for attr_name, normalized in normalized_fields.items():
            base_weight = plas_cfg.weights.get(attr_name, 0.0)
            if base_weight <= 0:
                continue
            if auto_mode == "per_channel":
                feature_count = normalized.shape[1]
                if feature_count <= 0:
                    raise ValueError("auto_weights 'per_channel' requires tensors with non-empty flattened width")
                effective_weights[attr_name] = base_weight / math.sqrt(float(feature_count))
            elif auto_mode in {"", "none"}:
                effective_weights[attr_name] = base_weight
            else:
                raise ValueError(f"Unsupported auto_weights mode '{plas_cfg.auto_weights}' for PLAS")
        return effective_weights

    @staticmethod
    def _assemble_params_tensor(*, normalized_fields: dict[str, Tensor], effective_weights: dict[str, float]) -> Tensor:
        params_to_sort: list[Tensor] = []
        for attr_name, normalized in normalized_fields.items():
            weight = effective_weights.get(attr_name)
            if weight is None or weight <= 0:
                continue
            params_to_sort.append(normalized * weight)
        if not params_to_sort:
            raise ValueError("PLAS sorting requires at least one attribute with positive weight")
        return torch.cat(params_to_sort, dim=1)

    @staticmethod
    def plas_preprocess(plas_cfg: PLASConfig, fields: dict[str, Field], verbose: bool) -> dict[str, Any]:
        if plas_cfg.prune_by is not None:
            primitive_filter = PLAS.primitive_filter_pruning_to_square_shape(fields[plas_cfg.prune_by].data)
        else:
            primitive_filter = None

        normalization_fn = PLAS._normalization_fn(plas_cfg.scaling_fn)
        attr_getter = PLAS._attr_getter(fields, primitive_filter)
        normalized_fields = PLAS._collect_normalized_fields(
            plas_cfg=plas_cfg,
            attr_getter=attr_getter,
            normalization_fn=normalization_fn,
        )
        effective_weights = PLAS._compute_effective_weights(plas_cfg=plas_cfg, normalized_fields=normalized_fields)
        params_tensor = PLAS._assemble_params_tensor(
            normalized_fields=normalized_fields, effective_weights=effective_weights
        )

        if plas_cfg.shuffle:  # draws from the generators seeded for this operation
            shuffled_indices = torch.randperm(params_tensor.shape[0], device=params_tensor.device)
            params_tensor = params_tensor[shuffled_indices]
        else:
            shuffled_indices = None

        return {
            "plas_cfg": plas_cfg,
            "params_tensor": params_tensor,
            "shuffled_indices": shuffled_indices,
            "primitive_filter": primitive_filter,
            "verbose": verbose,
        }

    @staticmethod
    def sort(
        plas_cfg: PLASConfig,
        params_tensor: Tensor,
        shuffled_indices: Tensor | None,
        primitive_filter: Tensor | None,
        verbose: bool,
    ) -> Tensor:
        grid_to_sort = PLAS.as_grid_img(params_tensor).permute(2, 0, 1)
        min_block_size = int(plas_cfg.min_block_size) if plas_cfg.min_block_size is not None else 16

        _, sorted_indices_ret = sort_with_plas(
            grid_to_sort,
            min_block_size=min_block_size,
            improvement_break=float(plas_cfg.improvement_break),
            verbose=verbose,
        )

        sorted_indices: Tensor = sorted_indices_ret.squeeze(0).to(params_tensor.device)

        if plas_cfg.shuffle and shuffled_indices is not None:
            flat_indices = sorted_indices.flatten()
            unshuffled_flat_indices = shuffled_indices[flat_indices]
            sorted_indices = unshuffled_flat_indices.reshape(sorted_indices.shape)

        if primitive_filter is not None:
            return primitive_filter[sorted_indices]

        return sorted_indices

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""

        scaling_functions = ["standardize", "minmax", "none"]

        dynamic_params_config: list[dict[str, Any]] = []

        params.setdefault("scaling_fn", "standardize")
        params.setdefault("shuffle", True)
        params.setdefault("improvement_break", 1e-4)
        dynamic_params_config.append({
            "label": "scaling_fn",
            "type": "dropdown",
            "values": scaling_functions,
        })
        dynamic_params_config.append({
            "label": "shuffle",
            "type": "bool",
        })
        dynamic_params_config.append({
            "label": "improvement_break",
            "type": "number",
            "min": -7,
            "max": -1,
            "step": 1,
            "dtype": int,
            "mapping": lambda x: 10**x,
            "inverse_mapping": lambda x: np.log10(x),
        })

        return dynamic_params_config
