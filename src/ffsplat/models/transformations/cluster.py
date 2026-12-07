import math
from typing import TYPE_CHECKING, Any, cast, override

import cupy
import numpy as np
import torch

from ...utils.cluster_count import resolve_square_cluster_count_from_divisor
from ..fields import Field
from ..quaternions import canonicalize_quat_wxyz
from .base import Transformation

if TYPE_CHECKING:
    from ..fields import Operation


class Cluster(Transformation):
    @staticmethod
    def _resolve_active_count(params: dict[str, Any], *, input_fields: dict[str, Field], fallback: int) -> int:
        mask_field = params.get("active_mask_field", "active_mask")
        if isinstance(mask_field, str) and mask_field in input_fields:
            mask = input_fields[mask_field].data
            return int((mask != 0).sum().item())
        return int(fallback)

    @staticmethod
    def _resolve_cluster_field(params: dict[str, Any], *, input_fields: dict[str, Field]) -> str:
        mask_field = params.get("active_mask_field", "active_mask")
        if isinstance(mask_field, str):
            for field_name in input_fields:
                if field_name != mask_field:
                    return field_name
        return next(iter(input_fields.keys()))

    @staticmethod
    def _resolve_num_clusters(params: dict[str, Any], *, num_primitives: int) -> int:
        num_clusters = params.get("num_clusters")
        cluster_divisor = params.get("cluster_divisor")
        if num_clusters is not None and cluster_divisor is not None:
            raise ValueError("cluster transform expects exactly one of num_clusters or cluster_divisor")
        if cluster_divisor is not None:
            min_clusters = params.get("min_clusters")
            max_clusters = params.get("max_clusters")
            resolved = resolve_square_cluster_count_from_divisor(
                num_primitives=int(num_primitives),
                cluster_divisor=int(cluster_divisor),
                min_clusters=None if min_clusters is None else int(min_clusters),
                max_clusters=None if max_clusters is None else int(max_clusters),
                side_multiple=8,
            )
            return resolved
        if num_clusters is None:
            raise ValueError("cluster transform expects one of num_clusters or cluster_divisor")
        return int(num_clusters)

    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = Cluster._resolve_cluster_field(params, input_fields=input_fields)
        field_data = input_fields[field_name].data

        new_fields: dict[str, Field] = {}
        decoding_update: list[dict[str, Any]] = []
        method = params.get("method")
        if method != "kmeans":
            raise ValueError(f"Unknown clustering method: {method}")

        distance = str(params.get("distance", "euclidean"))
        to_fields_with_prefix = str(params.get("to_fields_with_prefix", "cluster_"))
        init_mode = str(params.get("init_mode", "random"))

        num_primitives = Cluster._resolve_active_count(
            params,
            input_fields=input_fields,
            fallback=int(field_data.shape[0]),
        )
        num_clusters = Cluster._resolve_num_clusters(params, num_primitives=num_primitives)

        if field_data.is_cuda:
            device_index = field_data.device.index or 0
            cupy.cuda.Device(device_index).use()
            cupy.cuda.runtime.setDevice(device_index)

        if num_clusters > field_data.shape[0]:
            # fewer samples than a fixed num_clusters: the largest square count that fits (the codebook formats sort
            # their centroids on a square grid)
            num_clusters = math.isqrt(int(field_data.shape[0])) ** 2
        if not torch.isfinite(field_data).all():
            raise ValueError("KMeans input contains NaNs or Infs")

        from ..kmeans import KMeans  # torchpq needs a CUDA device at import

        kmeans = KMeans(n_clusters=num_clusters, distance=distance, init_mode=init_mode, verbose=verbose)
        labels = kmeans.fit(field_data.permute(1, 0).contiguous())
        centroids = cast(torch.Tensor, kmeans.centroids).permute(1, 0)
        new_fields[f"{to_fields_with_prefix}labels"] = Field(labels, parentOp)
        new_fields[f"{to_fields_with_prefix}centroids"] = Field(centroids, parentOp)
        decoding_update.append({
            "input_fields": [f"{to_fields_with_prefix}labels", f"{to_fields_with_prefix}centroids"],
            "transforms": [
                {
                    "lookup": {
                        "labels": f"{to_fields_with_prefix}labels",
                        "table": f"{to_fields_with_prefix}centroids",
                        "to_field": field_name,
                    }
                }
            ],
        })
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = "tensor" if not inputs else Cluster._resolve_cluster_field(params, input_fields=inputs)
        num_clusters = params.get("num_clusters") if params.get("cluster_divisor") is None else "dynamic"
        prefix = params.get("to_fields_with_prefix", "cluster_")
        return f"Run K-Means on {field_name} into {num_clusters} clusters -> {prefix}labels/centroids."

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        num_clusters = params.get("num_clusters", "k")
        lines = [
            f"kmeans = KMeans(n_clusters={num_clusters}, distance=params['distance'])",
            "labels = kmeans.fit(samples)",
            "centroids = kmeans.centroids",
            "return labels, centroids",
        ]
        return "\n".join(lines)

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""
        dynamic_params_config: list[dict[str, Any]] = []
        default_mode = "divisor" if "cluster_divisor" in params else "num_clusters"
        params.setdefault("count_mode", default_mode)
        dynamic_params_config.append({
            "label": "count_mode",
            "type": "dropdown",
            "values": ["num_clusters", "divisor"],
        })
        if params.get("count_mode") == "divisor":
            params.pop("num_clusters", None)
            params.setdefault("cluster_divisor", 8)
            dynamic_params_config.append({
                "label": "cluster_divisor",
                "type": "number",
                "min": 1,
                "max": 64,
                "step": 1,
                "dtype": int,
            })
            dynamic_params_config.append({
                "label": "min_clusters",
                "type": "number",
                "min": 1,
                "max": 65536,
                "step": 1,
                "dtype": int,
            })
            params.setdefault("max_clusters", 65536)
            dynamic_params_config.append({
                "label": "max_clusters",
                "type": "number",
                "min": 1,
                "max": 65536,
                "step": 1,
                "dtype": int,
            })
        else:
            params.pop("cluster_divisor", None)
            dynamic_params_config.append({
                "label": "#clusters",
                "type": "number",
                "min": 1,
                "max": 16,
                "step": 1,
                "dtype": int,
                "set": "num_clusters",
                "mapping": lambda x: 2**x,
                "inverse_mapping": lambda x: np.log2(x),
            })
        dynamic_params_config.append({
            "label": "distance",
            "type": "dropdown",
            "values": ["euclidean", "manhattan"],
        })
        params.setdefault("init_mode", "random")
        dynamic_params_config.append({
            "label": "init_mode",
            "type": "dropdown",
            "values": ["random", "kmeans++"],
        })

        return dynamic_params_config

    @staticmethod
    def _emit_codebook_stats_impl(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        if level == "off":
            return None
        if params.get("method") != "kmeans":
            return None
        prefix = params.get("to_fields_with_prefix", "")
        labels_field = outputs.get(f"{prefix}labels")
        if labels_field is None:
            return None
        labels = labels_field.data.to(torch.int64)
        if labels.numel() == 0:
            return None
        num_clusters = int(params.get("num_clusters", 0) or labels.max().item() + 1)
        counts = torch.bincount(labels.flatten(), minlength=num_clusters)
        total_clusters = int(counts.numel())
        sample_count = int(counts.sum().item())
        mean_size = float(counts.float().mean().item())
        median_size = float(counts.float().median().item())
        stats: dict[str, Any] = {
            "method": "kmeans",
            "num_clusters": num_clusters,
            "distance": params.get("distance", "euclidean"),
            "init_mode": params.get("init_mode", "random"),
            "empty_clusters": int((counts == 0).sum().item()),
            "min_cluster_size": int(counts.min().item()),
            "max_cluster_size": int(counts.max().item()),
            "mean_cluster_size": mean_size,
            "median_cluster_size": median_size,
            "total_clusters": total_clusters,
            "sample_count": sample_count,
        }
        if level == "full":
            min_count = int(counts.min().item())
            max_count = int(counts.max().item())
            size_freq = torch.bincount(counts, minlength=max_count + 1)
            nonzero_span = size_freq.nonzero(as_tuple=False)
            if nonzero_span.numel() == 0:
                edges = torch.tensor([min_count, max_count + 1], dtype=torch.float32)
                histogram = torch.tensor([counts.numel()], dtype=torch.float32)
            else:
                min_size = int(nonzero_span.min().item())
                max_size = int(nonzero_span.max().item())
                relevant_freq = size_freq[min_size : max_size + 1]
                edges = torch.arange(min_size, max_size + 2, dtype=torch.float32)
                histogram = relevant_freq.to(torch.float32)
            stats["cluster_histogram"] = {
                "edges": edges.tolist(),
                "counts": histogram.tolist(),
                "range_min": float(edges[0]),
                "range_max": float(edges[-1]),
                "total": total_clusters,
            }
        return stats


def _resolve_component_dim(tensor: torch.Tensor, component_dim: int) -> int:
    resolved = component_dim if component_dim >= 0 else tensor.ndim + component_dim
    if resolved < 0 or resolved >= tensor.ndim:
        raise ValueError(f"Invalid component_dim {component_dim} for tensor with rank {tensor.ndim}")
    return resolved


def _sort_scalar_codebook(
    labels: torch.Tensor, codebook: torch.Tensor, component_dim: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Sort scalar codebook by value and update labels accordingly.

    Args:
        labels: Label tensor of shape matching the codebook's component structure
        codebook: Codebook tensor of shape (num_components, num_codewords)
        component_dim: Dimension along which components are organized (default: 0)

    Returns:
        Tuple of (sorted_labels, sorted_codebook)
    """
    num_components = codebook.shape[component_dim]
    num_codewords = codebook.shape[1] if component_dim == 0 else codebook.shape[0]

    # Shared-codebook fast path: single codebook row applied to multiple label components.
    if component_dim == 0 and num_components == 1 and labels.shape[0] != 1:
        sort_perm = torch.argsort(codebook[0, :])
        sorted_codebook = codebook.clone()
        sorted_codebook[0, :] = codebook[0, sort_perm]
        inverse_perm = torch.empty_like(sort_perm)
        inverse_perm[sort_perm] = torch.arange(num_codewords, device=sort_perm.device, dtype=sort_perm.dtype)
        sorted_labels = inverse_perm[labels.to(torch.int64)]
        return sorted_labels, sorted_codebook

    # Sort each component's codebook independently
    sorted_codebook_rows: list[torch.Tensor] = []
    sorted_labels_chunks: list[torch.Tensor] = []

    for comp_idx in range(num_components):
        # Get this component's codebook and labels
        if component_dim == 0:
            comp_codebook = codebook[comp_idx, :]
            comp_labels = labels[comp_idx, :]
        else:
            comp_codebook = codebook[:, comp_idx]
            comp_labels = labels[:, comp_idx]

        # Sort codebook by value and get permutation
        sort_perm = torch.argsort(comp_codebook)
        sorted_comp_codebook = comp_codebook[sort_perm]

        # Create inverse permutation: inverse_perm[old_idx] = new_idx
        inverse_perm = torch.empty_like(sort_perm)
        inverse_perm[sort_perm] = torch.arange(num_codewords, device=sort_perm.device, dtype=sort_perm.dtype)

        # Update labels using inverse permutation
        sorted_comp_labels = inverse_perm[comp_labels.to(torch.int64)]

        sorted_codebook_rows.append(sorted_comp_codebook)
        sorted_labels_chunks.append(sorted_comp_labels)

    # Stack back into original shape
    if component_dim == 0:
        sorted_codebook = torch.stack(sorted_codebook_rows, dim=0)
        sorted_labels = torch.stack(sorted_labels_chunks, dim=0)
    else:
        sorted_codebook = torch.stack(sorted_codebook_rows, dim=1)
        sorted_labels = torch.stack(sorted_labels_chunks, dim=1)

    return sorted_labels, sorted_codebook


def _fit_scalar_kmeans(
    values: torch.Tensor,
    *,
    clusters: int,
    distance: str,
    n_redo: int,
    max_iter: int,
    tol: float,
    init_mode: str,
    verbose: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.ndim != 1:
        raise ValueError("codebook_quantize expects 1-D component slices")
    if values.numel() == 0:
        raise ValueError("codebook_quantize cannot operate on empty component slices")

    device = values.device
    device_index = device.index or 0
    cupy.cuda.Device(device_index).use()
    cupy.cuda.runtime.setDevice(device_index)

    from ..kmeans import KMeans  # torchpq needs a CUDA device at import

    kmeans = KMeans(
        n_clusters=clusters,
        n_redo=int(n_redo),
        max_iter=int(max_iter),
        tol=float(tol),
        distance=distance,
        init_mode=init_mode,
        verbose=int(verbose),
    )

    labels = kmeans.fit(values.unsqueeze(0).contiguous())
    centroids = cast(torch.Tensor, kmeans.centroids).squeeze(0)
    return labels.to(torch.int64), centroids.to(torch.float32)


def _reconstruct_from_codebook(
    *,
    labels: torch.Tensor,
    codebook: torch.Tensor,
    component_dim: int,
    scope: str,
) -> torch.Tensor:
    moved_labels = torch.movedim(labels.to(torch.int64), component_dim, 0)
    num_components = moved_labels.shape[0]
    codewords = codebook.shape[1]

    if scope == "per_component":
        if codebook.shape[0] != num_components:
            raise ValueError("codebook rows must match component count in per_component mode")
        expanded = codebook
    else:
        if codebook.shape[0] != 1:
            raise ValueError("shared_across_components expects a single-row codebook")
        expanded = codebook.expand(num_components, codewords)

    gather_indices = moved_labels.reshape(num_components, -1)
    reconstructed = torch.gather(expanded, 1, gather_indices).reshape_as(moved_labels)
    return torch.movedim(reconstructed, 0, component_dim)


def _normalize_unit_sphere(data: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Project onto the unit sphere; for quaternions enforce w>=0 (wxyz)."""
    if data.shape[dim] > 3:
        return canonicalize_quat_wxyz(data, dim=dim)
    eps = torch.finfo(data.dtype).eps
    norms = torch.linalg.norm(data, dim=dim, keepdim=True).clamp_min(eps)
    return data / norms


class CodebookQuantize(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields
        if len(input_fields) != 1:
            raise ValueError("codebook_quantize expects exactly one input field")

        field_name = next(iter(input_fields))
        field_data = input_fields[field_name].data
        if field_data.dtype != torch.float32:
            raise ValueError("codebook_quantize requires float32 input")

        if "K" not in params:
            raise ValueError("codebook_quantize requires parameter 'K'")
        k = int(params["K"])
        if k < 1 or k > 256:
            raise ValueError(f"codebook_quantize expects 1 <= K <= 256, received {k}")

        quantizer_mode = params.get("quantizer_mode", "lloyd")
        params.setdefault("quantizer_mode", quantizer_mode)
        if quantizer_mode not in {"lloyd", "uniform"}:
            raise ValueError(f"Unsupported quantizer_mode '{quantizer_mode}'")

        component_dim_param = params["component_dim"]
        component_dim = _resolve_component_dim(field_data, int(component_dim_param))
        scope = params.get("codebook_scope", "per_component")
        if scope not in {"per_component", "shared_across_components"}:
            raise ValueError(f"Unsupported codebook_scope '{scope}'")
        normalize_unit_sphere = bool(params.get("normalize_unit_sphere", False))
        emit_residual = bool(params.get("emit_residual", False))
        accumulate_to_field = params.get("accumulate_to_field")
        if accumulate_to_field is not None and not isinstance(accumulate_to_field, str):
            raise ValueError("accumulate_to_field must be a string when provided")

        distance = params.get("distance", "euclidean")
        n_redo = int(params.get("n_redo", 1))
        max_iter = int(params.get("max_iter", 100))
        tol = float(params.get("tol", 1e-4))
        init_mode = params.get("init_mode", "random")
        params.setdefault("init_mode", init_mode)
        verbose_kmeans = bool(params.get("kmeans_verbose", False)) or bool(params.get("verbose", False))

        moved = torch.movedim(field_data, component_dim, 0)
        num_components = moved.shape[0]
        flattened = moved.reshape(num_components, -1)
        if flattened.shape[1] == 0:
            raise ValueError("codebook_quantize received tensors with zero samples per component")

        if quantizer_mode == "lloyd":
            if scope == "per_component":
                labels_chunks = []
                codebook_rows = []
                for idx in range(num_components):
                    values = flattened[idx]
                    if torch.unique(values).numel() < k:
                        raise ValueError(
                            f"Component {idx} has fewer unique values than K={k}; adjust preprocessing or K"
                        )
                    labels_row, centroids_row = _fit_scalar_kmeans(
                        values,
                        clusters=k,
                        distance=distance,
                        n_redo=n_redo,
                        max_iter=max_iter,
                        tol=tol,
                        init_mode=init_mode,
                        verbose=verbose_kmeans,
                    )
                    labels_chunks.append(labels_row)
                    codebook_rows.append(centroids_row)
                labels_tensor = torch.stack(labels_chunks, dim=0)
                codebook_tensor = torch.stack(codebook_rows, dim=0)
            else:
                flattened_values = flattened.reshape(-1)
                if torch.unique(flattened_values).numel() < k:
                    raise ValueError(f"Tensor has fewer unique values than K={k}; adjust preprocessing or K")
                labels_flat, centroids = _fit_scalar_kmeans(
                    flattened_values,
                    clusters=k,
                    distance=distance,
                    n_redo=n_redo,
                    max_iter=max_iter,
                    tol=tol,
                    init_mode=init_mode,
                    verbose=verbose_kmeans,
                )
                labels_tensor = labels_flat.view(num_components, -1)
                codebook_tensor = centroids.unsqueeze(0)
        else:  # quantizer_mode == "uniform"
            if scope == "per_component":
                labels_chunks = []
                codebook_rows = []
                eps = torch.finfo(torch.float32).eps
                for idx in range(num_components):
                    values = flattened[idx]
                    min_val = values.min()
                    max_val = values.max()
                    if k == 1:
                        codebook_row = min_val.unsqueeze(0).to(torch.float32)
                        labels_row = torch.zeros_like(values, dtype=torch.int64)
                    else:
                        range_val = max_val - min_val
                        if abs(float(range_val.item())) < eps:
                            codebook_row = torch.full((k,), min_val.item(), device=values.device, dtype=torch.float32)
                            labels_row = torch.zeros_like(values, dtype=torch.int64)
                        else:
                            normalized = ((values - min_val) / range_val).clamp(0.0, 1.0)
                            labels_row = torch.round(normalized * (k - 1)).to(torch.int64)
                            labels_row = labels_row.clamp(0, k - 1)
                            codebook_row = torch.linspace(0.0, 1.0, steps=k, device=values.device, dtype=torch.float32)
                            codebook_row = codebook_row * range_val + min_val
                    labels_chunks.append(labels_row)
                    codebook_rows.append(codebook_row.to(torch.float32))
                labels_tensor = torch.stack(labels_chunks, dim=0)
                codebook_tensor = torch.stack(codebook_rows, dim=0)
            else:
                flattened_values = flattened.reshape(-1)
                min_val = flattened_values.min()
                max_val = flattened_values.max()
                eps = torch.finfo(torch.float32).eps
                if k == 1:
                    codebook = min_val.unsqueeze(0).to(torch.float32)
                    labels = torch.zeros_like(flattened_values, dtype=torch.int64)
                else:
                    range_val = max_val - min_val
                    if abs(float(range_val.item())) < eps:
                        codebook = torch.full((k,), min_val.item(), device=flattened_values.device, dtype=torch.float32)
                        labels = torch.zeros_like(flattened_values, dtype=torch.int64)
                    else:
                        normalized = ((flattened_values - min_val) / range_val).clamp(0.0, 1.0)
                        labels = torch.round(normalized * (k - 1)).to(torch.int64)
                        labels = labels.clamp(0, k - 1)
                        codebook = torch.linspace(
                            0.0, 1.0, steps=k, device=flattened_values.device, dtype=torch.float32
                        )
                        codebook = codebook * range_val + min_val
                labels_tensor = labels.view(num_components, -1)
                codebook_tensor = codebook.unsqueeze(0).to(torch.float32)

        # Sort codebook if requested (for binary search encoding and better compression)
        sort_codebook_param = params.get("sort_codebook")
        if sort_codebook_param is None:
            sort_codebook = params.get("quantizer_mode", "lloyd") != "uniform"
        else:
            sort_codebook = bool(sort_codebook_param)
        if sort_codebook:
            labels_tensor, codebook_tensor = _sort_scalar_codebook(labels_tensor, codebook_tensor, component_dim=0)

        labels_tensor = torch.movedim(labels_tensor.reshape_as(moved), 0, component_dim)
        max_index = int(labels_tensor.max().item()) if labels_tensor.numel() else -1
        min_index = int(labels_tensor.min().item()) if labels_tensor.numel() else 0
        if max_index >= k or min_index < 0:
            raise ValueError("codebook_quantize produced label indices outside [0, K)")

        residual_field_name: str | None = None
        residual_field: Field | None = None
        if emit_residual:
            residual_field_name = params.get("residual_field", f"{field_name}_residual")
            if not isinstance(residual_field_name, str) or not residual_field_name:
                raise ValueError("residual_field must be a non-empty string when emit_residual is enabled")
            if residual_field_name == field_name:
                raise ValueError("residual_field must differ from the source field when emit_residual is enabled")
            reconstructed = _reconstruct_from_codebook(
                labels=labels_tensor.to(torch.int64),
                codebook=codebook_tensor,
                component_dim=component_dim,
                scope=scope,
            ).to(torch.float32)
            if normalize_unit_sphere:
                reconstructed = _normalize_unit_sphere(reconstructed, dim=component_dim)
            residual_tensor = field_data - reconstructed
            residual_field = Field(residual_tensor.to(torch.float32), parentOp)

        labels_uint8 = labels_tensor.to(torch.uint8)

        labels_field_name = params.get("labels_field", f"{field_name}_labels")
        codebook_field_name = params.get("codebook_field", f"{field_name}_codebook")

        label_field = Field(labels_uint8, parentOp)
        new_fields: dict[str, Field] = {field_name: label_field}
        new_fields[labels_field_name] = label_field
        new_fields[codebook_field_name] = Field(codebook_tensor, parentOp)
        if residual_field_name is not None and residual_field is not None:
            new_fields[residual_field_name] = residual_field

        combine_entry: dict[str, Any] | None = None
        if accumulate_to_field is not None:
            if not accumulate_to_field:
                raise ValueError("accumulate_to_field must be a non-empty string when provided")
            if emit_residual:
                if residual_field_name is None or residual_field is None:
                    raise ValueError("emit_residual requires residual_field to construct accumulation decode path")
                if accumulate_to_field == residual_field_name:
                    raise ValueError(
                        "accumulate_to_field must differ from residual_field when emit_residual is enabled"
                    )
                combine_entry = {
                    "input_fields": [accumulate_to_field, residual_field_name],
                    "transforms": [
                        {
                            "combine": {
                                "method": "sum",
                                "to_field": accumulate_to_field,
                            }
                        }
                    ],
                }
            else:
                raise ValueError("accumulate_to_field is only supported when emit_residual is enabled")

        # Build decode transforms
        lookup_params: dict[str, Any] = {
            "labels": labels_field_name,
            "table": codebook_field_name,
            "to_field": field_name,
            "component_dim": component_dim,
            "codebook_scope": scope,
            "reshape_labels_before_lookup": list(field_data.shape)
            if (num_components == 1 and component_dim == field_data.ndim - 1)
            else None,
        }
        if normalize_unit_sphere:
            lookup_params["normalize_unit_sphere"] = True

        decode_transforms: list[dict[str, Any]] = [{"lookup": lookup_params}]

        decoding_update = [
            {
                "input_fields": [labels_field_name, codebook_field_name],
                "transforms": decode_transforms,
            }
        ]

        if combine_entry is not None:
            # Insert at the beginning so that after reverse_ops() the lookup executes before the sum.
            decoding_update.insert(0, combine_entry)

        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        k = params.get("K")
        scope = params.get("codebook_scope", "per_component")
        comp_dim = params.get("component_dim")
        return f"Quantize {field_name} into {k} codes along dim {comp_dim} using {scope} codebooks."

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        k = params.get("K", "K")
        comp_dim = params.get("component_dim", 0)
        lines = [
            f"components = tensor.movedim({comp_dim}, 0)",
            "flat = components.reshape(components.shape[0], -1)",
            f"codebook = train_quantizer(flat, K={k})",
            "labels = assign(flat, codebook)",
            "quantized = codebook[labels]",
        ]
        if params.get("emit_residual"):
            lines.append("residual = components - quantized")
        lines.append("return labels.view_as(components), codebook")
        return "\n".join(lines)

    @staticmethod
    def _emit_codebook_stats_impl(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        if level == "off":
            return None
        input_field_name = next(iter(inputs), None)
        if input_field_name is None:
            return None

        original = inputs[input_field_name].data
        labels_field_name = params.get("labels_field", f"{input_field_name}_labels")
        codebook_field_name = params.get("codebook_field", f"{input_field_name}_codebook")
        labels_field = outputs.get(labels_field_name) or outputs.get(input_field_name)
        codebook_field = outputs.get(codebook_field_name)
        if labels_field is None or codebook_field is None:
            return None

        component_dim = _resolve_component_dim(original, int(params["component_dim"]))
        scope = params.get("codebook_scope", "per_component")
        if scope not in {"per_component", "shared_across_components"}:
            return None
        k = int(params["K"])
        normalize_unit_sphere = bool(params.get("normalize_unit_sphere", False))
        quantizer_mode = params.get("quantizer_mode", "lloyd")

        reconstructed = _reconstruct_from_codebook(
            labels=labels_field.data,
            codebook=codebook_field.data,
            component_dim=component_dim,
            scope=scope,
        )
        if normalize_unit_sphere:
            reconstructed = _normalize_unit_sphere(reconstructed, dim=component_dim)

        moved_original = torch.movedim(original.to(torch.float32), component_dim, 0)
        moved_recon = torch.movedim(reconstructed.to(torch.float32), component_dim, 0)
        moved_labels = torch.movedim(labels_field.data.to(torch.int64), component_dim, 0)

        num_components = moved_original.shape[0]
        flat_original = moved_original.reshape(num_components, -1)
        flat_recon = moved_recon.reshape(num_components, -1)
        error = flat_original - flat_recon
        mse = (error**2).mean(dim=1)
        component_range = flat_original.max(dim=1).values - flat_original.min(dim=1).values
        codebook_tensor_cpu = codebook_field.data.detach().to("cpu")
        codebook_values: list[list[float]] = []
        for idx in range(codebook_tensor_cpu.shape[0]):
            codebook_values.append([float(value) for value in codebook_tensor_cpu[idx].tolist()])

        psnr_values: list[float] = []
        for idx in range(num_components):
            mse_val = float(mse[idx].item())
            dynamic_range = float(component_range[idx].item())
            if mse_val <= 0.0:
                psnr_values.append(float("inf"))
            else:
                peak = max(dynamic_range, 1e-12)
                psnr_values.append(20.0 * math.log10(peak) - 10.0 * math.log10(mse_val))

        counts_total = torch.bincount(labels_field.data.reshape(-1).to(torch.int64), minlength=k)
        dead_codes_total = int((counts_total == 0).sum().item())
        utilization = 1.0 - dead_codes_total / k

        labels_bytes = int(labels_field.data.element_size() * labels_field.data.numel())
        codebook_bytes = int(codebook_field.data.element_size() * codebook_field.data.numel())
        component_names: list[str] = []
        for idx in range(num_components):
            name = params.get("component_names", [])
            if isinstance(name, list) and idx < len(name) and isinstance(name[idx], str):
                component_names.append(name[idx])
            else:
                component_names.append(f"component_{idx}")

        histogram_edges = [float(i) for i in range(k + 1)]
        per_component_counts: list[torch.Tensor] = []
        flat_labels = moved_labels.reshape(num_components, -1)
        for idx in range(num_components):
            per_component_counts.append(torch.bincount(flat_labels[idx], minlength=k))

        histogram_payload: dict[str, Any] = {
            "kind": "aggregated",
            "edges": histogram_edges,
            "counts": [int(value) for value in counts_total.tolist()],
            "total": int(counts_total.sum().item()),
        }
        if num_components <= 4:
            histogram_payload = {
                "kind": "per_component",
                "components": [
                    {
                        "name": component_names[idx],
                        "index": int(idx),
                        "edges": histogram_edges,
                        "counts": [int(value) for value in per_component_counts[idx].tolist()],
                    }
                    for idx in range(num_components)
                ],
            }

        def _compute_deviation_summary(values: list[float]) -> dict[str, Any]:
            if not values:
                return {"mean": 0.0, "range": [0.0, 0.0], "outliers": []}
            mean_val = sum(values) / len(values)
            min_val = min(values)
            max_val = max(values)
            deviations = [abs(value - mean_val) for value in values]
            median_dev = sorted(deviations)[len(deviations) // 2]
            threshold = 0.0
            if median_dev > 0.0:
                threshold = 1.5 * median_dev
            outliers: list[dict[str, Any]] = []
            if threshold > 0.0:
                for name, value, deviation in zip(component_names, values, deviations, strict=False):
                    if deviation > threshold:
                        outliers.append({
                            "component": name,
                            "value": value,
                            "deviation": deviation,
                        })
            return {
                "mean": mean_val,
                "range": [min_val, max_val],
                "mad": median_dev,
                "outliers": outliers,
            }

        component_mse = [float(mse[idx].item()) for idx in range(num_components)]
        component_psnr = psnr_values
        component_utilization = [
            1.0 - int((per_component_counts[idx] == 0).sum().item()) / k for idx in range(num_components)
        ]

        stats: dict[str, Any] = {
            "field": input_field_name,
            "labels_field": labels_field_name,
            "codebook_field": codebook_field_name,
            "k": k,
            "quantizer_mode": quantizer_mode,
            "scope": scope,
            "components": int(num_components),
            "dead_codes": dead_codes_total,
            "utilization": utilization,
            "mean_mse": float(mse.mean().item()),
            "max_abs_error": float(torch.abs(error).max().item()),
            "labels_dtype": str(labels_field.data.dtype).replace("torch.", ""),
            "codebook_dtype": str(codebook_field.data.dtype).replace("torch.", ""),
            "labels_bytes": labels_bytes,
            "codebook_bytes": codebook_bytes,
            "component_names": component_names,
            "histogram": histogram_payload,
            "component_spread": {
                "mse": _compute_deviation_summary(component_mse),
                "psnr": _compute_deviation_summary(component_psnr),
                "utilization": _compute_deviation_summary(component_utilization),
            },
            "codebook_values": codebook_values,
            "component_mse_values": component_mse,
            "component_psnr_values": component_psnr,
            "component_utilization_values": component_utilization,
            "component_dead_code_counts": [
                int((per_component_counts[idx] == 0).sum().item()) for idx in range(num_components)
            ],
            "rd_reference": "uniform" if quantizer_mode == "uniform" else "source",
        }

        finite_psnr = [value for value in psnr_values if math.isfinite(value)]
        stats["mean_psnr"] = float(sum(finite_psnr) / len(finite_psnr)) if finite_psnr else float("inf")

        psnr_spread = stats["component_spread"]["psnr"]
        stats["outlier_components"] = [
            entry["component"] for entry in psnr_spread.get("outliers", []) if isinstance(entry, dict)
        ]

        if level == "full":
            per_component: list[dict[str, Any]] = []
            for idx in range(num_components):
                counts = per_component_counts[idx]
                dead_codes = int((counts == 0).sum().item())
                per_component.append({
                    "component": int(idx),
                    "name": component_names[idx],
                    "mse": float(mse[idx].item()),
                    "psnr": psnr_values[idx],
                    "dead_codes": dead_codes,
                    "utilization": 1.0 - dead_codes / k,
                    "counts": [int(value) for value in counts.tolist()],
                })
            stats["per_component"] = per_component

        return stats

    @staticmethod
    def emit_stats(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        return CodebookQuantize._emit_codebook_stats_impl(
            params=params,
            inputs=inputs,
            outputs=outputs,
            level=level,
        )

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        params.setdefault("quantizer_mode", "lloyd")
        params.setdefault("init_mode", "random")
        default_sort = params.get("quantizer_mode", "lloyd") != "uniform"
        params.setdefault("sort_codebook", default_sort)
        return [
            {
                "label": "quantizer_mode",
                "type": "dropdown",
                "values": ["lloyd", "uniform"],
            },
            {
                "label": "init_mode",
                "type": "dropdown",
                "values": ["random", "kmeans++"],
            },
            {
                "label": "codebook_scope",
                "type": "dropdown",
                "values": ["per_component", "shared_across_components"],
            },
            {
                "label": "K (log2 scale)",
                "type": "number",
                "min": 1.0,
                "max": 8.0,
                "step": 0.1,
                "dtype": float,
                "set": "K",
                "mapping": lambda value: int(max(1, min(256, round(2.0 ** float(value))))),
                "inverse_mapping": lambda k: max(1.0, min(8.0, math.log2(max(float(k), 1.0)))),
            },
            {
                "label": "sort_codebook",
                "type": "bool",
            },
        ]
