import math
from typing import TYPE_CHECKING, Any, override

import numpy as np
import roma
import torch
from torch import Tensor

from ...utils.tiling import (
    tile_channels_tensor,
    tile_feature_grid_canonical,
    untile_channels_tensor,
    untile_feature_grid_canonical,
)
from ..covariance import covariance_from_quat_scales_wxyz
from ..fields import Field
from ..quaternions import canonicalize_quat_wxyz, quat_xyzw_to_wxyz
from .base import Transformation, convert_to_dtype, minmax

if TYPE_CHECKING:
    from ..fields import Operation


def _inverse_permutation(dims: list[int] | tuple[int, ...]) -> list[int]:
    inverse = [0] * len(dims)
    for idx, dim in enumerate(dims):
        inverse[int(dim)] = idx
    return inverse


def _normalize_component_dim(ndim: int, component_dim: int) -> int:
    resolved = component_dim if component_dim >= 0 else ndim + component_dim
    if resolved < 0 or resolved >= ndim:
        raise ValueError(f"Invalid component_dim {component_dim} for tensor with {ndim} dimensions")
    return resolved


def _maybe_normalize_unit_sphere_tensor(tensor: torch.Tensor, *, dim: int, enabled: bool) -> torch.Tensor:
    if not enabled:
        return tensor
    if tensor.shape[dim] > 3:
        return canonicalize_quat_wxyz(tensor, dim=dim)
    eps = torch.finfo(tensor.dtype).eps
    norms = torch.linalg.norm(tensor, dim=dim, keepdim=True).clamp_min(eps)
    return tensor / norms


_INT_DTYPE_TO_STR: dict[torch.dtype, str] = {
    torch.int32: "int32",
    torch.int64: "int64",
}
_STR_TO_INT_DTYPE: dict[str, torch.dtype] = {value: key for key, value in _INT_DTYPE_TO_STR.items()}


def _resolve_byte_dtype(num_bytes: int) -> torch.dtype:
    if num_bytes <= 4:
        return torch.int32
    return torch.int64


def _byte_planes(tensor: torch.Tensor, *, num_bytes: int) -> tuple[list[torch.Tensor], torch.dtype]:
    packed_dtype = _resolve_byte_dtype(num_bytes)
    cast_tensor = tensor.to(packed_dtype)
    planes: list[torch.Tensor] = []
    for byte_idx in range(num_bytes):
        plane = (cast_tensor >> (byte_idx * 8)) & 0xFF
        planes.append(plane.to(torch.uint8))
    return planes, packed_dtype


def _normalize_dim(ndim: int, dim: int) -> int:
    resolved = dim if dim >= 0 else ndim + dim
    if resolved < 0 or resolved >= ndim:
        raise ValueError(f"Dimension index {dim} is out of bounds for tensor rank {ndim}")
    return resolved


class Split(Transformation):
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
        match params:
            case {
                "split_size_or_sections": split_size_or_sections,
                "dim": dim,
                "squeeze": squeeze,
                "to_field_list": to_field_list,
            }:
                if isinstance(split_size_or_sections, list) and -1 in split_size_or_sections:
                    # one section of -1 takes the rest, e.g. [1, -1] splits SH into DC and the rest for any degree
                    rest = field_data.shape[dim] - sum(s for s in split_size_or_sections if s != -1)
                    split_size_or_sections = [rest if s == -1 else s for s in split_size_or_sections]
                chunks = field_data.split(split_size_or_sections, dim)
                for target_field_name, chunk in zip(to_field_list, chunks, strict=False):
                    if target_field_name == "_":
                        continue
                    if squeeze:
                        chunk = chunk.squeeze(dim)
                    new_fields[target_field_name] = Field(chunk, parentOp)
                to_field_list = [name for name in to_field_list if name != "_"]

                decoding_update.append({
                    "input_fields": to_field_list,
                    "transforms": [
                        {
                            "combine": {
                                "method": "stack" if split_size_or_sections == 1 else "concat",
                                "dim": dim,
                                "to_field": field_name,
                            }
                        }
                    ],
                })

            # TODO: should squeeze be optional?
            case {
                "split_size_or_sections": split_size_or_sections,
                "dim": dim,
                "to_fields_with_prefix": to_fields_with_prefix,
            }:
                # an empty dim gives no fields (torch would return one empty chunk), e.g. no f_rest for SH degree 0
                chunks = field_data.split(split_size_or_sections, dim) if field_data.shape[dim] else ()
                for i, chunk in enumerate(chunks):
                    new_fields[f"{to_fields_with_prefix}{i}"] = Field(chunk.squeeze(dim), parentOp)

                decoding_update.append({
                    "input_fields": {"from_fields_with_prefix": to_fields_with_prefix},
                    "transforms": [
                        {
                            "combine": {
                                "method": "stack" if split_size_or_sections == 1 else "concat",
                                "dim": dim,
                                "to_field": field_name,
                            }
                        }
                    ],
                })

            case _:
                raise ValueError(f"Unknown split parameters: {params}")
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        source = next(iter(inputs or {}), "tensor")
        dim = params.get("dim")
        sections = params.get("split_size_or_sections")
        if isinstance(sections, list | tuple):
            section_desc = ", ".join(str(int(s)) for s in sections)
        else:
            section_desc = str(sections) if sections is not None else "multiple"
        if "to_field_list" in params:
            targets = [name for name in params.get("to_field_list", []) if name != "_"]
        elif "to_fields_with_prefix" in params:
            prefix = params.get("to_fields_with_prefix", "")
            targets = [f"{prefix}*"] if prefix else []
        elif outputs:
            targets = list(outputs.keys())
        else:
            targets = []
        target_desc = ", ".join(targets) if targets else "new fields"
        if dim is None:
            return f"Split {source} into {section_desc} chunks -> {target_desc}."
        return f"Split {source} along dim {dim} into {section_desc} chunks -> {target_desc}."


class Remapping(Transformation):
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
        match params:
            case {"method": "identity"}:
                # useful for removing remapping operations in live mode
                pass
            case {"method": "exp"}:
                field_data = torch.exp(field_data)
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "log"}}],
                })
            case {"method": "sigmoid"}:
                field_data = torch.sigmoid(field_data)
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "inverse-sigmoid"}}],
                })
            case {"method": "signed-exp"}:
                field_data = torch.sign(field_data) * (torch.expm1(torch.abs(field_data)))
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "signed-log"}}],
                })
            case {"method": "log"}:
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "exp"}}],
                })
                field_data = field_data.log()
                if torch.isnan(field_data).any() or torch.isinf(field_data).any():
                    raise ValueError("Can't apply log to values <= 0. You might want to try signed-log")

            case {"method": "signed-log"}:
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "signed-exp"}}],
                })
                field_data = torch.sign(field_data) * torch.log1p(torch.abs(field_data))

            case {"method": "inverse-sigmoid"}:
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"remapping": {"method": "sigmoid"}}],
                })
                # ensure that we can encode opacity values in the full range [0, 1]
                # by clamping the values to (eps, 1 - eps) -> no infinite values from 0.0, 1.0
                eps = 1e-6
                field_data = field_data.clamp(eps, 1 - eps)
                field_data = torch.log(field_data / (1 - field_data))

            case {"method": "minmax", "min": min_val, "max": max_val}:
                field_min = field_data.min().item()
                field_max = field_data.max().item()

                min_val_f = float(min_val)
                max_val_f = float(max_val)

                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [
                        {
                            "remapping": {
                                "method": "minmax",
                                "min": field_min,
                                "max": field_max,
                            }
                        }
                    ],
                })

                field_data = minmax(field_data)
                field_data = field_data * (max_val_f - min_val_f) + min_val_f

            case {"method": "channelwise-minmax", "min": min_val, "max": max_val, "dim": dim}:
                min_val_f = float(min_val)
                max_val_f = float(max_val)

                min_vals = torch.amin(field_data, dim=[d for d in range(field_data.ndim) if d != dim])
                max_vals = torch.amax(field_data, dim=[d for d in range(field_data.ndim) if d != dim])

                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [
                        {
                            "remapping": {
                                "method": "channelwise-minmax",
                                "min_values": min_vals.tolist(),
                                "max_values": max_vals.tolist(),
                                "dim": dim,
                            }
                        }
                    ],
                })

                field_range = max_vals - min_vals
                field_range[field_range == 0] = 1.0

                normalized = (field_data - min_vals) / field_range
                normalized = normalized * (max_val_f - min_val_f) + min_val_f

                field_data = normalized
            case _:
                raise ValueError(f"Unknown remapping parameters: {params}")
        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        method = params.get("method", "identity")
        descriptions = {
            "identity": f"Leave {field_name} unchanged.",
            "exp": f"Exponentiate {field_name} element-wise.",
            "sigmoid": f"Apply sigmoid to {field_name} to bound values in (0,1).",
            "signed-exp": f"Exponentiate the magnitude of {field_name} and restore its sign.",
            "log": f"Apply natural log to {field_name} (clamped for stability).",
            "signed-log": f"Compress dynamic range of {field_name} with signed log.",
            "inverse-sigmoid": f"Invert sigmoid on {field_name} to map probabilities back to logits.",
        }
        return descriptions.get(method, f"Apply '{method}' remapping to {field_name}.")

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""

        dynamic_params_config: list[dict[str, Any]] = []
        dynamic_params_config.append({
            "label": "method",
            "type": "dropdown",
            "values": [
                "identity",
                "exp",
                "sigmoid",
                "signed-exp",
                "log",
                "signed-log",
                "inverse-sigmoid",
                # "minmax",
                # "channelwise-minmax",
            ],
        })
        return dynamic_params_config


def _reparam_unit_sphere_stats(outputs: dict[str, Field], params: dict[str, Any], level: str) -> dict[str, Any] | None:
    result_field = next(iter(outputs.values()), None)
    if result_field is None or result_field.data.numel() == 0:
        return None
    dim = params.get("dim", -1)
    norms = torch.linalg.norm(result_field.data, dim=dim)
    deviation = torch.abs(norms - 1.0)
    stats: dict[str, Any] = {
        "method": "unit_sphere",
        "mean_norm": float(norms.mean().item()),
        "max_deviation": float(deviation.max().item()),
    }
    if level == "full":
        stats["norm_std"] = float(norms.std(unbiased=False).item())
    return stats


def _reparam_unpack_quats_stats(outputs: dict[str, Field], params: dict[str, Any], level: str) -> dict[str, Any] | None:
    to_field = params.get("to_field_name")
    if not isinstance(to_field, str):
        return None
    result_field = outputs.get(to_field)
    if result_field is None or result_field.data.numel() == 0:
        return None
    dim = params.get("dim", -1)
    norms = torch.linalg.norm(result_field.data, dim=dim)
    deviation = torch.abs(norms - 1.0)
    stats: dict[str, Any] = {
        "method": "unpack_quaternions",
        "mean_norm": float(norms.mean().item()),
        "max_deviation": float(deviation.max().item()),
    }
    if level == "full":
        stats["norm_std"] = float(norms.std(unbiased=False).item())
    return stats


class Reparametrize(Transformation):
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

        match params:
            case {"method": "unit_sphere", "dim": dim, **_rest}:
                current_field = input_fields.get(field_name)
                if current_field is None:
                    raise ValueError(f"Field '{field_name}' not available for unit_sphere reparametrize")
                field_data = canonicalize_quat_wxyz(current_field.data, dim=dim)
                new_fields[field_name] = Field(field_data, parentOp)

            case {
                "method": "unpack_quaternions",
                "from_fields_with_prefix": from_fields_with_prefix,
                "dim": dim,
                "to_field_name": to_field_name,
            }:
                values_field = input_fields[f"{from_fields_with_prefix}values"].data

                if values_field is None:
                    raise ValueError("values field data is None before unit sphere recovery")
                if values_field.shape[dim] != 3:
                    raise ValueError(f"Field data shape mismatch for unit sphere recovery: {values_field.shape}")

                partial_norm_sq = (values_field**2).sum(dim=dim, keepdim=True)
                # Recover the missing component (always non-negative)
                w = torch.sqrt(torch.clamp(1.0 - partial_norm_sq, min=0.0))

                num_components = values_field.shape[-1] + 1  # Original data had one more component
                reconstructed = torch.zeros(
                    *values_field.shape[:-1], num_components, dtype=values_field.dtype, device=values_field.device
                )

                # wxyz convention
                reconstructed[..., 0] = w.squeeze(-1)
                reconstructed[..., 1:] = values_field

                # Optional re-normalization to mitigate numerical drift
                normalized = reconstructed / torch.linalg.norm(reconstructed, dim=dim, keepdim=True)
                new_fields[to_field_name] = Field(normalized, parentOp)

            case {
                "method": "build_covariance",
                "quaternions_name": quaternion_field_name,
                "scales_name": scales_field_name,
                "to_field": to_field_name,
            }:
                if len(parentOp.input_fields) != 2:
                    raise ValueError("insufficient number of input fields for building covariance matrix")

                quaternions = input_fields[quaternion_field_name].data
                quaternions_d = quaternions

                if quaternions_d.shape[-1] != 4:
                    raise ValueError("quaternions need to be in shape ...,4")
                scales = input_fields[scales_field_name].data
                if scales.shape[-1] != 3:
                    raise ValueError("scales need to be in shape ...,3")
                COV = covariance_from_quat_scales_wxyz(
                    quaternions_d,
                    scales,
                    apply_log=params.get("apply_log", False),
                )

                if COV is None:
                    raise ValueError("Covariance is None")
                else:
                    new_fields[to_field_name] = Field(COV, parentOp)

                decoding_update.append({
                    "input_fields": [to_field_name],
                    "transforms": [
                        {
                            "reparametrize": {
                                "method": "decompose_covariance",
                                "quaternions_name": quaternion_field_name,
                                "scales_name": scales_field_name,
                                "apply_exp": params.get("apply_log", False),
                                "dtype": str(quaternions.dtype).split(".")[-1],
                            }
                        }
                    ],
                })

            case {
                "method": "decompose_covariance",
                "quaternions_name": quaternion_field_name,
                "scales_name": scales_field_name,
                "dtype": dtype_str,
            }:
                if field_data.shape[1:] != (3, 3):
                    raise ValueError("Input Field needs to be in shape n,3,3")
                eigvals, eigvecs = torch.linalg.eigh(field_data)  # ascending order
                # Sort eigenvalues and eigenvectors in descending order
                eigvals, idx = torch.sort(eigvals, dim=-1, descending=True)
                # idx: (n, 3), eigvecs: (n, 3, 3)
                # gather expects index shape (n, 1, 3) to match eigvecs' last dim
                idx_expanded = idx.unsqueeze(1).expand(-1, eigvecs.shape[1], -1)
                eigvecs = torch.gather(eigvecs, 2, idx_expanded)
                # Fix right-handedness
                det = torch.det(eigvecs)
                eigvecs[..., 2] *= torch.sign(det).unsqueeze(-1)
                if params.get("apply_exp", False):
                    s_hat = torch.exp(0.5 * eigvals).clamp(
                        min=1e-10
                    )  # exp(0.5 * x) numerically more stable than sqrt(exp(x))
                else:
                    s_hat = torch.sqrt(eigvals.clamp(min=1e-10))  # Try smaller number?

                q_hat = roma.rotmat_to_unitquat(eigvecs)
                q_hat = quat_xyzw_to_wxyz(q_hat)

                q_hat = convert_to_dtype(q_hat, dtype_str)
                s_hat = convert_to_dtype(s_hat, dtype_str)
                new_fields[quaternion_field_name] = Field(q_hat, parentOp)
                new_fields[scales_field_name] = Field(s_hat, parentOp)
                decoding_update.append({
                    "input_fields": [quaternion_field_name, scales_field_name],
                    "transforms": [
                        {
                            "reparametrize": {
                                "method": "build_covariance",
                                "quaternions_name": quaternion_field_name,
                                "scales_name": scales_field_name,
                                "apply_log": params.get("apply_exp", False),
                                "to_field": field_name,
                            }
                        }
                    ],
                })
            case {
                "method": "triu_to_symmetric",
            }:
                if field_data.shape[-1] != 6:
                    raise ValueError("Input Field must have shape (..., 6) for triu_to_symmetric")
                # Indices for upper triangular part of 3x3 matrix
                triu_indices = torch.triu_indices(3, 3)
                # Prepare output tensor
                out_shape = (*field_data.shape[:-1], 3, 3)
                symmetric = torch.zeros(*out_shape, dtype=field_data.dtype, device=field_data.device)
                symmetric[..., triu_indices[0], triu_indices[1]] = field_data
                # Fill lower triangle by symmetry
                symmetric[..., triu_indices[1], triu_indices[0]] = field_data
                new_fields[field_name] = Field(symmetric, parentOp)
            case {
                "method": "symmetric_to_triu",
            }:
                if field_data.shape[-2:] != (3, 3):
                    raise ValueError("Input Field must have shape (..., 3, 3) for symmetric_to_triu")
                # Extract upper triangular part
                triu_indices = torch.triu_indices(3, 3)
                triu_data = field_data[..., triu_indices[0], triu_indices[1]]
                new_fields[field_name] = Field(triu_data, parentOp)
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [
                        {
                            "reparametrize": {
                                "method": "triu_to_symmetric",
                            }
                        }
                    ],
                })

            case _:
                raise ValueError(f"Unknown ToField parameters: {params}")

        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        method_value = params.get("method")
        method = str(method_value) if method_value is not None else None
        descriptions = {
            "unit_sphere": f"Normalize {field_name} to lie on the unit sphere (fix quaternion sign).",
            "unpack_quaternions": f"Reconstruct quaternion {field_name} from packed indices/values.",
        }
        if method and method in descriptions:
            return descriptions[method]
        label = method or "unknown"
        return f"Reparametrize {field_name} using method '{label}'."

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        method = params.get("method")
        if method == "unit_sphere":
            return "\n".join([
                "norm = tensor.norm(dim=dim, keepdim=True)",
                "tensor = tensor / norm.clamp_min(1e-9)",
                "flip = tensor.select(dim, 0) < 0  # wxyz: keep w >= 0",
                "tensor[flip] *= -1",
                "return tensor",
            ])
        if method == "unpack_quaternions":
            return "\n".join([
                "w = torch.sqrt(torch.clamp(1.0 - (values ** 2).sum(dim=dim, keepdim=True), min=0.0))",
                "recon = torch.cat([w, values], dim=dim)",
                "return recon / recon.norm(dim=dim, keepdim=True)",
            ])
        return None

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
        method = params.get("method")
        if not isinstance(method, str):
            return None
        handlers = {
            "unit_sphere": _reparam_unit_sphere_stats,
            "unpack_quaternions": _reparam_unpack_quats_stats,
        }
        handler = handlers.get(method)
        if handler is None:
            return None
        return handler(outputs, params, level)


class ToField(Transformation):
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
        match params:
            case {"to_field_name": to_field_name}:
                decoding_update.append({
                    "input_fields": [to_field_name],
                    "transforms": [{"to_field": {"to_field_name": field_name}}],
                })
                new_fields[to_field_name] = Field(field_data, parentOp)
            case _:
                raise ValueError(f"Unknown ToField parameters: {params}")

        return new_fields, decoding_update


class Flatten(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data
        if field_data is None:
            raise ValueError("Field data is None before flattening")

        new_fields: dict[str, Field] = {}
        decoding_update: list[dict[str, Any]] = []
        match params:
            case {"start_dim": start_dim, "end_dim": end_dim}:
                target_shape = field_data.shape
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"reshape": {"shape": target_shape}}],
                })
                field_data = field_data.flatten(start_dim=start_dim, end_dim=end_dim)
            case {"start_dim": start_dim}:
                target_shape = field_data.shape[start_dim:]
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"reshape": {"start_dim": start_dim, "shape": target_shape}}],
                })
                field_data = field_data.flatten(start_dim=start_dim)
            case _:
                raise ValueError(f"Unknown Flatten parameters: {params}")

        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        start_dim = params.get("start_dim", 0)
        end_dim = params.get("end_dim")
        if end_dim is None:
            return f"Flatten {field_name} from dim {start_dim} through the end into one axis."
        return f"Flatten {field_name} dims {start_dim}..{end_dim} into a single axis."


class Reshape(Transformation):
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
        match params:
            case {"start_dim": start_dim, "shape": shape}:
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"reshape": {"shape": field_data.shape}}],
                })
                prefix = list(field_data.shape[:start_dim])
                suffix = list(field_data.shape[start_dim + 1 :])
                target_shape = prefix + list(shape) + suffix
                field_data = field_data.reshape(*target_shape)
            case {"shape": shape}:
                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [{"reshape": {"shape": field_data.shape}}],
                })
                field_data = field_data.reshape(*shape)
            case _:
                raise ValueError(f"Unknown Reshape parameters: {params}")

        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        shape = params.get("shape")
        if shape is None:
            return f"Reshape {field_name} with the provided dimensions."
        if params.get("start_dim") is not None:
            start_dim = params["start_dim"]
            return f"Reshape {field_name} by replacing dim {start_dim} with {list(shape)}."
        return f"Reshape {field_name} to {list(shape)}."


class Permute(Transformation):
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

        dims = params.get("dims")
        if dims is None:
            raise ValueError(f"Unknown Permute parameters: {params}")
        decoding_update.append({
            "input_fields": [field_name],
            "transforms": [{"permute": {"dims": [int(d) for d in _inverse_permutation(dims)]}}],
        })
        field_data = field_data.permute(*dims)

        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        dims = params.get("dims")
        if dims is None:
            return None
        return f"Permute {field_name} axes to order {list(dims)}."


class ToUVGrid(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        # Inputs: the labels of a square grid, (H, W, 1) in every config (the height/width/channel_dim keys are always
        # 0, 1, 2), and the centroid indices (one per centroid) they refer to. The centroid count comes from those,
        # not from the largest label, because clusters can be empty, also the last one.
        field_name, centroid_indices_name = input_fields
        labels = input_fields[field_name].data.squeeze(-1).to(torch.int64)
        num_clusters = input_fields[centroid_indices_name].data.numel()
        grid_side = math.isqrt(num_clusters)
        if grid_side * grid_side != num_clusters:
            raise ValueError(f"to_uv_grid requires perfect-square centroid count, received {num_clusters}")

        u = torch.remainder(labels, grid_side)
        v = torch.div(labels, grid_side, rounding_mode="floor")
        uv = torch.stack((u, v, torch.zeros_like(u)), dim=-1)

        # Emit only the UV field. Decoding will consume UV labels directly
        # inside the Lookup transform by inferring grid width from the
        # table it indexes into.
        new_fields = {field_name: Field(uv, parentOp)}
        return new_fields, []


class UVToIndices(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        height_dim = int(params.get("height_dim", 0))
        width_dim = int(params.get("width_dim", 1))
        channel_dim = int(params.get("channel_dim", 2))
        restore_channel = bool(params.get("restore_channel", True))

        ndim = field_data.ndim
        if ndim < 3:
            raise ValueError("uv_to_indices expects rank >= 3 tensor")

        def canonical(idx: int) -> int:
            return idx if idx >= 0 else ndim + idx

        height_dim = canonical(height_dim)
        width_dim = canonical(width_dim)
        channel_dim = canonical(channel_dim)

        if channel_dim >= ndim:
            raise ValueError("channel_dim is out of bounds for uv_to_indices")

        dims_set = {height_dim, width_dim, channel_dim}
        if len(dims_set) != 3:
            raise ValueError("height_dim, width_dim, and channel_dim must be distinct for uv_to_indices")

        height = field_data.shape[height_dim]
        width = field_data.shape[width_dim]
        if height != width:
            raise ValueError(f"uv_to_indices expects square grid but received height={height}, width={width}")

        grid_width = int(height)

        channels = field_data.shape[channel_dim]
        if channels < 2:
            raise ValueError("uv_to_indices expected at least two channels for (u, v)")

        permute_order = [height_dim, width_dim, channel_dim]
        permuted = field_data.permute(*permute_order)

        u = permuted[..., 0].to(torch.int64)
        v = permuted[..., 1].to(torch.int64)

        if torch.any(u >= grid_width) or torch.any(v >= grid_width):
            raise ValueError("uv_to_indices received coordinates outside the declared grid width")

        restored = v * grid_width + u
        restored = restored.unsqueeze(-1)
        inverse_order = _inverse_permutation(permute_order)
        restored = restored.permute(*inverse_order)
        if not restore_channel:
            restored = restored.squeeze(channel_dim)

        new_fields = {field_name: Field(restored, parentOp)}
        return new_fields, []


class TileFeatureGrid(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        tile_rows = int(params.get("tile_rows", 1))
        tile_cols = int(params.get("tile_cols", 1))
        height_dim = int(params.get("height_dim", 0))
        width_dim = int(params.get("width_dim", 1))
        channels_dim = int(params.get("channels_dim", 2))
        feature_dim = int(params.get("feature_dim", 3))

        ndim = field_data.ndim
        if ndim != 4:
            raise ValueError(f"tile_feature_grid expects a rank-4 tensor, received rank {ndim}")

        def canonical(idx: int) -> int:
            return idx if idx >= 0 else ndim + idx

        height_dim = canonical(height_dim)
        width_dim = canonical(width_dim)
        channels_dim = canonical(channels_dim)
        feature_dim = canonical(feature_dim)

        dims_set = {height_dim, width_dim, channels_dim, feature_dim}
        if len(dims_set) != 4:
            raise ValueError("height_dim, width_dim, channels_dim, and feature_dim must be distinct")

        features = field_data.shape[feature_dim]

        expected_features = tile_rows * tile_cols
        if features != expected_features:
            raise ValueError(
                f"tile_feature_grid expected feature dimension of {expected_features}, received {features}"
            )

        canonical_tensor = field_data.permute(height_dim, width_dim, channels_dim, feature_dim)
        tiled = tile_feature_grid_canonical(canonical_tensor, tile_rows=tile_rows, tile_cols=tile_cols)

        new_fields: dict[str, Field] = {field_name: Field(tiled, parentOp)}
        decoding_update = [
            {
                "input_fields": [field_name],
                "transforms": [
                    {
                        "untile_feature_grid": {
                            "tile_rows": tile_rows,
                            "tile_cols": tile_cols,
                            "height_dim": height_dim,
                            "width_dim": width_dim,
                            "channels_dim": channels_dim,
                            "feature_dim": feature_dim,
                        }
                    }
                ],
            }
        ]
        return new_fields, decoding_update


class UntileFeatureGrid(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        tile_rows = int(params.get("tile_rows", 1))
        tile_cols = int(params.get("tile_cols", 1))
        raw_height_dim = int(params.get("height_dim", 0))
        raw_width_dim = int(params.get("width_dim", 1))
        raw_channels_dim = int(params.get("channels_dim", 2))
        raw_feature_dim = int(params.get("feature_dim", 3))

        ndim = field_data.ndim
        if ndim != 3:
            raise ValueError(f"untile_feature_grid expects a rank-3 tensor, received rank {ndim}")

        def canonical_input(idx: int) -> int:
            resolved = idx if idx >= 0 else ndim + idx
            if resolved < 0 or resolved >= ndim:
                raise ValueError(
                    f"untile_feature_grid received invalid spatial dimension index {idx} for tensor with rank {ndim}"
                )
            return resolved

        can_resolve_input_dims = all(-ndim <= idx < ndim for idx in (raw_height_dim, raw_width_dim, raw_channels_dim))
        if can_resolve_input_dims:
            height_dim = canonical_input(raw_height_dim)
            width_dim = canonical_input(raw_width_dim)
            channels_dim = canonical_input(raw_channels_dim)
            dims_set = {height_dim, width_dim, channels_dim}
            if len(dims_set) != 3:
                raise ValueError("height_dim, width_dim, and channels_dim must be distinct")
        else:
            height_dim, width_dim, channels_dim = 0, 1, 2

        total_height = field_data.shape[height_dim]
        total_width = field_data.shape[width_dim]

        if total_height % tile_rows != 0 or total_width % tile_cols != 0:
            raise ValueError("Input spatial dimensions are not divisible by the requested tile_rows/tile_cols")

        canonical_tensor = field_data.permute(height_dim, width_dim, channels_dim)
        untiled_canonical = untile_feature_grid_canonical(canonical_tensor, tile_rows=tile_rows, tile_cols=tile_cols)

        output_ndim = 4

        def canonical_output(idx: int) -> int:
            resolved = idx if idx >= 0 else output_ndim + idx
            if resolved < 0 or resolved >= output_ndim:
                raise ValueError(
                    f"untile_feature_grid received invalid output dimension index {idx} for tensor with rank {output_ndim}"
                )
            return resolved

        output_height_dim = canonical_output(raw_height_dim)
        output_width_dim = canonical_output(raw_width_dim)
        output_channels_dim = canonical_output(raw_channels_dim)
        output_feature_dim = canonical_output(raw_feature_dim)

        output_dims = {output_height_dim, output_width_dim, output_channels_dim, output_feature_dim}
        if len(output_dims) != 4:
            raise ValueError(
                "height_dim, width_dim, channels_dim, and feature_dim must be distinct for untile_feature_grid"
            )

        permute_order = _inverse_permutation([
            output_height_dim,
            output_width_dim,
            output_channels_dim,
            output_feature_dim,
        ])
        restored = untiled_canonical.permute(*permute_order)

        new_fields = {field_name: Field(restored, parentOp)}
        decoding_update: list[dict[str, Any]] = [
            {
                "input_fields": [field_name],
                "transforms": [
                    {
                        "tile_feature_grid": {
                            "tile_rows": tile_rows,
                            "tile_cols": tile_cols,
                            "height_dim": raw_height_dim,
                            "width_dim": raw_width_dim,
                            "channels_dim": raw_channels_dim,
                            "feature_dim": raw_feature_dim,
                        }
                    }
                ],
            }
        ]
        return new_fields, decoding_update


class ToDType(Transformation):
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

        dtype_str = params.get("dtype")
        round_to_int = params.get("round_to_int", False)
        decode_dtype_override = params.get("decode_dtype")

        if dtype_str is None:
            raise ValueError(f"Unknown ToDType parameters: {params}")

        torch_dtype_to_str = {
            torch.float32: "float64",
            torch.float32: "float32",
            torch.uint8: "uint8",
            torch.uint16: "uint16",
            torch.int32: "int32",
            torch.int64: "int64",
            torch.uint32: "uint32",
        }

        if round_to_int:
            field_data = torch.round(field_data)

        original_dtype_str = torch_dtype_to_str.get(field_data.dtype)
        if original_dtype_str is None:
            raise ValueError(f"Unsupported source dtype {field_data.dtype} for to_dtype")

        decode_dtype_str = str(decode_dtype_override) if decode_dtype_override is not None else original_dtype_str

        decoding_update.append({
            "input_fields": [field_name],
            "transforms": [{"to_dtype": {"dtype": decode_dtype_str}}],
        })

        field_data = convert_to_dtype(field_data, dtype_str)

        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        dtype = params.get("dtype")
        if dtype is None:
            return None
        round_flag = params.get("round_to_int", False)
        decode_override = params.get("decode_dtype")
        suffix = f" (decode as {decode_override})" if decode_override else ""
        rounding = " with rounding" if round_flag else ""
        return f"Convert {field_name} to {dtype}{rounding}{suffix}."


class SplitBytes(Transformation):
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

        if "num_bytes" not in params:
            raise ValueError("split_bytes requires a 'num_bytes' parameter")

        num_bytes = int(params["num_bytes"])

        if num_bytes < 2 or num_bytes > 8:
            raise ValueError("num_bytes must be between 2 and 8")

        mode_fields = "to_fields_with_prefix" in params
        mode_dim = "into_dim" in params

        if mode_fields == mode_dim:
            raise ValueError("split_bytes requires exactly one of 'to_fields_with_prefix' or 'into_dim'")

        if torch.is_floating_point(field_data):
            raise ValueError(f"Field data must be an integer data type, got {field_data.dtype}")

        planes, packed_dtype = _byte_planes(field_data, num_bytes=num_bytes)
        packed_dtype_str = _INT_DTYPE_TO_STR.get(packed_dtype)
        if packed_dtype_str is None:
            raise ValueError(f"Unsupported packed dtype {packed_dtype} for split_bytes")

        if mode_fields:
            prefix = str(params["to_fields_with_prefix"])
            if not prefix:
                raise ValueError("split_bytes requires a non-empty 'to_fields_with_prefix'")

            res_field_names: list[str] = []
            for idx in range(num_bytes):
                res_field_name = f"{prefix}{idx}"
                res_field_names.append(res_field_name)
                new_fields[res_field_name] = Field(planes[idx], parentOp)

            decoding_update.append({
                "input_fields": res_field_names,
                "transforms": [
                    {
                        "combine": {
                            "method": "bytes",
                            "to_field": field_name,
                        }
                    }
                ],
            })
        else:
            into_dim_param = params["into_dim"]
            if not isinstance(into_dim_param, int):
                raise TypeError("split_bytes 'into_dim' must be an integer index")
            if into_dim_param < 0:
                raise ValueError("split_bytes 'into_dim' must be non-negative")

            base_ndim = field_data.ndim
            if into_dim_param > base_ndim:
                raise ValueError(f"split_bytes 'into_dim' {into_dim_param} exceeds tensor rank {base_ndim}")

            byte_stack = torch.stack(planes, dim=into_dim_param)

            new_fields[field_name] = Field(byte_stack, parentOp)

            decoding_update.append({
                "input_fields": [field_name],
                "transforms": [
                    {
                        "combine": {
                            "method": "bytes_dim",
                            "to_field": field_name,
                            "from_dim": into_dim_param,
                            "num_bytes": num_bytes,
                            "dtype": packed_dtype_str,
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
        field_name = next(iter(inputs or {}), "tensor")
        num_bytes = params.get("num_bytes")
        if "to_fields_with_prefix" in params:
            prefix = params.get("to_fields_with_prefix", "")
            return f"Split {field_name} into {num_bytes} byte planes stored as {prefix}*."
        if "into_dim" in params:
            return f"Split {field_name} into {num_bytes} byte planes along new dim {params.get('into_dim')}."
        return f"Split {field_name} into {num_bytes} byte planes."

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
        num_bytes = int(params.get("num_bytes", 0))
        fractions: list[float] = []
        prefix = params.get("to_fields_with_prefix")
        raw_into_dim = params.get("into_dim")
        into_dim_param: int | None = None
        if raw_into_dim is not None:
            if not isinstance(raw_into_dim, int):
                raise ValueError("split_bytes stats expects 'into_dim' to be an integer")
            into_dim_param = raw_into_dim

        if prefix is not None:
            for idx in range(num_bytes):
                field = outputs.get(f"{prefix}{idx}")
                if field is None or field.data.numel() == 0:
                    fractions.append(0.0)
                    continue
                nonzero = (field.data != 0).float().mean().item()
                fractions.append(float(nonzero))
        elif into_dim_param is not None:
            source_field_name = next(iter(inputs.keys()), None)
            field = outputs.get(source_field_name) if source_field_name else None
            if field is None or field.data.numel() == 0:
                fractions = [0.0] * num_bytes
            else:
                resolved_dim = into_dim_param
                if resolved_dim < 0 or resolved_dim >= field.data.ndim:
                    raise ValueError("split_bytes stats received invalid into_dim index")
                bytes_last = field.data.movedim(resolved_dim, -1)
                for idx in range(num_bytes):
                    plane = bytes_last[..., idx]
                    nonzero = (plane != 0).float().mean().item()
                    fractions.append(float(nonzero))
        else:
            return None

        stats: dict[str, Any] = {
            "num_bytes": num_bytes,
            "nonzero_fraction": fractions,
        }
        if level == "full" and num_bytes:
            byte_max: list[int] = []
            if prefix is not None:
                for idx in range(num_bytes):
                    field = outputs.get(f"{prefix}{idx}")
                    if field is None or field.data.numel() == 0:
                        byte_max.append(0)
                    else:
                        byte_max.append(int(field.data.max().item()))
            else:
                if into_dim_param is None:
                    raise ValueError("split_bytes stats missing 'into_dim' while computing byte_max")
                source_field_name = next(iter(inputs.keys()), None)
                field = outputs.get(source_field_name) if source_field_name else None
                if field is None or field.data.numel() == 0:
                    byte_max = [0] * num_bytes
                else:
                    resolved_dim = into_dim_param
                    if resolved_dim < 0 or resolved_dim >= field.data.ndim:
                        raise ValueError("split_bytes stats received invalid into_dim index")
                    bytes_last = field.data.movedim(resolved_dim, -1)
                    for idx in range(num_bytes):
                        plane = bytes_last[..., idx]
                        byte_max.append(int(plane.max().item()))
            stats["byte_max"] = byte_max
        return stats


class MeansSortBytesSignedlogU16(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        _ = verbose, kwargs

        input_fields = parentOp.input_fields
        field_name = next(iter(input_fields.keys()))
        means = input_fields[field_name].data

        prefix = str(params.get("to_fields_with_prefix", "means_sort_bytes_"))
        if not prefix:
            raise ValueError("means_sort_bytes_signedlog_u16 requires a non-empty to_fields_with_prefix")

        means_f32 = means.to(torch.float32)
        if means_f32.ndim != 2 or means_f32.shape[1] != 3:
            raise ValueError(
                "means_sort_bytes_signedlog_u16 expects rank-2 means tensor of shape [N, 3], "
                f"got {tuple(means_f32.shape)}"
            )

        mapped = torch.sign(means_f32) * torch.log1p(torch.abs(means_f32))
        min_vals = torch.amin(mapped, dim=0)
        max_vals = torch.amax(mapped, dim=0)

        eps = 1e-8
        value_range = (max_vals - min_vals).clamp_min(eps)
        normalized = (mapped - min_vals) / value_range

        scaled = normalized * 65535.0
        u16 = torch.round(scaled).clamp(0.0, 65535.0).to(torch.uint16)

        packed = u16.to(torch.int32)
        low = (packed & 0xFF).to(torch.uint8)
        high = ((packed >> 8) & 0xFF).to(torch.uint8)

        new_fields: dict[str, Field] = {
            f"{prefix}0": Field(low, parentOp),
            f"{prefix}1": Field(high, parentOp),
        }
        return new_fields, []


_ALLOWED_RGBA_PARAMS = {"endianness", "layout", "mode", "num_codewords", "num_components"}


def _normalize_rgba_params(transform_name: str, params: dict[str, Any]) -> tuple[str, str, str, int | None, int | None]:
    unexpected = set(params) - _ALLOWED_RGBA_PARAMS
    if unexpected:
        raise ValueError(f"{transform_name} received unsupported parameters: {sorted(unexpected)}")

    layout = params.get("layout", "rows_by_component")
    if layout != "rows_by_component":
        raise ValueError(f"Unsupported layout '{layout}' for {transform_name}")

    endianness = params.get("endianness", "little")
    if endianness != "little":
        raise ValueError(f"Unsupported endianness '{endianness}' for {transform_name}")

    mode = params.get("mode", "rgba32").lower()
    if mode != "rgba32":
        raise ValueError(f"Unsupported mode '{mode}' for {transform_name}")

    return layout, endianness, "rgba32", params.get("num_codewords"), params.get("num_components")


def _validate_rgba_shape(
    transform_name: str,
    *,
    shape_components: int,
    shape_codewords: int,
    num_components: int | None,
    num_codewords: int | None,
) -> tuple[int | None, int | None]:
    num_codewords_int = int(num_codewords) if num_codewords is not None else None
    if num_codewords_int is not None and shape_codewords != num_codewords_int:
        raise ValueError(f"{transform_name} expected {num_codewords_int} codewords, but tensor has {shape_codewords}")

    num_components_int = int(num_components) if num_components is not None else None
    if num_components_int is not None and shape_components != num_components_int:
        raise ValueError(
            f"{transform_name} expected {num_components_int} components, but tensor has {shape_components}"
        )

    return num_codewords_int, num_components_int


class PackF32AsRGBA(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()), None)
        if field_name is None:
            raise ValueError("pack_f32_as_rgba requires exactly one input field")

        field_data = input_fields[field_name].data

        if field_data.dtype != torch.float32:
            raise ValueError(f"pack_f32_as_rgba expects float32 input, received {field_data.dtype}")
        if field_data.ndim != 2:
            raise ValueError("pack_f32_as_rgba expects a rank-2 tensor of shape (components, codewords)")

        layout, endianness, mode, num_codewords, num_components = _normalize_rgba_params("pack_f32_as_rgba", params)
        num_codewords_int, num_components_int = _validate_rgba_shape(
            "pack_f32_as_rgba",
            shape_components=field_data.shape[0],
            shape_codewords=field_data.shape[1],
            num_components=num_components,
            num_codewords=num_codewords,
        )

        contiguous = field_data.contiguous()
        packed = contiguous.view(torch.uint8).view(*contiguous.shape, 4)

        new_fields = {field_name: Field(packed, parentOp)}

        decode_params: dict[str, Any] = {"layout": layout, "endianness": endianness, "mode": mode}
        if num_codewords_int is not None:
            decode_params["num_codewords"] = num_codewords_int
        if num_components_int is not None:
            decode_params["num_components"] = num_components_int

        decoding_update = [
            {
                "input_fields": [field_name],
                "transforms": [
                    {
                        "unpack_rgba_to_f32": decode_params,
                    }
                ],
            }
        ]

        return new_fields, decoding_update

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        return []


class UnpackRGBAtoF32(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()), None)
        if field_name is None:
            raise ValueError("unpack_rgba_to_f32 requires exactly one input field")

        field_data = input_fields[field_name].data

        if field_data.dtype != torch.uint8:
            raise ValueError(f"unpack_rgba_to_f32 expects uint8 input, received {field_data.dtype}")
        if field_data.ndim != 3 or field_data.shape[-1] != 4:
            raise ValueError("unpack_rgba_to_f32 expects a rank-3 tensor with trailing dimension 4")

        _layout, _endianness, _mode, num_codewords, num_components = _normalize_rgba_params(
            "unpack_rgba_to_f32", params
        )
        _validate_rgba_shape(
            "unpack_rgba_to_f32",
            shape_components=field_data.shape[0],
            shape_codewords=field_data.shape[1],
            num_components=num_components,
            num_codewords=num_codewords,
        )

        contiguous = field_data.contiguous()
        unpacked = contiguous.view(torch.float32).view(*contiguous.shape[:-1])

        new_fields = {field_name: Field(unpacked, parentOp)}
        return new_fields, []


class TileComponentsToMatrix(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field = input_fields[field_name]
        field_data = field.data

        tile_width_raw = params.get("tile_width", 0)
        tile_width_mode: str | None
        if isinstance(tile_width_raw, str):
            tile_width_mode = tile_width_raw.lower()
            if tile_width_mode not in {"grid"}:
                raise ValueError(f"tile_components_to_matrix received unsupported tile_width mode '{tile_width_raw}'")
            tile_width_param = 0
        else:
            tile_width_mode = None
            tile_width_param = int(tile_width_raw)

        if tile_width_param < 0:
            raise ValueError("tile_components_to_matrix received negative tile_width")

        component_dim_param = int(params.get("component_dim", -1))
        ndim = field_data.ndim
        component_dim = component_dim_param if component_dim_param >= 0 else ndim + component_dim_param
        if component_dim < 0 or component_dim >= ndim:
            raise ValueError("component_dim out of bounds for tile_components_to_matrix")

        orig_shape = list(field_data.shape)
        component_count = orig_shape[component_dim]
        if component_count == 0:
            raise ValueError("tile_components_to_matrix requires non-empty component dimension")

        permuted = field_data.movedim(component_dim, 0)
        flattened = permuted.reshape(component_count, -1)

        cols = flattened.shape[1]
        if cols == 0:
            raise ValueError("tile_components_to_matrix requires non-zero flattened width")

        if tile_width_mode == "grid":
            grid_side = math.isqrt(cols)
            if grid_side * grid_side != cols:
                raise ValueError(
                    "tile_components_to_matrix tile_width='grid' requires flattened columns to form a square grid"
                )
            tile_width = grid_side
        else:
            tile_width = cols if tile_width_param == 0 else tile_width_param
        if tile_width <= 0:
            raise ValueError("tile_components_to_matrix computed non-positive tile_width")

        pad = (tile_width - (cols % tile_width)) % tile_width
        if pad:
            padding = torch.zeros(
                (component_count, pad),
                dtype=flattened.dtype,
                device=flattened.device,
            )
            flattened = torch.cat((flattened, padding), dim=1)

        tile_rows = flattened.shape[1] // tile_width
        tiled = flattened.reshape(component_count * tile_rows, tile_width)

        new_field = Field(tiled, parentOp)
        new_fields = {field_name: new_field}

        decoding_update = [
            {
                "input_fields": [field_name],
                "transforms": [
                    {
                        "untile_components_from_matrix": {
                            "component_dim": component_dim,
                            "orig_shape": orig_shape,
                            "tile_width": tile_width,
                            "tile_rows": tile_rows,
                            "pad": pad,
                        }
                    }
                ],
            }
        ]
        return new_fields, decoding_update


class UntileComponentsFromMatrix(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        if field_data.ndim != 2:
            raise ValueError("untile_components_from_matrix expects rank-2 tensor")

        component_dim_param = params.get("component_dim")
        if component_dim_param is None:
            raise KeyError("untile_components_from_matrix missing component_dim parameter")
        component_dim = int(component_dim_param)

        orig_shape_param = params.get("orig_shape")
        if not isinstance(orig_shape_param, list):
            raise TypeError("untile_components_from_matrix requires list orig_shape parameter")
        orig_shape = [int(dim) for dim in orig_shape_param]

        tile_width_param = params.get("tile_width")
        tile_rows_param = params.get("tile_rows")
        if tile_width_param is None or tile_rows_param is None:
            raise KeyError("untile_components_from_matrix requires tile_width and tile_rows parameters")
        tile_width = int(tile_width_param)
        tile_rows = int(tile_rows_param)
        pad_value = params.get("pad", 0)
        pad = int(pad_value) if pad_value is not None else 0

        rows, cols = field_data.shape
        if cols != tile_width:
            raise ValueError(
                f"untile_components_from_matrix expected tile_width {tile_width}, but tensor has width {cols}"
            )

        component_count = orig_shape[component_dim]
        expected_rows = component_count * tile_rows
        if rows != expected_rows:
            raise ValueError(f"untile_components_from_matrix expected {expected_rows} rows, received {rows}")

        flattened = field_data.reshape(component_count, tile_rows * tile_width)
        if pad:
            flattened = flattened[:, :-pad]

        rest_shape = orig_shape[:component_dim] + orig_shape[component_dim + 1 :]
        restored = flattened.reshape((component_count, *rest_shape))
        restored = restored.movedim(0, component_dim)

        new_field = Field(restored, parentOp)
        new_fields = {field_name: new_field}
        return new_fields, []

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        return []


class Reindex(Transformation):
    @staticmethod
    def _flatten_indices(index_tensor: Tensor, device: torch.device) -> Tensor:
        return index_tensor.reshape(-1).to(device=device)

    @staticmethod
    def _match_primitive_dims(
        original_shape: torch.Size, primitive_dim: int, index_shape: torch.Size
    ) -> tuple[int, int]:
        running_product = 1
        primitive_dims = 0
        for dim in original_shape:
            running_product *= int(dim)
            primitive_dims += 1
            if running_product >= primitive_dim:
                break
        else:
            raise ValueError(
                "reindex could not match source tensor primitives to index tensor: "
                f"source_shape={tuple(original_shape)}, index_shape={tuple(index_shape)}"
            )
        return primitive_dims, running_product

    @staticmethod
    def _validate_indices(flat_indices: Tensor, limit: int) -> tuple[int, int] | None:
        if flat_indices.numel() == 0:
            return None
        min_index = int(flat_indices.min().item())
        max_index = int(flat_indices.max().item())
        if min_index < 0 or max_index >= limit:
            raise ValueError(
                f"reindex received indices outside valid range [0, {limit}): min={min_index}, max={max_index}"
            )
        return min_index, max_index

    @staticmethod
    def _reshape_source(
        original_data: Tensor, available_primitives: int, primitive_dims: int, index_shape: torch.Size
    ) -> tuple[Tensor, tuple[int, ...]]:
        component_shape = original_data.shape[primitive_dims:]
        component_size = int(math.prod(component_shape)) if component_shape else 1
        expected = available_primitives * component_size
        if expected != int(original_data.numel()):
            raise ValueError(
                "reindex could not reconcile source tensor shape with index tensor shape"
                f": source_shape={tuple(original_data.shape)}, index_shape={tuple(index_shape)}"
            )
        flat_source = original_data.reshape(available_primitives, component_size)
        return flat_source, component_shape

    @staticmethod
    def _restore_shape(gathered: Tensor, index_shape: torch.Size, component_shape: tuple[int, ...]) -> Tensor:
        if component_shape:
            return gathered.reshape(*index_shape, *component_shape)
        return gathered.reshape(*index_shape)

    @staticmethod
    def _reindex_fields(
        *,
        params: dict[str, Any],
        input_fields: dict[str, Field],
        parent_op: "Operation",
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        src_field_name = params["src_field"]
        index_field_name = params["index_field"]
        decode_index_field = params.get("decode_index_field")

        index_field = input_fields[index_field_name]
        original_field = input_fields[src_field_name]

        original_data = original_field.data
        index_tensor = index_field.data.to(torch.int64)

        if original_data.ndim == 0:
            raise ValueError("reindex expects source tensor with at least one dimension")

        index_shape = index_tensor.shape
        primitive_dim = int(index_tensor.numel())
        if primitive_dim == 0 and original_data.numel() > 0:
            raise ValueError("reindex received empty indices but source tensor is non-empty")

        flat_indices = Reindex._flatten_indices(index_tensor, original_data.device)
        primitive_dims, available_primitives = Reindex._match_primitive_dims(
            original_data.shape, primitive_dim, index_shape
        )
        Reindex._validate_indices(flat_indices, available_primitives)
        flat_source, component_shape = Reindex._reshape_source(
            original_data, available_primitives, primitive_dims, index_shape
        )
        gathered = flat_source[:0] if flat_indices.numel() == 0 else torch.index_select(flat_source, 0, flat_indices)
        reordered = Reindex._restore_shape(gathered, index_shape, component_shape)

        new_fields: dict[str, Field] = {src_field_name: Field(reordered, parent_op)}
        decoding_update: list[dict[str, Any]] = []

        if index_field.data.ndim > 1:
            decoding_update.append({
                "input_fields": [src_field_name],
                "transforms": [{"flatten": {"start_dim": 0, "end_dim": 1}}],
            })

        if decode_index_field is not None:
            decoding_update.append({
                "input_fields": [src_field_name, decode_index_field],
                "transforms": [
                    {
                        "reindex": {
                            "src_field": src_field_name,
                            "index_field": decode_index_field,
                        }
                    }
                ],
            })

        return new_fields, decoding_update

    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields
        if "src_field" in params and "index_field" in params:
            return Reindex._reindex_fields(params=params, input_fields=input_fields, parent_op=parentOp)
        raise ValueError(f"Unknown Reindex parameters: {params}")

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        src = params.get("src_field") or next(iter(inputs or {}), "src")
        idx = params.get("index_field", "indices")
        decode = params.get("decode_index_field")
        message = f"Gather {src} using indices from {idx}."
        if decode:
            message += f" Preserve {decode} to undo the permutation during decode."
        return message

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        src = params.get("src_field", "src")
        idx = params.get("index_field", "indices")
        lines = [
            f"indices = {idx}.reshape(-1)",
            f"component_size = {src}.numel() // indices.numel()",
            f"flat_src = {src}.reshape(-1, component_size)",
            "gathered = torch.index_select(flat_src, 0, indices)",
            f"return gathered.reshape(*{idx}.shape, component_size).view_as({src})",
        ]
        return "\n".join(lines)


class Combine(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        new_fields: dict[str, Field] = {}
        field_data: Tensor = torch.empty(0)
        decoding_update: list[dict[str, Any]] = []

        match params:
            case {"method": "bytes", "to_field": to_field_name}:
                num_bytes = len(parentOp.input_fields)

                if num_bytes < 2 or num_bytes > 8:
                    raise ValueError("num_bytes must be between 2 and 8")

                byte_tensors: list[Tensor] = [
                    parentOp.input_fields[source_field_name].data for source_field_name in parentOp.input_fields
                ]

                target_dtype = torch.int32 if num_bytes <= 4 else torch.int64

                field_data = byte_tensors[0].to(target_dtype)

                for i, byte_tensor in enumerate(byte_tensors):
                    if byte_tensor.dtype != torch.uint8:
                        raise ValueError(f"Source tensor {i} must be of type uint8")
                    field_data = field_data | (byte_tensor.to(target_dtype) << (i * 8))

                new_fields[to_field_name] = Field(field_data, parentOp)

            case {
                "method": "bytes_dim",
                "to_field": to_field_name,
                "from_dim": from_dim_param,
                "num_bytes": num_bytes_param,
                "dtype": dtype_str,
            }:
                if len(parentOp.input_fields) != 1:
                    raise ValueError("combine bytes_dim requires exactly one input field")

                source_field = next(iter(parentOp.input_fields.values()))
                byte_tensor = source_field.data

                if byte_tensor.dtype != torch.uint8:
                    raise ValueError("combine bytes_dim expects uint8 input data")

                num_bytes = int(num_bytes_param)
                if num_bytes < 2 or num_bytes > 8:
                    raise ValueError("combine bytes_dim requires 2-8 bytes")

                resolved_dim = _normalize_dim(byte_tensor.ndim, int(from_dim_param))
                if byte_tensor.shape[resolved_dim] != num_bytes:
                    raise ValueError(
                        f"combine bytes_dim expected dimension size {num_bytes}, got {byte_tensor.shape[resolved_dim]}"
                    )

                target_dtype_opt: torch.dtype | None = _STR_TO_INT_DTYPE.get(str(dtype_str))
                if target_dtype_opt is None:
                    raise ValueError(f"combine bytes_dim received unsupported dtype '{dtype_str}'")
                target_dtype = target_dtype_opt

                bytes_last = byte_tensor.movedim(resolved_dim, -1)
                result = torch.zeros(bytes_last.shape[:-1], dtype=target_dtype, device=bytes_last.device)
                for idx in range(num_bytes):
                    result = result | (bytes_last[..., idx].to(target_dtype) << (idx * 8))

                new_fields[to_field_name] = Field(result, parentOp)

            case {"method": "sum", "to_field": to_field_name}:
                if not parentOp.input_fields:
                    raise ValueError("combine sum requires at least one input field")

                sum_tensors: list[Tensor] = [
                    parentOp.input_fields[source_field_name].data for source_field_name in parentOp.input_fields
                ]

                result = sum_tensors[0]
                for tensor in sum_tensors[1:]:
                    result = result + tensor.to(result.dtype)

                new_fields[to_field_name] = Field(result, parentOp)

            case {"method": method, "dim": dim, "to_field": to_field_name}:
                tensors: list[Tensor] = [
                    parentOp.input_fields[source_field_name].data for source_field_name in parentOp.input_fields
                ]
                decoding_update_dict = {
                    "input_fields": [to_field_name],
                    "transforms": [
                        {
                            "split": {
                                "dim": dim,
                                "to_field_list": list(parentOp.input_fields),
                            }
                        }
                    ],
                }
                if method == "stack":
                    field_data = torch.stack(tensors, dim=dim)
                    decoding_update_dict["transforms"][0]["split"]["squeeze"] = (True,)
                elif method == "concat":
                    field_data = torch.cat(tensors, dim=dim)
                    decoding_update_dict["transforms"][0]["split"]["squeeze"] = False
                elif method == "stack-zeros":
                    zeros = torch.zeros(tensors[0].shape, dtype=tensors[0].dtype, device=tensors[0].device)
                    tensors.append(zeros)
                    field_data = torch.stack(tensors, dim=dim)
                    decoding_update_dict["transforms"][0]["split"]["squeeze"] = True
                    decoding_update_dict["transforms"][0]["split"]["to_field_list"] = [
                        *list(parentOp.input_fields),
                        "_",
                    ]

                else:
                    raise ValueError(f"Unsupported combine method: {method}")
                decoding_update_dict["transforms"][0]["split"]["split_size_or_sections"] = [
                    t.shape[dim] if dim < len(t.shape) else 1 for t in tensors
                ]
                decoding_update.append(decoding_update_dict)
                new_fields[to_field_name] = Field(field_data, parentOp)
            case _:
                raise ValueError(f"Unknown Combine parameters: {params}")

        return new_fields, decoding_update


class AddResidualMod256(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        _ = verbose, kwargs

        to_field_name = params.get("to_field")
        if not isinstance(to_field_name, str) or not to_field_name:
            raise ValueError("add_residual_mod256 requires a non-empty to_field")

        offset = int(params.get("offset", 128))
        modulus = int(params.get("modulus", 256))

        if len(parentOp.input_fields) != 2:
            raise ValueError("add_residual_mod256 requires exactly two input fields (base, residual)")

        base_name, residual_name = list(parentOp.input_fields)
        base = parentOp.input_fields[base_name].data
        residual = parentOp.input_fields[residual_name].data

        base_i32 = base.to(torch.int32)
        residual_i32 = residual.to(torch.int32) - offset

        summed = base_i32 + residual_i32
        wrapped = torch.remainder(summed, modulus)
        out_u8 = wrapped.to(torch.uint8)

        return {to_field_name: Field(out_u8, parentOp)}, []


class Lookup(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        match params:
            case {
                "labels": _labels,
                "table": _table,
                "to_field": _to_field,
                "component_dim": _component_dim,
                **_rest,
            } as codebook_params:
                new_fields = _lookup_codebook_fields(
                    parent_op=parentOp,
                    params=codebook_params,
                    input_fields=input_fields,
                )
            case {"labels": from_field, "table": to_field, "to_field": to_field_name}:
                labels_tensor = input_fields[from_field].data
                table_tensor = input_fields[to_field].data

                # Fast path: integer labels that are not UV triplets index directly
                is_uv_triplet = labels_tensor.ndim >= 1 and labels_tensor.shape[-1] == 3
                direct_index = (labels_tensor.ndim == 0) or not is_uv_triplet

                if direct_index:
                    # SOG-web-png stores labels range-stretched to 0..65535; with fewer clusters they decode to floats
                    # near the label (round, do not truncate). Integer labels are unchanged.
                    idx = labels_tensor.round().to(torch.int64).squeeze(-1)
                    values = table_tensor[idx]
                else:
                    # UV labels path: last channel encodes (u, v, _)
                    k = int(table_tensor.shape[0])
                    grid_side = math.isqrt(k)
                    if grid_side * grid_side != k:
                        raise ValueError(
                            "lookup with UV labels requires table's first dimension to be a perfect square"
                        )
                    u = labels_tensor[..., 0].to(torch.int64)
                    v = labels_tensor[..., 1].to(torch.int64)
                    if torch.any(u < 0) or torch.any(v < 0) or torch.any(u >= grid_side) or torch.any(v >= grid_side):
                        raise ValueError("lookup with UV labels received out-of-bounds coordinates")
                    idx = v * grid_side + u
                    values = table_tensor[idx]

                new_fields = {to_field_name: Field(values, parentOp)}
            case _:
                raise ValueError(f"Unknown lookup parameters: {params}")

        return new_fields, []


def _lookup_codebook_fields(
    *,
    parent_op: "Operation",
    params: dict[str, Any],
    input_fields: dict[str, Field],
) -> dict[str, Field]:
    from_field = params["labels"]
    table_field = params["table"]
    to_field_name = params["to_field"]

    labels_tensor = input_fields[from_field].data

    # Handle reshape before lookup if needed (for PNG I/O that drops trailing size-1 dimensions)
    reshape_labels_shape = params.get("reshape_labels_before_lookup")
    if reshape_labels_shape is not None:
        labels_tensor = labels_tensor.reshape(*reshape_labels_shape)
        input_fields = {**input_fields, from_field: Field(labels_tensor, parent_op)}

    component_dim = _normalize_component_dim(labels_tensor.ndim, int(params["component_dim"]))
    scope = params.get("codebook_scope", "per_component")
    if scope not in {"per_component", "shared_across_components"}:
        raise ValueError(f"Unsupported codebook_scope '{scope}' for lookup")

    table_tensor = input_fields[table_field].data
    if table_tensor.ndim != 2:
        raise ValueError("codebook lookup expects a rank-2 codebook tensor")

    moved_labels = torch.movedim(labels_tensor.to(torch.int64), component_dim, 0)
    num_components = moved_labels.shape[0]
    codewords = table_tensor.shape[1]

    if scope == "per_component":
        if table_tensor.shape[0] != num_components:
            raise ValueError(
                "codebook lookup expected codebook rows to match component count; "
                f"received {table_tensor.shape[0]} rows and {num_components} components"
            )
        expanded = table_tensor
    else:
        if table_tensor.shape[0] != 1:
            raise ValueError("shared_across_components codebook must have exactly one row")
        expanded = table_tensor.expand(num_components, codewords)

    gather_indices = moved_labels.reshape(num_components, -1)
    if gather_indices.numel() == 0:
        raise ValueError("codebook lookup received an empty labels tensor")
    if int(gather_indices.min().item()) < 0 or int(gather_indices.max().item()) >= codewords:
        raise ValueError("codebook lookup encountered label indices outside the valid range")

    restored = torch.gather(expanded, 1, gather_indices).reshape_as(moved_labels)
    restored = torch.movedim(restored, 0, component_dim)
    restored = _maybe_normalize_unit_sphere_tensor(
        restored, dim=component_dim, enabled=bool(params.get("normalize_unit_sphere"))
    )
    return {to_field_name: Field(restored.to(table_tensor.dtype), parent_op)}


class TileChannels(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        channel_dim = int(params.get("channel_dim", -1))
        tile_dim = int(params.get("tile_dim", -2))
        append_channel_dim = bool(params.get("append_channel_dim", True))

        ndim = field_data.ndim
        if ndim == 0:
            raise ValueError("tile_channels requires a tensor with at least one dimension")

        channel_dim = channel_dim if channel_dim >= 0 else ndim + channel_dim
        tile_dim = tile_dim if tile_dim >= 0 else ndim + tile_dim

        if channel_dim < 0 or channel_dim >= ndim:
            raise ValueError(f"Invalid channel_dim {params.get('channel_dim')} for tensor with {ndim} dimensions")
        if tile_dim < 0 or tile_dim >= ndim:
            raise ValueError(f"Invalid tile_dim {params.get('tile_dim')} for tensor with {ndim} dimensions")
        if channel_dim == tile_dim:
            raise ValueError("channel_dim and tile_dim must be different for tile_channels")

        num_channels = field_data.shape[channel_dim]
        if num_channels <= 0:
            raise ValueError("Cannot tile channels when the channel dimension has zero length")

        tiled = tile_channels_tensor(
            field_data,
            channel_dim=channel_dim,
            tile_dim=tile_dim,
            append_channel_dim=append_channel_dim,
        )

        new_fields = {field_name: Field(tiled, parentOp)}
        decoding_update = [
            {
                "input_fields": [field_name],
                "transforms": [
                    {
                        "untile_channels": {
                            "channel_dim": channel_dim,
                            "tile_dim": tile_dim,
                            "channels": int(num_channels),
                            "append_channel_dim": append_channel_dim,
                        }
                    }
                ],
            }
        ]

        return new_fields, decoding_update


class UntileChannels(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        field_name = next(iter(input_fields.keys()))
        field_data = input_fields[field_name].data

        append_channel_dim = bool(params.get("append_channel_dim", True))
        num_channels = int(params.get("channels", 0))
        channel_dim = int(params.get("channel_dim", -1))
        tile_dim = int(params.get("tile_dim", -2))

        ndim = field_data.ndim
        if append_channel_dim:
            if ndim == 0:
                raise ValueError("untile_channels expects rank >= 1 when append_channel_dim is true")
            if field_data.shape[-1] != 1:
                raise ValueError("untile_channels expected trailing channel dimension of size 1")
            ndim -= 1

        if ndim == 0:
            raise ValueError("untile_channels requires tensor with at least one dimension after squeeze")
        if num_channels <= 0:
            raise ValueError("untile_channels requires a positive number of channels")

        channel_dim = channel_dim if channel_dim >= 0 else ndim + channel_dim
        tile_dim = tile_dim if tile_dim >= 0 else ndim + tile_dim

        if channel_dim < 0 or channel_dim > ndim:
            raise ValueError(f"Invalid channel_dim {params.get('channel_dim')} for untile_channels")
        if tile_dim < 0 or tile_dim >= ndim:
            raise ValueError(f"Invalid tile_dim {params.get('tile_dim')} for untile_channels")
        if channel_dim == tile_dim:
            raise ValueError("channel_dim and tile_dim must differ for untile_channels")

        cat_dim = tile_dim if tile_dim < channel_dim else tile_dim - 1
        if append_channel_dim and field_data.shape[-1] != 1:
            raise ValueError("untile_channels expected trailing channel dimension of size 1")
        data_for_check = field_data.squeeze(-1) if append_channel_dim else field_data
        if data_for_check.shape[cat_dim] % num_channels != 0:
            raise ValueError("Cannot untile channels: concatenated dimension is not divisible by channels")

        restored = untile_channels_tensor(
            field_data,
            channels=num_channels,
            channel_dim=channel_dim,
            tile_dim=tile_dim,
            append_channel_dim=append_channel_dim,
        )

        new_fields = {field_name: Field(restored, parentOp)}
        return new_fields, []


class SimpleQuantize(Transformation):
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
        torch_dtype_to_str = {
            torch.float64: "float64",
            torch.float32: "float32",
            torch.uint8: "uint8",
            torch.uint16: "uint16",
            torch.uint32: "uint32",
            torch.int32: "int32",
        }
        match params:
            case {"min": min_val, "max": max_val, "dim": dim, "dtype": dtype_str, "round_to_int": round_to_int}:
                min_val_f = float(min_val)
                max_val_f = float(max_val)

                min_vals = torch.amin(field_data, dim=[d for d in range(field_data.ndim) if d != dim])
                max_vals = torch.amax(field_data, dim=[d for d in range(field_data.ndim) if d != dim])

                eps = 1e-8
                field_range = (max_vals - min_vals).clamp_min(eps)

                normalized = (field_data - min_vals) / field_range
                # Round before shifting by min, so a shifted code range holds the same codes plus the offset.
                span = max_val_f - min_val_f
                field_data = (normalized * span).clamp(0.0, span)

                decoding_update.append({
                    "input_fields": [field_name],
                    "transforms": [
                        {
                            "simple_quantize": {
                                "min_values": min_vals.tolist() if min_vals.ndim > 0 else [min_vals.item()],
                                "max_values": max_vals.tolist() if max_vals.ndim > 0 else [max_vals.item()],
                                "dim": dim,
                                "dtype": torch_dtype_to_str[field_data.dtype],
                                "round_to_int": False,  # in backmapping usually don't want rounding, right?
                            }
                        }
                    ],
                })

                if round_to_int:
                    field_data = torch.round(field_data)
                field_data = convert_to_dtype(field_data + min_val_f, dtype_str)

            case {
                "min_values": min_values,
                "max_values": max_values,
                "dim": dim,
                "dtype": dtype_str,
                "round_to_int": round_to_int,
            }:
                field_data_f32 = field_data.to(torch.float32)
                min_tensor = torch.tensor(min_values, device=field_data.device, dtype=torch.float32)
                max_tensor = torch.tensor(max_values, device=field_data.device, dtype=torch.float32)

                # create a shape that's 1 everywhere but in dim, where it has the size of min_values
                # e.g. [1, 1, 3] for dim=2 with 3 min_values
                view_shape = [1 if d != dim else -1 for d in range(field_data.dim())]

                min_tensor = min_tensor.view(view_shape)
                max_tensor = max_tensor.view(view_shape)

                field_range = max_tensor - min_tensor
                field_range[field_range == 0] = 1.0

                # The codes are normalised by their observed range, so a code offset (quaternion codes from 1)
                # decodes to the same values.
                field_data = minmax(field_data_f32)
                field_data = field_data * field_range + min_tensor

                if round_to_int:
                    field_data = torch.round(field_data)
                field_data = convert_to_dtype(field_data, dtype_str)

            case _:
                raise ValueError(f"Unknown simple_quantize parameters: {params}")
        new_fields[field_name] = Field(field_data, parentOp)
        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        field_name = next(iter(inputs or {}), "tensor")
        dtype = params.get("dtype")
        dim = params.get("dim")
        min_val = params.get("min")
        max_val = params.get("max")
        if dtype is None:
            return None
        if min_val is not None and max_val is not None:
            return f"Quantize {field_name} along dim {dim} into [{min_val}, {max_val}] as {dtype}."
        return f"Quantize {field_name} channel-wise along dim {dim} into dtype {dtype}."

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        dim = params.get("dim", -1)
        dtype = params.get("dtype", "uint8")
        round_flag = params.get("round_to_int", False)
        lines = [
            "lo, hi = params['min'], params['max']  # scalars or per-channel",
            f"mins = tensor.amin(dim={dim}, keepdim=True)",
            f"maxs = tensor.amax(dim={dim}, keepdim=True)",
            "scale = (maxs - mins).clamp_min(1e-8)",
            "normalized = (tensor - mins) / scale",
            "quantized = normalized * (hi - lo) + lo  # lo/hi from params",
        ]
        if round_flag:
            lines.append("quantized = torch.round(quantized)")
        lines.append(f"return quantized.to(torch.{dtype})")
        return "\n".join(lines)

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""

        dynamic_params_config: list[dict[str, Any]] = []
        max_val = 0
        match params["dtype"]:
            case "uint8":
                max_val = 8
            case "uint16":
                max_val = 16
            case "uint32":
                max_val = 32
            case _:
                raise ValueError(f"Incompatible dtype {params['dtype']}")

        dynamic_params_config.append({
            "label": "n bits",
            "type": "number",
            "min": 1,
            "max": max_val,
            "step": 1,
            "dtype": int,
            "set": "max",
            "mapping": lambda x: 2**x - 1,
            "inverse_mapping": lambda x: np.log2(x + 1),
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
        field_name = next(iter(outputs.keys()), None)
        if field_name is None:
            return None
        result_field = outputs[field_name]
        data = result_field.data
        if data.numel() == 0:
            return None
        data_float = data.to(torch.float32)
        stats: dict[str, Any] = {
            "dtype": str(data.dtype).replace("torch.", ""),
            "min": float(data_float.min().item()),
            "max": float(data_float.max().item()),
            "zero_fraction": float((data == 0).float().mean().item()),
        }
        if level == "full":
            stats["mean"] = float(data_float.mean().item())
            stats["std"] = float(data_float.std(unbiased=False).item())
        return stats
