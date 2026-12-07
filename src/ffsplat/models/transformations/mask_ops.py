"""Mask-based tensor transformations."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, override

import torch
from torch import Tensor

from ..fields import Field
from .base import Transformation

if TYPE_CHECKING:
    from ..fields import Operation


_INTEGER_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


class PruneActiveMask(Transformation):
    """Remove inactive primitives using an `active_mask` tensor.

    The transform expects an input mask named ``active_mask`` unless overridden via
    ``mask_field``. All other input fields (or an explicit ``fields`` list) are pruned
    along their leading dimension using the mask entries that equal ``255``. The mask
    field is not emitted in the outputs.
    """

    @staticmethod
    def _validate_mask(name: str, tensor: Tensor) -> Tensor:
        if tensor.dtype not in _INTEGER_DTYPES:
            raise TypeError(f"{name} must use an integer dtype, received {tensor.dtype}")

        if tensor.ndim == 2 and tensor.shape[1] == 1:
            tensor = tensor.reshape(-1)
        elif tensor.ndim != 1:
            raise ValueError(f"{name} must be a 1D tensor; received rank {tensor.ndim}")

        if tensor.numel() == 0:
            raise ValueError(f"{name} must contain at least one element")

        unique_vals = torch.unique(tensor)
        if unique_vals.numel() > 2:
            raise ValueError(f"{name} may only contain 0 or 255, received {unique_vals.tolist()}")

        for invalid in unique_vals:
            if int(invalid.item()) not in (0, 255):
                raise ValueError(f"{name} may only contain 0 or 255, received {unique_vals.tolist()}")

        return tensor.to(torch.int64)

    @staticmethod
    def _resolve_targets(
        input_fields: dict[str, Field],
        *,
        mask_field_name: str,
        explicit_targets: Iterable[str] | None,
    ) -> list[str]:
        if explicit_targets is None:
            return [name for name in input_fields if name != mask_field_name]

        targets: list[str] = []
        for field_name in explicit_targets:
            if field_name == mask_field_name:
                raise ValueError("fields list must not include the mask field itself")
            if field_name not in input_fields:
                raise KeyError(f"Unknown field '{field_name}' in prune_active_mask configuration")
            targets.append(field_name)
        if not targets:
            raise ValueError("fields list must contain at least one entry")
        return targets

    @staticmethod
    @override
    def apply(
        params: dict[str, Any],
        parentOp: Operation,
        verbose: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        mask_field_name = str(params.get("mask_field", "active_mask"))
        if mask_field_name not in input_fields:
            raise KeyError(f"prune_active_mask requires input field '{mask_field_name}'")

        mask_field = input_fields[mask_field_name]
        mask_tensor = PruneActiveMask._validate_mask(mask_field_name, mask_field.data)

        active_flags = mask_tensor == 255
        active_indices = torch.nonzero(active_flags, as_tuple=False).squeeze(-1)
        if active_indices.dtype != torch.int64:
            active_indices = active_indices.to(torch.int64)

        pruned_fields_names = PruneActiveMask._resolve_targets(
            input_fields,
            mask_field_name=mask_field_name,
            explicit_targets=params.get("fields"),
        )

        num_mask_entries = int(mask_tensor.shape[0])
        new_fields: dict[str, Field] = {}

        for field_name in pruned_fields_names:
            field = input_fields[field_name]
            data = field.data
            if data.shape[0] != num_mask_entries:
                raise ValueError(
                    f"Field '{field_name}' length {data.shape[0]} does not match mask length {num_mask_entries}"
                )

            indices = active_indices.to(data.device)
            pruned = data.index_select(0, indices) if indices.numel() else data[:0]
            new_fields[field_name] = Field(pruned, parentOp)

        return new_fields, []


class PadToGridWithMask(Transformation):
    """Pad primitive tensors up to a square grid and emit an active-mask field."""

    @staticmethod
    def _resolve_side_length(num_primitives: int, align_multiple: int | None) -> int:
        if num_primitives <= 0:
            raise ValueError("pad_to_grid_with_mask requires at least one primitive")

        side = math.isqrt(num_primitives)
        if side * side < num_primitives:
            side += 1

        if align_multiple is not None:
            if align_multiple <= 0:
                raise ValueError("align_multiple must be a positive integer")
            remainder = side % align_multiple
            if remainder:
                side += align_multiple - remainder

        return side

    @staticmethod
    def _resolve_fill_spec(field_name: str, tensor: Tensor, spec: Any) -> Tensor | float:
        if spec is not None:
            if isinstance(spec, int | float):
                return float(spec)
            if isinstance(spec, list | tuple):
                return torch.tensor(spec, dtype=tensor.dtype, device=tensor.device)
            if isinstance(spec, torch.Tensor):
                return spec.to(dtype=tensor.dtype, device=tensor.device)
            raise TypeError(f"Unsupported pad_fill specification for field '{field_name}'")

        if field_name == "quaternions":
            return torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=tensor.dtype, device=tensor.device)

        if field_name == "opacities":
            return float(tensor.min().item())

        return torch.zeros(tensor.shape[1:], dtype=tensor.dtype, device=tensor.device)

    @staticmethod
    def _pad_tensor(field_name: str, data: Tensor, pad_count: int, fill_spec: Any) -> Tensor:
        if pad_count == 0:
            return data

        fill_value = PadToGridWithMask._resolve_fill_spec(field_name, data, fill_spec)
        pad_shape = (pad_count, *data.shape[1:])

        if isinstance(fill_value, torch.Tensor):
            shaped = fill_value.reshape((1, *fill_value.shape))
            fill_tensor = shaped.expand(pad_count, *shaped.shape[1:])
        else:
            fill_tensor = torch.full(pad_shape, float(fill_value), dtype=data.dtype, device=data.device)

        return torch.cat((data, fill_tensor), dim=0)

    @staticmethod
    @override
    def apply(
        params: dict[str, Any],
        parentOp: Operation,
        verbose: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields
        if not input_fields:
            raise ValueError("pad_to_grid_with_mask requires at least one input field")

        mask_field_name = str(params.get("mask_field", "active_mask"))
        align_multiple_param = params.get("align_multiple")
        align_multiple = int(align_multiple_param) if align_multiple_param is not None else None
        pad_fill: dict[str, Any] = params.get("pad_fill", {})

        field_names = list(input_fields.keys())
        base_length = input_fields[field_names[0]].data.shape[0]
        for field_name in field_names[1:]:
            if input_fields[field_name].data.shape[0] != base_length:
                raise ValueError("All input fields must share the same length along dimension 0")

        target_side = PadToGridWithMask._resolve_side_length(base_length, align_multiple)
        target_count = target_side * target_side
        pad_count = target_count - base_length
        if pad_count < 0:
            raise ValueError("Computed negative padding; check alignment parameters")

        new_fields: dict[str, Field] = {}
        for field_name in field_names:
            tensor = input_fields[field_name].data
            fill_spec = pad_fill.get(field_name)
            padded = PadToGridWithMask._pad_tensor(field_name, tensor, pad_count, fill_spec)
            new_fields[field_name] = Field(padded, parentOp)

        device = input_fields[field_names[0]].data.device
        mask = torch.zeros(target_count, dtype=torch.uint8, device=device)
        mask[:base_length] = 255
        new_fields[mask_field_name] = Field(mask, parentOp)

        decoding_update = [
            {
                "input_fields": [*field_names, mask_field_name],
                "transforms": [
                    {
                        "prune_active_mask": {
                            "mask_field": mask_field_name,
                            "fields": field_names,
                        }
                    }
                ],
            }
        ]

        return new_fields, decoding_update


class MakeGridIndices(Transformation):
    """Create raster-order grid indices (0..N-1) reshaped to a square grid."""

    @staticmethod
    @override
    def apply(
        params: dict[str, Any],
        parentOp: Operation,
        verbose: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields
        if not input_fields:
            raise ValueError("make_grid_indices requires at least one input field")

        to_field = str(params.get("to_field", "grid_indices"))

        example = next(iter(input_fields.values())).data
        count = int(example.shape[0])
        side = math.isqrt(count)
        if side * side != count:
            raise ValueError("make_grid_indices requires a perfect-square primitive count")

        indices = torch.arange(count, device=example.device, dtype=torch.int64).reshape(side, side)
        return {to_field: Field(indices, parentOp)}, []
