from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from ..models.gaussians import Gaussians


@dataclass(slots=True)
class _AttrSpec:
    name: str
    getter: Callable[[Gaussians], torch.Tensor]
    component_labels: tuple[str, ...] | None
    component_axis: int


def _make_spec(
    name: str,
    getter: Callable[[Gaussians], torch.Tensor],
    component_labels: Sequence[str] | None,
    component_axis: int = -1,
) -> _AttrSpec:
    labels = tuple(component_labels) if component_labels is not None else None
    return _AttrSpec(name=name, getter=getter, component_labels=labels, component_axis=component_axis)


_ATTRIBUTE_SPECS: tuple[_AttrSpec, ...] = (
    _make_spec("means", lambda g: g.means.data, ("x", "y", "z")),
    _make_spec("scales", lambda g: g.scales.data, ("x", "y", "z")),
    _make_spec("opacities", lambda g: g.opacities.data, None),
    _make_spec("quaternions", lambda g: g.quaternions.data, ("w", "x", "y", "z")),
)


def _tensor_stats(tensor: torch.Tensor) -> dict[str, Any]:
    if tensor.numel() == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "std": float("nan"),
            "unique_count": 0,
            "unique_ratio": float("nan"),
        }

    if tensor.ndim == 0:
        flat = tensor.reshape(-1)
        minimum = maximum = mean = tensor
        std = torch.zeros((), dtype=flat.dtype)
        unique_count = 1
        ratio = 1.0
    else:
        flat = tensor.reshape(-1)
        minimum = flat.min()
        maximum = flat.max()
        mean = flat.mean()
        std = flat.std(unbiased=False)

        num_vectors = tensor.shape[0]
        if num_vectors == 0:
            unique_count = 0
            ratio = float("nan")
        else:
            vectors = tensor.reshape(num_vectors, -1)
            unique_vectors = torch.unique(vectors, dim=0)
            unique_count = int(unique_vectors.size(0))
            ratio = unique_count / num_vectors if num_vectors > 0 else float("nan")

    return {
        "min": float(minimum.item()),
        "max": float(maximum.item()),
        "mean": float(mean.item()),
        "std": float(std.item()),
        "unique_count": unique_count,
        "unique_ratio": float(ratio),
    }


def _component_stats(
    label_prefix: str,
    tensor: torch.Tensor,
    labels: Sequence[str],
    axis: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, component in enumerate(labels):
        slice_tensor = torch.select(tensor, dim=axis, index=idx)
        rows.append({
            "label": f"{label_prefix} {component}",
            "depth": 1,
            "stats": _tensor_stats(slice_tensor),
        })
    return rows


def _append_attribute_rows(
    rows: list[dict[str, Any]],
    *,
    label: str,
    input_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    component_labels: Sequence[str] | None,
    component_axis: int,
) -> None:
    rows.append({
        "label": label,
        "depth": 0,
        "input": _tensor_stats(input_tensor),
        "output": _tensor_stats(output_tensor),
    })

    if component_labels is None:
        return

    input_components = _component_stats(label, input_tensor, component_labels, component_axis)
    output_components = _component_stats(label, output_tensor, component_labels, component_axis)
    for input_row, output_row in zip(input_components, output_components, strict=False):
        rows.append({
            "label": input_row["label"],
            "depth": 1,
            "input": input_row["stats"],
            "output": output_row["stats"],
        })


def _iter_sh_bands(
    input_tensor: torch.Tensor, output_tensor: torch.Tensor
) -> Iterable[tuple[str, torch.Tensor, torch.Tensor]]:
    if input_tensor.numel() == 0 or output_tensor.numel() == 0:
        return

    num_coeffs = min(input_tensor.shape[1], output_tensor.shape[1])
    if num_coeffs == 0:
        return

    degree = round(math.sqrt(num_coeffs) - 1)
    expected = (degree + 1) ** 2
    if expected != num_coeffs:
        # Fallback: treat the available coefficients as a single band.
        yield ("sh", input_tensor[:, :num_coeffs, :], output_tensor[:, :num_coeffs, :])
        return

    start = 0
    for band in range(degree + 1):
        count = 2 * band + 1
        end = start + count
        yield (f"sh_{band}", input_tensor[:, start:end, :], output_tensor[:, start:end, :])
        start = end


def compute_attribute_stats(
    input_gaussians: Gaussians,
    output_gaussians: Gaussians,
) -> list[dict[str, Any]]:
    """Compute per-attribute statistics for input and round-trip gaussians."""

    rows: list[dict[str, Any]] = []

    for spec in _ATTRIBUTE_SPECS:
        input_tensor = spec.getter(input_gaussians)
        output_tensor = spec.getter(output_gaussians)
        _append_attribute_rows(
            rows,
            label=spec.name,
            input_tensor=input_tensor,
            output_tensor=output_tensor,
            component_labels=spec.component_labels,
            component_axis=spec.component_axis,
        )

    input_sh = input_gaussians.sh.data
    output_sh = output_gaussians.sh.data
    for label, input_band, output_band in _iter_sh_bands(input_sh, output_sh):
        _append_attribute_rows(
            rows,
            label=label,
            input_tensor=input_band,
            output_tensor=output_band,
            component_labels=("r", "g", "b"),
            component_axis=-1,
        )

    return rows


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.element_size() * tensor.numel())


def compute_raw_field_bytes(gaussians: Gaussians) -> dict[str, Any]:
    """Return raw byte counts for base gaussian fields."""

    fields: dict[str, dict[str, Any]] = {}
    total = 0

    def _ensure_entry(name: str) -> dict[str, Any]:
        entry = fields.setdefault(name, {"name": name, "raw_bytes": 0, "modes": {}})
        return entry

    def _add_bytes(name: str, value: int) -> dict[str, Any] | None:
        nonlocal total
        if value <= 0:
            return None
        entry = _ensure_entry(name)
        entry["raw_bytes"] += int(value)
        total += int(value)
        return entry

    def _assign_mode(entry: dict[str, Any] | None, mode: str, values: dict[str, int]) -> None:
        if entry is None:
            return
        filtered = {key: int(val) for key, val in values.items() if val > 0}
        if not filtered:
            return
        modes = entry.setdefault("modes", {})
        mode_map = modes.setdefault(mode, {})
        for key, val in filtered.items():
            mode_map[key] = mode_map.get(key, 0) + val

    _add_bytes("means", _tensor_nbytes(gaussians.means.data))

    opacities_tensor = gaussians.opacities.data
    _add_bytes("opacities", _tensor_nbytes(opacities_tensor))

    quat_tensor = gaussians.quaternions.data
    scale_tensor = gaussians.scales.data
    quat_bytes = _tensor_nbytes(quat_tensor)
    scale_bytes = _tensor_nbytes(scale_tensor)
    cov_entry = _add_bytes("covariances", quat_bytes + scale_bytes)
    _assign_mode(cov_entry, "quat_scale", {"quaternions": quat_bytes, "scales": scale_bytes})

    sh_tensor = gaussians.sh.data
    sh_entry = _add_bytes("sh", _tensor_nbytes(sh_tensor))

    if sh_tensor.ndim >= 2 and sh_tensor.shape[1] >= 1:
        dc_tensor = sh_tensor[:, :1, :]
        rest_tensor = sh_tensor[:, 1:, :]
        _assign_mode(
            sh_entry,
            "dc_rest",
            {
                "dc": _tensor_nbytes(dc_tensor),
                "rest": _tensor_nbytes(rest_tensor),
            },
        )

        num_coeffs = sh_tensor.shape[1]
        degree = round(math.sqrt(num_coeffs) - 1)
        expected = (degree + 1) ** 2
        if expected == num_coeffs:
            band_values: dict[str, int] = {}
            start = 0
            for band in range(degree + 1):
                width = 2 * band + 1
                end = start + width
                band_slice = sh_tensor[:, start:end, :]
                band_values[str(band)] = _tensor_nbytes(band_slice)
                start = end
            _assign_mode(sh_entry, "bands", band_values)

    return {
        "total_bytes": total,
        "fields": fields,
    }
