"""SOG-XT core: differentiable(ish) structure + quantize/dequantize.

This module is intentionally free of container I/O concerns:
- No file codecs (PNG/WebP/AVIF/JPEG)
- No SceneContainer or container_meta.yaml patching

It implements:
- Discrete structure refresh (padding/PLAS ordering, SH-rest VQ labels, quant ranges)
- Quantized image construction (SogXtQuantizedImages + SogXtQuantRanges)
- Decode from quantized images back to Gaussians (torch ops)
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import torch
from plas import sort_with_plas

from ..utils.seed import seeded
from ..utils.tiling import tile_feature_grid_canonical, untile_feature_grid_canonical

if TYPE_CHECKING:
    from ..finetuning.fine_tune import SogXtFormatConfig
    from ..models.covariance_symmetry_opt import CovSymmetryOptimizeStats, SignMode
    from ..models.gaussians import Gaussians

SogXtImageCodec = Literal["png", "webp", "avif"]

PLAS_IMPROVEMENT_BREAK = 1e-4


def _compute_padded_side(num_primitives: int, align_multiple: int) -> int:
    side = math.ceil(math.sqrt(num_primitives))
    return int(math.ceil(side / align_multiple) * align_multiple)


def _compute_cluster_side(num_clusters: int) -> int:
    side = math.isqrt(num_clusters)
    if side * side != num_clusters:
        raise ValueError(f"NUM_SH_REST_CLUSTERS must be a perfect square, got {num_clusters}")
    return side


def _pad_tensor(tensor: torch.Tensor, pad_count: int, fill_value: float = 0.0) -> torch.Tensor:
    if pad_count == 0:
        return tensor
    pad_shape = (pad_count, *tensor.shape[1:])
    fill_tensor = torch.full(pad_shape, fill_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat((tensor, fill_tensor), dim=0)


def _standardize(tensor: torch.Tensor) -> torch.Tensor:
    flat = tensor.reshape(-1)
    mean = flat.mean()
    std = flat.std(correction=0)
    if std < 1e-8:
        return tensor - mean
    return (tensor - mean) / std


def _ste_round(tensor: torch.Tensor) -> torch.Tensor:
    rounded = torch.round(tensor)
    return (rounded - tensor).detach() + tensor


def _ste_floor(tensor: torch.Tensor) -> torch.Tensor:
    floored = torch.floor(tensor)
    return (floored - tensor).detach() + tensor


def _quantize_ste(
    tensor: torch.Tensor,
    *,
    min_val: float,
    max_val: float,
    dim: int | None = None,
    ranges: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Min/max quantisation to [min_val, max_val] with straight-through rounding, as the YAML `simple_quantize`.

    The value range is per channel along `dim` (one scalar range when `dim` is None), measured on the tensor or taken
    from `ranges`. Returns the codes and the range used.
    """
    tensor_f = tensor.to(torch.float32)
    if ranges is None:
        reduce_dims = [d for d in range(tensor_f.ndim) if d != dim]
        min_vals = torch.amin(tensor_f, dim=reduce_dims).detach()
        max_vals = torch.amax(tensor_f, dim=reduce_dims).detach()
    else:
        min_vals, max_vals = ranges

    broadcast_shape = [1] * tensor_f.ndim
    if dim is not None:
        broadcast_shape[dim] = tensor_f.shape[dim]
    min_vals_b = min_vals.reshape(broadcast_shape)
    max_vals_b = max_vals.reshape(broadcast_shape)

    eps = 1e-8
    field_range = (max_vals_b - min_vals_b).clamp_min(eps)
    normalized = (tensor_f - min_vals_b) / field_range
    span = float(max_val) - float(min_val)
    quantized = _ste_round((normalized * span).clamp(0.0, span)) + float(min_val)
    return quantized, min_vals, max_vals


def _split_u16_to_bytes_ste(q_u16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q = q_u16.to(torch.float32).clamp(0.0, 65535.0)
    hi = _ste_floor(q / 256.0).clamp(0.0, 255.0)
    lo = (q - hi * 256.0).clamp(0.0, 255.0)
    lo = _ste_round(lo).clamp(0.0, 255.0)
    hi = _ste_round(hi).clamp(0.0, 255.0)
    return lo, hi


def _run_plas_sort(
    features: torch.Tensor,
    min_block_size: int,
    improvement_break: float = PLAS_IMPROVEMENT_BREAK,
) -> torch.Tensor:
    n = features.shape[0]
    side = int(math.sqrt(n))
    grid = features.reshape(side, side, -1).permute(2, 0, 1)
    _, sorted_indices = sort_with_plas(grid, min_block_size=min_block_size, improvement_break=improvement_break)
    result = torch.as_tensor(sorted_indices)
    if result.ndim == 3 and result.shape[0] == 1:
        result = result.squeeze(0)
    return result


def _run_lexicographic_sort(features: torch.Tensor) -> torch.Tensor:
    """Stable lexicographic sort compatible with YAML Sort(method=lexicographic)."""
    if features.ndim != 2:
        raise ValueError(f"lexicographic sort expects 2D features, got shape={tuple(features.shape)}")
    order = np.lexsort(features.permute(1, 0).contiguous().cpu().numpy())
    return torch.from_numpy(order).to(device=features.device, dtype=torch.int64)


@dataclass
class SogXtLayoutState:
    num_original: int
    num_padded: int
    active_mask: torch.Tensor  # (num_padded,) uint8 (255 for active, 0 for padded)
    sorted_indices: torch.Tensor  # (H, W) int64


@dataclass
class SogXtVqState:
    num_clusters: int
    cluster_side: int
    labels: torch.Tensor  # (num_padded,) int64


@dataclass
class SogXtState:
    layout: SogXtLayoutState
    vq: SogXtVqState
    ranges: SogXtQuantRanges | None = None

    @property
    def num_original(self) -> int:
        return self.layout.num_original

    @property
    def num_padded(self) -> int:
        return self.layout.num_padded

    @property
    def active_mask(self) -> torch.Tensor:
        return self.layout.active_mask

    @property
    def sorted_indices(self) -> torch.Tensor:
        return self.layout.sorted_indices

    @property
    def f_rest_labels(self) -> torch.Tensor:
        return self.vq.labels


@dataclass
class SogXtQuantRanges:
    means_min: torch.Tensor  # scalar
    means_max: torch.Tensor  # scalar
    scales_min_per_ch: torch.Tensor  # (3,)
    scales_max_per_ch: torch.Tensor  # (3,)
    quaternions_min_per_ch: torch.Tensor  # (4,)
    quaternions_max_per_ch: torch.Tensor  # (4,)
    f_dc_min_per_ch: torch.Tensor  # (3,)
    f_dc_max_per_ch: torch.Tensor  # (3,)
    centroids_min_per_ch: torch.Tensor  # (3,) or (45,)
    centroids_max_per_ch: torch.Tensor  # (3,) or (45,)
    opacities_min: torch.Tensor  # scalar
    opacities_max: torch.Tensor  # scalar


@dataclass
class SogXtQuantizedImages:
    grid_side: int
    f_rest_centroids_side: int

    active_mask: torch.Tensor  # (H, W) uint8
    opacities: torch.Tensor  # (H, W) uint8 or float32
    scales: torch.Tensor  # (H, W, 3) uint8 or float32
    means_bytes_0: torch.Tensor  # (H, W, 3) uint8 or float32
    means_bytes_1: torch.Tensor  # (H, W, 3) uint8 or float32
    quaternions: torch.Tensor  # (H, W, 4) uint8 or float32
    f_dc: torch.Tensor  # (H, W, 3) uint8 or float32
    f_rest_labels: torch.Tensor  # (H, W, 3) uint8
    f_rest_centroids: torch.Tensor  # (3*S, 5*S, 3) uint8 or float32


@dataclass
class SogXtTensorStorage:
    images: SogXtQuantizedImages
    ranges: SogXtQuantRanges


class SogXtCore:
    """The differentiable codec with the format settings `fmt` (the paper's are the defaults of SogXtFormatConfig)."""

    def __init__(self, fmt: SogXtFormatConfig, *, timing_recorder: Any | None = None) -> None:
        if fmt.quat_quant_max > 254:
            raise ValueError(
                f"quat_quant_max={fmt.quat_quant_max:g} needs codes up to {fmt.quat_quant_max + 1:g}: quaternion codes start at 1 (WebKit zeroes RGB where alpha is 0), so the maximum is 254."
            )
        self.fmt = fmt
        self._timing = timing_recorder

    def _record_timing(
        self,
        timing_label: str,
        *,
        op_type: str,
        params: dict[str, Any] | None = None,
        category: str | None = "compute",
        cuda: bool = True,
    ) -> AbstractContextManager[None]:
        if self._timing is None:
            return nullcontext()
        return self._timing.record(
            timing_label,
            op_type=op_type,
            params=params,
            category=category,
            cuda=cuda,
        )

    def refresh_layout(self, gaussians: Gaussians, *, seed: int) -> SogXtLayoutState:
        """PLAS layout. Each stochastic step here and in :meth:`refresh_vq` (the layout sort, k-means, the codebook
        sort) runs with the generators seeded with *seed* and restores them afterwards, so it depends neither on the
        steps before it nor on the training's draws, and does not change them."""
        with torch.no_grad():
            device = gaussians.means.data.device
            num_original = gaussians.means.data.shape[0]

            side = _compute_padded_side(num_original, self.fmt.align_multiple)
            num_padded = side * side
            pad_count = num_padded - num_original

            active_mask = torch.zeros(num_padded, dtype=torch.uint8, device=device)
            active_mask[:num_original] = 255

            means = gaussians.means.data
            means_padded = _pad_tensor(means, pad_count, fill_value=0.0)

            means_sign = torch.sign(means_padded)
            means_abs = torch.abs(means_padded)
            means_log = means_sign * torch.log1p(means_abs)

            means_quant_u16, _means_min, _means_max = _quantize_ste(
                means_log,
                min_val=0.0,
                max_val=self.fmt.means_quant_max_u16,
            )
            means_quant = means_quant_u16.to(torch.int32)
            means_bytes_0 = (means_quant & 0xFF).to(torch.uint8)
            means_bytes_1 = ((means_quant >> 8) & 0xFF).to(torch.uint8)

            feats: list[torch.Tensor] = []

            if self.fmt.layout_feat_means_b0_weight != 0.0:
                feats.append(
                    _standardize(means_bytes_0.float()).flatten(start_dim=1) * self.fmt.layout_feat_means_b0_weight
                )
            if self.fmt.layout_feat_means_b1_weight != 0.0:
                feats.append(
                    _standardize(means_bytes_1.float()).flatten(start_dim=1) * self.fmt.layout_feat_means_b1_weight
                )

            if self.fmt.layout_feat_scales_weight != 0.0:
                scales = gaussians.scales.data
                scales_padded = _pad_tensor(scales, pad_count, fill_value=1e-6)
                scales_log = torch.log(scales_padded)
                feats.append(_standardize(scales_log.float()).flatten(start_dim=1) * self.fmt.layout_feat_scales_weight)

            if self.fmt.layout_feat_quats_weight != 0.0:
                quats = gaussians.quaternions.data
                quat_pad = torch.zeros(pad_count, 4, dtype=quats.dtype, device=device)
                quat_pad[:, 0] = 1.0
                quats_padded = torch.cat([quats, quat_pad], dim=0)
                feats.append(
                    _standardize(quats_padded.float()).flatten(start_dim=1) * self.fmt.layout_feat_quats_weight
                )

            if self.fmt.layout_feat_opacities_weight != 0.0:
                op = gaussians.opacities.data
                op_padded = _pad_tensor(op, pad_count, fill_value=1e-6).reshape(-1)
                op_clamped = op_padded.clamp(1e-6, 1 - 1e-6)
                op_logit = torch.log(op_clamped / (1 - op_clamped)).unsqueeze(-1)
                feats.append(
                    _standardize(op_logit.float()).flatten(start_dim=1) * self.fmt.layout_feat_opacities_weight
                )

            plas_features = torch.cat(feats, dim=1)

            with (
                self._record_timing(
                    "Global PLAS sort",
                    op_type="sogxt_global_plas_sort",
                    params={"min_block_size": self.fmt.plas_min_block_size},
                ),
                seeded(seed),
            ):
                shuffle_perm = torch.randperm(num_padded, device=device)
                sorted_indices_shuffled = _run_plas_sort(
                    plas_features[shuffle_perm],
                    min_block_size=self.fmt.plas_min_block_size,
                )
            sorted_indices = shuffle_perm[sorted_indices_shuffled.reshape(-1)].reshape(sorted_indices_shuffled.shape)

            return SogXtLayoutState(
                num_original=num_original,
                num_padded=num_padded,
                active_mask=active_mask,
                sorted_indices=sorted_indices.to(torch.int64),
            )

    def refresh_vq(
        self,
        gaussians: Gaussians,
        *,
        layout: SogXtLayoutState,
        seed: int,
        num_clusters: int,
    ) -> SogXtVqState:
        with torch.no_grad():
            cluster_side = _compute_cluster_side(num_clusters)
            num_padded = layout.num_padded
            pad_count = num_padded - layout.num_original

            sh = gaussians.sh.data  # (N, 16, 3)
            sh_padded = _pad_tensor(sh, pad_count, fill_value=0.0)
            f_rest = sh_padded[:, 1:, :]
            f_rest_perm = f_rest.permute(0, 2, 1).contiguous()
            f_rest_flat = f_rest_perm.reshape(num_padded, -1)

            from ..models.kmeans import KMeans  # torchpq needs a CUDA device at import

            with (
                self._record_timing(
                    "SH codebook clustering",
                    op_type="sogxt_sh_codebook_clustering",
                    params={"num_clusters": num_clusters, "method": "kmeans"},
                ),
                seeded(seed),
            ):
                # the constructor draws too (torchpq warms its kernels up on random data)
                kmeans = KMeans(n_clusters=num_clusters, distance="euclidean", init_mode="random", verbose=False)
                labels = kmeans.fit(f_rest_flat.permute(1, 0).contiguous())
            centroids = cast(torch.Tensor, kmeans.centroids).permute(1, 0)  # (num_clusters, 45)

            centroids_grid = centroids.reshape(cluster_side, cluster_side, 45)
            if self.fmt.f_rest_centroids_range_mode == "coeff45":
                centroids_quant_grid, _c_min, _c_max = _quantize_ste(
                    centroids_grid,
                    min_val=0.0,
                    max_val=self.fmt.f_rest_centroids_quant_max,
                    dim=2,
                )
                centroids_quant_flat = centroids_quant_grid.reshape(num_clusters, 45)
            else:
                centroids_img = centroids_grid.reshape(cluster_side, cluster_side, 3, 15)
                centroids_quant_img, _c_min, _c_max = _quantize_ste(
                    centroids_img,
                    min_val=0.0,
                    max_val=self.fmt.f_rest_centroids_quant_max,
                    dim=2,
                )
                centroids_quant_flat = centroids_quant_img.reshape(num_clusters, -1)
            if self.fmt.sh_centroid_sort == "none":
                centroids_sorted_indices = torch.arange(num_clusters, device=labels.device, dtype=torch.int64)
            elif self.fmt.sh_centroid_sort == "lexicographic":
                with self._record_timing(
                    "SH codebook lexicographic sort",
                    op_type="sogxt_sh_codebook_lexicographic_sort",
                    params={"num_clusters": num_clusters, "method": "lexicographic"},
                    cuda=False,
                ):
                    centroids_sorted_indices = _run_lexicographic_sort(centroids_quant_flat.float())
            else:
                centroids_standardized = _standardize(centroids_quant_flat.float())
                with (
                    self._record_timing(
                        "SH codebook PLAS sort",
                        op_type="sogxt_sh_codebook_plas_sort",
                        params={
                            "num_clusters": num_clusters,
                            "method": "plas",
                            "min_block_size": self.fmt.plas_min_block_size,
                        },
                    ),
                    seeded(seed),
                ):
                    centroids_sorted_indices = _run_plas_sort(
                        centroids_standardized,
                        min_block_size=self.fmt.plas_min_block_size,
                    )

            inverse_centroids_indices = torch.argsort(centroids_sorted_indices.reshape(-1))
            labels = inverse_centroids_indices[labels]

            return SogXtVqState(
                num_clusters=num_clusters,
                cluster_side=cluster_side,
                labels=labels.to(torch.int64),
            )

    def refresh_ranges(self, gaussians: Gaussians, state: SogXtState) -> SogXtQuantRanges:
        with torch.no_grad():
            _images, ranges = self._build_quantized_images_from_state(gaussians, state, fixed=None)
        return ranges

    def structure_refresh(
        self,
        gaussians: Gaussians,
        *,
        seed: int,
        num_sh_rest_clusters: int,
        refresh_ranges: bool = False,
    ) -> SogXtState:
        layout = self.refresh_layout(gaussians, seed=seed)
        vq = self.refresh_vq(gaussians, layout=layout, seed=seed, num_clusters=num_sh_rest_clusters)
        state = SogXtState(layout=layout, vq=vq, ranges=None)
        if refresh_ranges:
            state.ranges = self.refresh_ranges(gaussians, state)
        return state

    def optimize_covariance_symmetry(
        self,
        gaussians: Gaussians,
        state: SogXtState,
        *,
        sign_mode: SignMode,
        max_iters: int,
        driver: Literal["local", "plas"],
        min_blur_radius: int,
    ) -> tuple[Gaussians, CovSymmetryOptimizeStats]:
        from ..models.covariance_symmetry_opt import (
            optimize_covariance_symmetry_grid,
            plas_like_covariance_symmetry_opt,
        )
        from ..models.gaussians import Gaussians

        device = gaussians.means.data.device
        num_original = state.layout.num_original
        num_padded = state.layout.num_padded
        side = int(math.sqrt(num_padded))
        pad_count = num_padded - num_original

        with torch.no_grad():
            scales = _pad_tensor(gaussians.scales.data, pad_count, fill_value=1e-6)
            quats = gaussians.quaternions.data
            quat_pad = torch.zeros(pad_count, 4, dtype=quats.dtype, device=device)
            quat_pad[:, 0] = 1.0
            quats = torch.cat([quats, quat_pad], dim=0)

            sorted_idx_flat = state.layout.sorted_indices.reshape(-1).to(torch.int64)
            active_sorted = state.layout.active_mask[sorted_idx_flat].reshape(side, side)
            scales_sorted = scales[sorted_idx_flat].reshape(side, side, 3)
            quats_sorted = quats[sorted_idx_flat].reshape(side, side, 4)

            with self._record_timing(
                "Covariance symmetry optimization",
                op_type="sogxt_covariance_symmetry_optimization",
                params={
                    "driver": driver,
                    "sign_mode": sign_mode,
                    "max_iters": max_iters,
                    "min_blur_radius": min_blur_radius,
                },
            ):
                if driver == "plas":
                    quats_opt, scales_opt, stats = plas_like_covariance_symmetry_opt(
                        quats_sorted,
                        scales_sorted,
                        active_sorted,
                        max_inner_iters=int(max_iters),
                        min_blur_radius=int(min_blur_radius),
                        sign_mode=sign_mode,
                    )
                else:
                    quats_opt, scales_opt, stats = optimize_covariance_symmetry_grid(
                        quats_sorted,
                        scales_sorted,
                        active_sorted,
                        max_iters=int(max_iters),
                        sign_mode=sign_mode,
                    )

            inv = torch.empty_like(sorted_idx_flat)
            inv.scatter_(0, sorted_idx_flat, torch.arange(num_padded, device=device, dtype=sorted_idx_flat.dtype))

            quats_padded_opt = quats_opt.reshape(num_padded, 4)[inv]
            scales_padded_opt = scales_opt.reshape(num_padded, 3)[inv]

            return (
                Gaussians.from_tensor_components_view(
                    means=gaussians.means.data,
                    quaternions=quats_padded_opt[:num_original],
                    scales=scales_padded_opt[:num_original],
                    opacities=gaussians.opacities.data,
                    sh=gaussians.sh.data,
                    device=device,
                    source="sogxt_covsym_opt",
                ),
                stats,
            )

    def encode_tensor_storage_from_state(self, gaussians: Gaussians, state: SogXtState) -> SogXtTensorStorage:
        images, ranges = self._build_quantized_images_from_state(gaussians, state, fixed=state.ranges)
        return SogXtTensorStorage(images=images, ranges=ranges)

    def decode_from_tensor_storage(self, storage: SogXtTensorStorage) -> Gaussians:
        from torch.profiler import record_function

        images = storage.images
        ranges = storage.ranges

        side = images.grid_side
        num_padded = side * side
        device = images.active_mask.device

        def minmax01(x: torch.Tensor) -> torch.Tensor:
            x_f = x.to(torch.float32)
            lo = x_f.amin().detach()
            hi = x_f.amax().detach()
            return (x_f - lo) / (hi - lo + 1e-8)

        active = images.active_mask.reshape(-1) > 0

        with record_function("sogxt_decode/opacities"):
            op_norm = minmax01(images.opacities)
            op_logit = op_norm * (ranges.opacities_max - ranges.opacities_min) + ranges.opacities_min
            opacities = torch.sigmoid(op_logit).reshape(num_padded, 1)

        with record_function("sogxt_decode/means"):
            means_u16 = images.means_bytes_0.to(torch.float32) + images.means_bytes_1.to(torch.float32) * 256.0
            means_u16_norm = minmax01(means_u16)
            means_log = means_u16_norm * (ranges.means_max - ranges.means_min) + ranges.means_min
            means = torch.sign(means_log) * torch.expm1(torch.abs(means_log))
            means = means.reshape(num_padded, 3)

        with record_function("sogxt_decode/scales"):
            scales_norm = minmax01(images.scales)
            smin = ranges.scales_min_per_ch.view(1, 1, 3)
            smax = ranges.scales_max_per_ch.view(1, 1, 3)
            scales_log = scales_norm * (smax - smin) + smin
            scales = torch.exp(scales_log).reshape(num_padded, 3)

        with record_function("sogxt_decode/quaternions"):
            quat_norm = minmax01(images.quaternions)
            qmin = ranges.quaternions_min_per_ch.view(1, 1, 4)
            qmax = ranges.quaternions_max_per_ch.view(1, 1, 4)
            quaternions = (quat_norm * (qmax - qmin) + qmin).reshape(num_padded, 4)

        with record_function("sogxt_decode/sh"):
            fdc_norm = minmax01(images.f_dc)
            fdc_min = ranges.f_dc_min_per_ch.view(1, 1, 3)
            fdc_max = ranges.f_dc_max_per_ch.view(1, 1, 3)
            f_dc = (fdc_norm * (fdc_max - fdc_min) + fdc_min).reshape(num_padded, 3)

            cent_norm = minmax01(images.f_rest_centroids)
            S = images.f_rest_centroids_side
            if int(ranges.centroids_min_per_ch.numel()) == 45:
                centroids_img_norm = untile_feature_grid_canonical(cent_norm, tile_rows=3, tile_cols=5)
                centroids_grid_norm = centroids_img_norm.reshape(S, S, 45)
                cmin = ranges.centroids_min_per_ch.view(1, 1, 45)
                cmax = ranges.centroids_max_per_ch.view(1, 1, 45)
                centroids_grid = centroids_grid_norm * (cmax - cmin) + cmin
                centroids_table = centroids_grid.reshape(S * S, 45)
            else:
                cmin = ranges.centroids_min_per_ch.view(1, 1, 3)
                cmax = ranges.centroids_max_per_ch.view(1, 1, 3)
                centroids_tiled = cent_norm * (cmax - cmin) + cmin
                centroids_img = untile_feature_grid_canonical(centroids_tiled, tile_rows=3, tile_cols=5)
                centroids_table = centroids_img.reshape(S, S, 45).reshape(S * S, 45)

            labels = images.f_rest_labels.to(torch.int64)
            u = labels[..., 0]
            v = labels[..., 1]
            centroid_idx = (v * S + u).reshape(-1)
            f_rest_flat = centroids_table[centroid_idx]
            f_rest = f_rest_flat.reshape(num_padded, 3, 15).permute(0, 2, 1).contiguous()

            sh = torch.cat([f_dc.unsqueeze(1), f_rest], dim=1)

        with record_function("sogxt_decode/filter_active"):
            means = means[active]
            quaternions = quaternions[active]
            scales = scales[active]
            opacities = opacities[active]
            sh = sh[active]

        from ..models.gaussians import Gaussians

        with record_function("sogxt_decode/build_gaussians"):
            return Gaussians.from_tensor_components_view(
                means=means,
                quaternions=quaternions,
                scales=scales,
                opacities=opacities,
                sh=sh,
                device=device,
            )

    def _build_quantized_images_from_state(
        self,
        gaussians: Gaussians,
        state: SogXtState,
        *,
        fixed: SogXtQuantRanges | None,
    ) -> tuple[SogXtQuantizedImages, SogXtQuantRanges]:
        device = gaussians.means.data.device
        num_padded = state.layout.num_padded
        pad_count = num_padded - state.layout.num_original
        side = int(math.sqrt(num_padded))
        num_sh_rest_clusters = state.vq.num_clusters
        sh_rest_cluster_side = state.vq.cluster_side

        # Step 1: Pad all fields
        means = _pad_tensor(gaussians.means.data, pad_count, fill_value=0.0)
        scales = _pad_tensor(gaussians.scales.data, pad_count, fill_value=1e-6)
        opacities = _pad_tensor(gaussians.opacities.data, pad_count, fill_value=1e-6)
        quats_wxyz = gaussians.quaternions.data
        quat_pad = torch.zeros(pad_count, 4, dtype=quats_wxyz.dtype, device=device)
        quat_pad[:, 0] = 1.0  # Identity quaternion (wxyz).
        quats_wxyz = torch.cat([quats_wxyz, quat_pad], dim=0)
        sh = _pad_tensor(gaussians.sh.data, pad_count, fill_value=0.0)

        # Step 2: Compute means bytes (signed-log + quantize)
        means_sign = torch.sign(means)
        means_abs = torch.abs(means)
        means_log = means_sign * torch.log1p(means_abs)
        means_quant, means_min, means_max = _quantize_ste(
            means_log,
            min_val=0.0,
            max_val=self.fmt.means_quant_max_u16,
            ranges=None if fixed is None else (fixed.means_min, fixed.means_max),
        )
        means_bytes_0, means_bytes_1 = _split_u16_to_bytes_ste(means_quant)

        # Step 3: Quantize scales (log remap + range quantize)
        scales_log = torch.log(scales)
        scales_grid = scales_log.reshape(side, side, 3)
        scales_quant_grid, scales_min_per_ch, scales_max_per_ch = _quantize_ste(
            scales_grid,
            min_val=0.0,
            max_val=self.fmt.scales_quant_max,
            dim=2,
            ranges=None if fixed is None else (fixed.scales_min_per_ch, fixed.scales_max_per_ch),
        )
        scales_quant = scales_quant_grid.reshape(num_padded, 3)

        # Step 4: Quantize quaternions to codes 1..max+1: WebKit zeroes RGB where alpha is 0 in this RGBA plane.
        # The decoders normalise by the observed code range, so the offset does not change decoded values.
        quaternions_grid = quats_wxyz.reshape(side, side, 4)
        quats_quant_grid, quats_min_per_ch, quats_max_per_ch = _quantize_ste(
            quaternions_grid,
            min_val=1.0,
            max_val=self.fmt.quat_quant_max + 1.0,
            dim=2,
            ranges=None if fixed is None else (fixed.quaternions_min_per_ch, fixed.quaternions_max_per_ch),
        )
        quats_quant = quats_quant_grid.reshape(num_padded, 4)

        # Step 5: Split SH
        f_dc = sh[:, 0, :]  # (N, 3)
        f_rest = sh[:, 1:, :]  # (N, 15, 3)
        f_dc_quant, f_dc_min_per_ch, f_dc_max_per_ch = _quantize_ste(
            f_dc,
            min_val=0.0,
            max_val=self.fmt.f_dc_quant_max,
            dim=1,
            ranges=None if fixed is None else (fixed.f_dc_min_per_ch, fixed.f_dc_max_per_ch),
        )

        # Step 6: Build centroids from labels by averaging
        f_rest_perm = f_rest.permute(0, 2, 1).contiguous()  # (N, 3, 15)
        f_rest_flat = f_rest_perm.reshape(num_padded, -1)  # (N, 45)
        centroids = torch.zeros(num_sh_rest_clusters, 45, dtype=f_rest_flat.dtype, device=device)
        counts = torch.zeros(num_sh_rest_clusters, dtype=torch.int64, device=device)
        labels = state.vq.labels
        centroids.scatter_add_(0, labels.unsqueeze(-1).expand(-1, 45), f_rest_flat)
        counts.scatter_add_(0, labels, torch.ones_like(labels))
        counts = counts.clamp(min=1)
        centroids = centroids / counts.unsqueeze(-1)

        centroids_grid = centroids.reshape(sh_rest_cluster_side, sh_rest_cluster_side, 45)
        if self.fmt.f_rest_centroids_range_mode == "coeff45":
            centroids_quant_grid, c_min_per_ch, c_max_per_ch = _quantize_ste(
                centroids_grid,
                min_val=0.0,
                max_val=self.fmt.f_rest_centroids_quant_max,
                dim=2,
                ranges=None if fixed is None else (fixed.centroids_min_per_ch, fixed.centroids_max_per_ch),
            )
            centroids_quant_img = centroids_quant_grid.reshape(sh_rest_cluster_side, sh_rest_cluster_side, 3, 15)
            centroids_quant = tile_feature_grid_canonical(centroids_quant_img, tile_rows=3, tile_cols=5)
        else:
            centroids_img = centroids_grid.reshape(sh_rest_cluster_side, sh_rest_cluster_side, 3, 15)
            centroids_tiled = tile_feature_grid_canonical(centroids_img, tile_rows=3, tile_cols=5)

            centroids_quant, c_min_per_ch, c_max_per_ch = _quantize_ste(
                centroids_tiled,
                min_val=0.0,
                max_val=self.fmt.f_rest_centroids_quant_max,
                dim=2,
                ranges=None if fixed is None else (fixed.centroids_min_per_ch, fixed.centroids_max_per_ch),
            )

        # Step 7: Apply sorting and reshape to grid images
        sorted_idx_flat = state.layout.sorted_indices.reshape(-1)

        active_mask_grid = state.layout.active_mask[sorted_idx_flat].reshape(side, side)
        scales_grid = scales_quant[sorted_idx_flat].reshape(side, side, 3)
        means_bytes_0_grid = means_bytes_0[sorted_idx_flat].reshape(side, side, 3)
        means_bytes_1_grid = means_bytes_1[sorted_idx_flat].reshape(side, side, 3)
        quaternions_grid = quats_quant[sorted_idx_flat].reshape(side, side, 4)
        f_dc_grid = f_dc_quant[sorted_idx_flat].reshape(side, side, 3)

        f_rest_labels_sorted = labels[sorted_idx_flat].reshape(side, side)
        u = torch.remainder(f_rest_labels_sorted, sh_rest_cluster_side).to(torch.uint8)
        v = torch.div(f_rest_labels_sorted, sh_rest_cluster_side, rounding_mode="floor").to(torch.uint8)
        zeros = torch.zeros_like(u)
        f_rest_labels_grid = torch.stack([u, v, zeros], dim=-1)

        opacities_flat = opacities.reshape(-1, 1)
        opacities_clamped = opacities_flat.clamp(1e-6, 1 - 1e-6)
        opacities_logit = torch.log(opacities_clamped / (1 - opacities_clamped))
        op_grid = opacities_logit.reshape(side, side, 1)
        opacities_quant_grid, op_min, op_max = _quantize_ste(
            op_grid,
            min_val=0.0,
            max_val=self.fmt.opacities_quant_max,
            dim=2,
            ranges=None if fixed is None else (fixed.opacities_min, fixed.opacities_max),
        )
        opacities_quant = opacities_quant_grid.reshape(num_padded, 1)
        opacities_grid = opacities_quant[sorted_idx_flat].reshape(side, side)

        if fixed is None:
            ranges = SogXtQuantRanges(
                means_min=means_min.to(device=device),
                means_max=means_max.to(device=device),
                scales_min_per_ch=scales_min_per_ch.to(device=device),
                scales_max_per_ch=scales_max_per_ch.to(device=device),
                quaternions_min_per_ch=quats_min_per_ch.to(device=device),
                quaternions_max_per_ch=quats_max_per_ch.to(device=device),
                f_dc_min_per_ch=f_dc_min_per_ch.to(device=device),
                f_dc_max_per_ch=f_dc_max_per_ch.to(device=device),
                centroids_min_per_ch=c_min_per_ch.to(device=device),
                centroids_max_per_ch=c_max_per_ch.to(device=device),
                opacities_min=op_min.to(device=device),
                opacities_max=op_max.to(device=device),
            )
        else:
            ranges = fixed

        images = SogXtQuantizedImages(
            grid_side=side,
            f_rest_centroids_side=sh_rest_cluster_side,
            active_mask=active_mask_grid.to(torch.uint8),
            opacities=opacities_grid,
            scales=scales_grid,
            means_bytes_0=means_bytes_0_grid,
            means_bytes_1=means_bytes_1_grid,
            quaternions=quaternions_grid,
            f_dc=f_dc_grid,
            f_rest_labels=f_rest_labels_grid,
            f_rest_centroids=centroids_quant,
        )
        return images, ranges
