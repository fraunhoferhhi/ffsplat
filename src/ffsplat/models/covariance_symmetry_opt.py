"""Covariance-preserving symmetry optimization for 3D Gaussian Splatting.

Context
-------
In 3DGS, each primitive stores anisotropic scales ``s = (sx, sy, sz)`` and a rotation ``R`` (via a quaternion ``q``).
The rendered covariance is typically constructed as:

  ``Sigma = R @ diag(s^2) @ R^T``

This representation is *not unique*: there are multiple equivalent ``(R, s)`` pairs that yield the exact same
``Sigma``. We exploit this to improve compressibility (not quality): after sorting primitives into a 2D grid, we can
choose the equivalent parameterization that makes the per-field images (scales + quaternions) smoother.

Intuition
-------------------------
Think of each Gaussian as a rotated 3D ellipsoid:
  - the *scales* are the ellipsoid radii along its three local axes, and
  - the *rotation* tells you how those local axes are oriented in world space.

If you have an ellipsoid with three labeled axes (x/y/z), then:
  - swapping the axis labels (e.g. “call the long axis y instead of x”), and
  - rotating the local coordinate frame accordingly,

does not change the actual ellipsoid shape in space. It's the same ellipsoid; you just changed the *parameterization*
used to describe it.

That freedom matters for compression: we store per-primitive parameters as images on a 2D grid. Two equivalent
parameterizations can produce very different-looking images (more/less smooth), and smooth images compress better.

Why 24 permutations?
--------------------
The ambiguity comes from the fact that the diagonal axis ordering inside ``diag(s^2)`` is arbitrary, as long as we
apply the same axis permutation to the rotation frame.

More precisely, for any signed permutation matrix ``M`` with determinant +1 (i.e. ``M in SO(3)``), we have:

  ``R @ diag(s^2) @ R^T == (R @ M^T) @ diag((s_perm)^2) @ (R @ M^T)^T``

where ``s_perm`` is ``s`` with its components permuted according to the permutation part of ``M``.

The set of signed permutation matrices with ``det(M)=+1`` are exactly the 24 rotational symmetries of the cube:

  - 3! axis permutations, and
  - 2^3 sign choices, but only half keep det=+1

So: ``3! * 2^3 / 2 = 24``.

As a simple a mental model: these 24 cases correspond to the 24 ways you can rotate a cube in your hand so that it
still aligns with the world axes (i.e. “which cube face points to +X/+Y/+Z”). Each choice gives a different way to
relabel the local ellipsoid axes without changing the ellipsoid itself.

Why an additional 2x for quaternions?
-------------------------------------
Unit quaternions have a double-cover sign ambiguity: ``q`` and ``-q`` represent the same rotation ``R``.

This module supports two sign modes:
  - ``canonical_w``: normalize and force ``w >= 0`` (single canonical sign).
  - ``optimize``: consider both ``q`` and ``-q`` for each of the 24 cube symmetries (48 candidates total).

How candidates are built
------------------------
We precompute the 24 ``M`` matrices. For each, we also precompute a quaternion ``q_M`` such that its rotation matrix
is ``M`` (via ``roma.rotmat_to_unitquat`` + conversion to our wxyz convention). Candidate rotations are then:

  ``q' = q ⊗ q_M``

and candidate scales are permuted by the corresponding axis permutation. (Signs in ``M`` affect the rotation frame but
do not require changing the scale magnitudes.)

Algorithm (high level)
----------------------
We treat the sorted primitive order as an image grid and minimize a *quantized-proxy* total variation (TV) objective:
we compute per-channel min/max ranges once (matching ``simple_quantize``), map values to [0,255], and score L1 TV over
4-neighborhood edges, masked by the active mask. Ranges are frozen for the full run to make the objective stationary.

Intuitively: we are choosing, per pixel, the "best-looking" (most similar to neighbors) equivalent representation of
the same 3D ellipsoid. This is done without any rendering or supervision views: it's purely a structural pre-processing
step aimed at reducing entropy in the stored images.

Optimization is performed by red/black (checkerboard) updates:
  1) For the current parity, evaluate all candidates (24 or 48) per pixel against its neighbors.
  2) Pick the lowest-score candidate and update that pixel.
  3) Repeat for the other parity.

We stop early when no pixels change, detect 2-cycles (ABAB proxy signatures), and track the best-so-far state by TV,
returning the best state at the end.

Note: TV is accumulated in float32 for stability; proxy images may be float16 for speed/memory.
"""

from __future__ import annotations

import datetime
import itertools
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import roma
import torch
from PIL import Image
from plas.core import low_pass_filter, radius_seq
from torch import Tensor

from .quaternions import normalize_quat_wxyz, quat_xyzw_to_wxyz

SignMode = Literal["canonical_w", "optimize"]


@dataclass(frozen=True)
class CovarianceSymmetryBasis:
    perm: Tensor  # (24, 3) int64; permutation of xyz axes applied to scales.
    q_m: Tensor  # (24, 4) float32; wxyz quaternion for M (right-multiply frame).
    identity_index: int


def _build_covariance_symmetry_basis() -> CovarianceSymmetryBasis:
    mats: list[Tensor] = []
    perms: list[tuple[int, int, int]] = []
    identity_index = -1

    eye = torch.eye(3, dtype=torch.float32)
    for perm in itertools.permutations((0, 1, 2), 3):
        base = eye[:, list(perm)]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            M = base * torch.tensor(signs, dtype=torch.float32).view(1, 3)
            det = float(torch.det(M).item())
            if det < 0:
                continue
            mats.append(M)
            perms.append(perm)
            if perm == (0, 1, 2) and signs == (1.0, 1.0, 1.0):
                identity_index = len(mats) - 1

    M = torch.stack(mats, dim=0)  # (24, 3, 3)
    q_xyzw = roma.rotmat_to_unitquat(M)  # (24, 4), xyzw
    q_m = quat_xyzw_to_wxyz(q_xyzw).to(torch.float32)
    perm_t = torch.tensor(perms, dtype=torch.int64)
    if identity_index < 0:
        raise RuntimeError("Failed to locate the identity symmetry.")
    return CovarianceSymmetryBasis(perm=perm_t, q_m=q_m, identity_index=identity_index)


_BASIS = _build_covariance_symmetry_basis()


def covariance_symmetry_basis(*, device: torch.device, dtype: torch.dtype) -> CovarianceSymmetryBasis:
    return CovarianceSymmetryBasis(
        perm=_BASIS.perm.to(device=device),
        q_m=_BASIS.q_m.to(device=device, dtype=dtype),
        identity_index=_BASIS.identity_index,
    )


@dataclass(frozen=True)
class CovSymmetryOptimizeStats:
    tv_per_iter: list[float]
    flips_per_iter: list[int]
    iter_ms: list[float]


def quat_mul_wxyz(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    w = aw * bw - ax * bx - ay * by - az * bz
    x = aw * bx + ax * bw + ay * bz - az * by
    y = aw * by - ax * bz + ay * bw + az * bx
    z = aw * bz + ax * by - ay * bx + az * bw
    return torch.stack((w, x, y, z), dim=-1)


def _canonicalize_w_nonnegative(quats_wxyz: Tensor) -> Tensor:
    w = quats_wxyz[..., 0]
    flip = w < 0
    if not flip.any():
        return quats_wxyz
    out = quats_wxyz.clone()
    out[flip] *= -1
    return out


def _proxy_quantize_u8(
    x: Tensor,
    *,
    min_per_ch: Tensor,
    max_per_ch: Tensor,
    round_to_int: bool = True,
    max_val: float = 255.0,
) -> Tensor:
    eps = 1e-8
    denom = (max_per_ch - min_per_ch).clamp_min(eps)
    normalized = (x - min_per_ch) / denom
    scaled = normalized * max_val
    clamped = scaled.clamp(0.0, max_val)
    if round_to_int:
        return clamped.round()
    return clamped


def _channelwise_minmax(x: Tensor) -> tuple[Tensor, Tensor]:
    mins = x.amin(dim=(0, 1), keepdim=True)
    maxs = x.amax(dim=(0, 1), keepdim=True)
    return mins, maxs


def _masked_proxy_tv_l1(
    q_proxy: Tensor,  # (H, W, 4)
    s_proxy: Tensor,  # (H, W, 3)
    active: Tensor,  # (H, W) bool
) -> Tensor:
    # Keep TV numerically stable even when proxy tensors are float16.
    q = q_proxy.to(torch.float32)
    s = s_proxy.to(torch.float32)

    dx_q = q[:, 1:, :] - q[:, :-1, :]
    dy_q = q[1:, :, :] - q[:-1, :, :]
    dx_s = s[:, 1:, :] - s[:, :-1, :]
    dy_s = s[1:, :, :] - s[:-1, :, :]

    mx = active[:, 1:] & active[:, :-1]
    my = active[1:, :] & active[:-1, :]

    mx_f = mx.to(torch.float32)
    my_f = my.to(torch.float32)

    tvx_num = ((dx_q.abs().mean(dim=-1) + dx_s.abs().mean(dim=-1)) * mx_f).sum()
    tvy_num = ((dy_q.abs().mean(dim=-1) + dy_s.abs().mean(dim=-1)) * my_f).sum()
    tvx = tvx_num / mx_f.sum().clamp_min(1.0)
    tvy = tvy_num / my_f.sum().clamp_min(1.0)
    return tvx + tvy


def _accumulate_candidate_neighbor_score(
    score: Tensor,
    cand_qp: Tensor,
    cand_sp: Tensor,
    *,
    idx: Tensor,
    active_flat: Tensor,
    q_proxy_flat: Tensor,
    s_proxy_flat: Tensor,
    valid_mask: Tensor,
    offset: int,
) -> None:
    if not valid_mask.any():
        return
    sel = valid_mask.nonzero(as_tuple=False).squeeze(-1)
    nidx = idx[sel] + int(offset)
    nactive = active_flat[nidx]
    if not nactive.any():
        return
    sel2 = sel[nactive]
    nidx2 = nidx[nactive]
    dq = (cand_qp[sel2] - q_proxy_flat[nidx2]).abs().mean(dim=-1).to(torch.float32)
    ds = (cand_sp[sel2] - s_proxy_flat[nidx2]).abs().mean(dim=-1).to(torch.float32)
    score[sel2] += dq + ds


def _proxy_signature(q_proxy_flat: Tensor, s_proxy_flat: Tensor) -> tuple[int, int, int, int]:
    q_u16 = q_proxy_flat.to(torch.float32).round().to(torch.int32)
    s_u16 = s_proxy_flat.to(torch.float32).round().to(torch.int32)
    q_sum = int(q_u16.sum().item())
    s_sum = int(s_u16.sum().item())
    q_sq = int((q_u16 * q_u16).sum().item())
    s_sq = int((s_u16 * s_u16).sum().item())
    return (q_sum, s_sum, q_sq, s_sq)


def optimize_covariance_symmetry_grid(
    quats_wxyz_hw4: Tensor,
    scales_hw3: Tensor,
    active_mask_hw: Tensor,
    *,
    max_iters: int,
    sign_mode: SignMode,
    verbose: bool = False,
    round_to_int: bool = True,
    proxy_quantize_max: float = 255.0,
) -> tuple[Tensor, Tensor, CovSymmetryOptimizeStats]:
    # Note: `max_iters` (passed by the caller) controls the maximum number of
    # full iterations. Each full iteration runs updates for both checkerboard
    # parities (i.e. two parity passes).
    if sign_mode not in {"canonical_w", "optimize"}:
        raise ValueError(f"Unsupported sign_mode: {sign_mode}")

    device = quats_wxyz_hw4.device
    dtype = quats_wxyz_hw4.dtype

    basis_perm = _BASIS.perm.to(device=device)
    basis_qm = _BASIS.q_m.to(device=device, dtype=dtype)
    identity_k = int(_BASIS.identity_index)

    active = active_mask_hw > 0

    quats = normalize_quat_wxyz(quats_wxyz_hw4, dim=-1).clone()
    if sign_mode == "canonical_w":
        quats = _canonicalize_w_nonnegative(quats)
    scales = scales_hw3.clone()

    tv_per_iter: list[float] = []
    flips_per_iter: list[int] = []
    iter_ms: list[float] = []

    with torch.no_grad():
        H, W, _ = quats.shape
        grid = (torch.arange(H, device=device).view(H, 1) + torch.arange(W, device=device).view(1, W)) & 1

        quats_flat = quats.reshape(-1, 4)
        scales_flat = scales.reshape(-1, 3)
        active_flat = active.reshape(-1)

        scales_log = torch.log(scales.clamp_min(1e-20))
        q_min, q_max = _channelwise_minmax(quats)
        s_min, s_max = _channelwise_minmax(scales_log)
        q_min_ch = q_min.squeeze(0).squeeze(0)
        q_max_ch = q_max.squeeze(0).squeeze(0)
        s_min_ch = s_min.squeeze(0).squeeze(0)
        s_max_ch = s_max.squeeze(0).squeeze(0)

        q_proxy = _proxy_quantize_u8(quats, min_per_ch=q_min, max_per_ch=q_max, max_val=proxy_quantize_max).to(
            torch.float16
        )
        s_proxy = _proxy_quantize_u8(scales_log, min_per_ch=s_min, max_per_ch=s_max, max_val=proxy_quantize_max).to(
            torch.float16
        )
        q_proxy_flat = q_proxy.reshape(-1, 4)
        s_proxy_flat = s_proxy.reshape(-1, 3)

        tv0 = _masked_proxy_tv_l1(
            q_proxy=q_proxy_flat.reshape(H, W, 4),
            s_proxy=s_proxy_flat.reshape(H, W, 3),
            active=active,
        )
        tv0_f = float(tv0.item())
        tv_per_iter.append(tv0_f)

        best_tv = tv0_f
        best_quats_flat = quats_flat.clone()
        best_scales_flat = scales_flat.clone()
        sig_history: list[tuple[int, int, int, int]] = [_proxy_signature(q_proxy_flat, s_proxy_flat)]

        for _iter in range(int(max_iters)):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            flips_iter = 0

            for parity in (0, 1):
                update_mask = active & (grid == parity)
                idx = update_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue

                ii = torch.div(idx, W, rounding_mode="floor")
                jj = idx - ii * W

                base_q = quats_flat[idx]
                base_q_f = base_q.to(torch.float32)
                base_s = scales_flat[idx]

                best_score = torch.full((idx.shape[0],), float("inf"), device=device, dtype=torch.float32)
                best_k = torch.zeros((idx.shape[0],), device=device, dtype=torch.int64)

                valid_up = ii > 0
                valid_dn = ii + 1 < H
                valid_lt = jj > 0
                valid_rt = jj + 1 < W

                for k in range(24):
                    perm = basis_perm[k]
                    qm = basis_qm[k].to(torch.float32).view(1, 4).expand_as(base_q_f)

                    cand_s = base_s.index_select(1, perm).to(torch.float32)
                    cand_q = quat_mul_wxyz(base_q_f, qm)
                    cand_q = normalize_quat_wxyz(cand_q, dim=-1)
                    if sign_mode == "canonical_w":
                        cand_q = _canonicalize_w_nonnegative(cand_q)

                    cand_s_log = torch.log(cand_s.clamp_min(1e-20))
                    cand_qp = _proxy_quantize_u8(
                        cand_q, min_per_ch=q_min_ch, max_per_ch=q_max_ch, max_val=proxy_quantize_max
                    ).to(torch.float16)
                    cand_sp = _proxy_quantize_u8(
                        cand_s_log, min_per_ch=s_min_ch, max_per_ch=s_max_ch, max_val=proxy_quantize_max
                    ).to(torch.float16)

                    score = torch.zeros((idx.shape[0],), device=device, dtype=torch.float32)
                    _accumulate_candidate_neighbor_score(
                        score,
                        cand_qp,
                        cand_sp,
                        idx=idx,
                        active_flat=active_flat,
                        q_proxy_flat=q_proxy_flat,
                        s_proxy_flat=s_proxy_flat,
                        valid_mask=valid_up,
                        offset=-W,
                    )
                    _accumulate_candidate_neighbor_score(
                        score,
                        cand_qp,
                        cand_sp,
                        idx=idx,
                        active_flat=active_flat,
                        q_proxy_flat=q_proxy_flat,
                        s_proxy_flat=s_proxy_flat,
                        valid_mask=valid_dn,
                        offset=W,
                    )
                    _accumulate_candidate_neighbor_score(
                        score,
                        cand_qp,
                        cand_sp,
                        idx=idx,
                        active_flat=active_flat,
                        q_proxy_flat=q_proxy_flat,
                        s_proxy_flat=s_proxy_flat,
                        valid_mask=valid_lt,
                        offset=-1,
                    )
                    _accumulate_candidate_neighbor_score(
                        score,
                        cand_qp,
                        cand_sp,
                        idx=idx,
                        active_flat=active_flat,
                        q_proxy_flat=q_proxy_flat,
                        s_proxy_flat=s_proxy_flat,
                        valid_mask=valid_rt,
                        offset=1,
                    )
                    improved = score < best_score
                    if improved.any():
                        best_score[improved] = score[improved]
                        best_k[improved] = k

                    if sign_mode == "optimize":
                        cand_q_neg = -cand_q
                        cand_qp_neg = _proxy_quantize_u8(
                            cand_q_neg, min_per_ch=q_min_ch, max_per_ch=q_max_ch, max_val=proxy_quantize_max
                        ).to(torch.float16)
                        score_neg = torch.zeros((idx.shape[0],), device=device, dtype=torch.float32)
                        _accumulate_candidate_neighbor_score(
                            score_neg,
                            cand_qp_neg,
                            cand_sp,
                            idx=idx,
                            active_flat=active_flat,
                            q_proxy_flat=q_proxy_flat,
                            s_proxy_flat=s_proxy_flat,
                            valid_mask=valid_up,
                            offset=-W,
                        )
                        _accumulate_candidate_neighbor_score(
                            score_neg,
                            cand_qp_neg,
                            cand_sp,
                            idx=idx,
                            active_flat=active_flat,
                            q_proxy_flat=q_proxy_flat,
                            s_proxy_flat=s_proxy_flat,
                            valid_mask=valid_dn,
                            offset=W,
                        )
                        _accumulate_candidate_neighbor_score(
                            score_neg,
                            cand_qp_neg,
                            cand_sp,
                            idx=idx,
                            active_flat=active_flat,
                            q_proxy_flat=q_proxy_flat,
                            s_proxy_flat=s_proxy_flat,
                            valid_mask=valid_lt,
                            offset=-1,
                        )
                        _accumulate_candidate_neighbor_score(
                            score_neg,
                            cand_qp_neg,
                            cand_sp,
                            idx=idx,
                            active_flat=active_flat,
                            q_proxy_flat=q_proxy_flat,
                            s_proxy_flat=s_proxy_flat,
                            valid_mask=valid_rt,
                            offset=1,
                        )
                        improved_neg = score_neg < best_score
                        if improved_neg.any():
                            best_score[improved_neg] = score_neg[improved_neg]
                            best_k[improved_neg] = k + 24

                flips_iter += int((best_k != identity_k).sum().item())

                base_idx = best_k.remainder(24)
                sign = torch.where(best_k >= 24, -1.0, 1.0).to(dtype=torch.float32)

                perm = basis_perm.index_select(0, base_idx)  # (P, 3)
                new_s = base_s.gather(1, perm).to(dtype=dtype)

                qm = basis_qm.index_select(0, base_idx).to(torch.float32)
                new_q = quat_mul_wxyz(base_q_f, qm)
                new_q = normalize_quat_wxyz(new_q, dim=-1)
                new_q = new_q * sign.view(-1, 1)
                if sign_mode == "canonical_w":
                    new_q = _canonicalize_w_nonnegative(new_q)
                new_q = new_q.to(dtype=dtype)

                quats_flat[idx] = new_q
                scales_flat[idx] = new_s

                q_proxy_flat[idx] = _proxy_quantize_u8(
                    new_q.to(torch.float32),
                    min_per_ch=q_min_ch,
                    max_per_ch=q_max_ch,
                    max_val=proxy_quantize_max,
                ).to(torch.float16)
                s_proxy_flat[idx] = _proxy_quantize_u8(
                    torch.log(new_s.to(torch.float32).clamp_min(1e-20)),
                    min_per_ch=s_min_ch,
                    max_per_ch=s_max_ch,
                    max_val=proxy_quantize_max,
                ).to(torch.float16)

                quats = quats_flat.reshape(H, W, 4)
                scales = scales_flat.reshape(H, W, 3)

            tv_now = _masked_proxy_tv_l1(
                q_proxy=q_proxy_flat.reshape(H, W, 4),
                s_proxy=s_proxy_flat.reshape(H, W, 3),
                active=active,
            )
            tv_now_f = float(tv_now.item())
            tv_per_iter.append(tv_now_f)
            flips_per_iter.append(int(flips_iter))

            if tv_now_f < best_tv:
                best_tv = tv_now_f
                best_quats_flat = quats_flat.clone()
                best_scales_flat = scales_flat.clone()

            sig_history.append(_proxy_signature(q_proxy_flat, s_proxy_flat))
            if len(sig_history) >= 4 and sig_history[-1] == sig_history[-3] and sig_history[-2] == sig_history[-4]:
                break

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            iter_ms.append(float(dt_ms))

            if verbose:
                print(
                    f"covsym_opt: iter={len(flips_per_iter)} tv={tv_per_iter[-1]:.6f} flips={flips_iter} ms={dt_ms:.2f}"
                )

            if flips_iter == 0:
                break

    return (
        best_quats_flat.reshape(H, W, 4),
        best_scales_flat.reshape(H, W, 3),
        CovSymmetryOptimizeStats(
            tv_per_iter=tv_per_iter,
            flips_per_iter=flips_per_iter,
            iter_ms=iter_ms,
        ),
    )


def _blur_proxy(proxy: Tensor, radius: int) -> Tensor:
    """Use PLAS' `low_pass_filter` on a proxy shaped (H, W, C).

    Converts to channels-first, calls `low_pass_filter`, and returns channels-last result.
    """
    if radius <= 0:
        return proxy
    H, W, _C = proxy.shape
    # compute filter sizes similar to PLAS
    filter_size = min(W - 1, int(2 * radius + 1))
    filter_size_y = min(H - 1, int(2 * radius + 1))

    # plas.low_pass_filter expects (C, H, W)
    x = proxy.permute(2, 0, 1).to(torch.float32)
    blurred = low_pass_filter(x, filter_size, filter_size_y, border_type_x="circular", border_type_y="reflect")
    return blurred.permute(1, 2, 0).contiguous()


def _find_best_candidate_per_pixel(
    base_q: Tensor,
    base_s: Tensor,
    q_target: Tensor,
    s_target: Tensor,
    q_min_ch: Tensor,
    q_max_ch: Tensor,
    s_min_ch: Tensor,
    s_max_ch: Tensor,
    basis_perm: Tensor,
    basis_qm: Tensor,
    sign_mode: SignMode,
    dtype: torch.dtype,
    *,
    use_neighbors: bool = False,
    neighbor_data: list[tuple[Tensor, Tensor]] | None = None,
    q_target_full: Tensor | None = None,
    s_target_full: Tensor | None = None,
    round_to_int: bool = True,
    proxy_quantize_max: float = 255.0,
) -> Tensor:
    """Find best k per pixel by evaluating all 24 permutations + optional sign flip.

    q_target, s_target: pixel-local targets (matched size to base_q/base_s for non-neighbor scoring).
    q_target_full, s_target_full: full target arrays for neighbor access (only used when use_neighbors=True).
    neighbor_data: list of (mask, nidx) tuples where mask is boolean tensor and nidx has neighbor flat indices.
    Returns shape (N,) tensor of best k where k=0..23 is basis, k=24..47 is negated.
    """
    device = base_q.device
    N = base_q.shape[0]
    best_score = torch.full((N,), float("inf"), device=device, dtype=torch.float32)
    best_k = torch.zeros((N,), device=device, dtype=torch.int64)

    base_q_f = base_q.to(torch.float32)

    for k in range(24):
        perm = basis_perm[k]
        qm = basis_qm[k].to(torch.float32).view(1, 4).expand_as(base_q_f)

        cand_s = base_s.index_select(1, perm).to(torch.float32)
        cand_q = quat_mul_wxyz(base_q_f, qm)
        cand_q = normalize_quat_wxyz(cand_q, dim=-1)
        if sign_mode == "canonical_w":
            cand_q = _canonicalize_w_nonnegative(cand_q)

        cand_s_log = torch.log(cand_s.clamp_min(1e-20))
        cand_qp = _proxy_quantize_u8(
            cand_q, min_per_ch=q_min_ch, max_per_ch=q_max_ch, round_to_int=round_to_int, max_val=proxy_quantize_max
        ).to(torch.float16)
        cand_sp = _proxy_quantize_u8(
            cand_s_log, min_per_ch=s_min_ch, max_per_ch=s_max_ch, round_to_int=round_to_int, max_val=proxy_quantize_max
        ).to(torch.float16)

        # Compute score: pixel-local term (only if no neighbors) + optional neighbor terms
        score = torch.zeros((N,), device=device, dtype=torch.float32)
        if not use_neighbors:
            # Direct L1 to target (no neighbors)
            dq = (cand_qp - q_target.to(cand_qp.dtype)).abs().mean(dim=-1).to(torch.float32)
            ds = (cand_sp - s_target.to(cand_sp.dtype)).abs().mean(dim=-1).to(torch.float32)
            score += dq + ds

        if use_neighbors and neighbor_data is not None:
            for mask, nidx in neighbor_data:
                if mask is None or nidx is None:
                    continue
                if not torch.any(mask):
                    continue
                sel = mask.nonzero(as_tuple=False).squeeze(-1)
                if sel.numel() == 0:
                    continue
                sel_nidx = nidx[sel]
                # Use full targets for neighbor access (nidx are absolute indices into full arrays)
                q_tgt_full = q_target_full if q_target_full is not None else q_target
                s_tgt_full = s_target_full if s_target_full is not None else s_target
                dq = (cand_qp[sel] - q_tgt_full[sel_nidx].to(cand_qp.dtype)).abs().mean(dim=-1).to(torch.float32)
                ds = (cand_sp[sel] - s_tgt_full[sel_nidx].to(cand_sp.dtype)).abs().mean(dim=-1).to(torch.float32)
                score[sel] += 0.5 * (dq + ds)

        improved = score < best_score
        if improved.any():
            best_score[improved] = score[improved]
            best_k[improved] = k

        if sign_mode == "optimize":
            cand_q_neg = -cand_q
            cand_qp_neg = _proxy_quantize_u8(
                cand_q_neg,
                min_per_ch=q_min_ch,
                max_per_ch=q_max_ch,
                round_to_int=round_to_int,
                max_val=proxy_quantize_max,
            ).to(torch.float16)
            score_neg = torch.zeros((N,), device=device, dtype=torch.float32)

            if not use_neighbors:
                # Direct L1 to target (no neighbors)
                dq = (cand_qp_neg - q_target.to(cand_qp_neg.dtype)).abs().mean(dim=-1).to(torch.float32)
                ds = (cand_sp - s_target.to(cand_sp.dtype)).abs().mean(dim=-1).to(torch.float32)
                score_neg += dq + ds

            if use_neighbors and neighbor_data is not None:
                for mask, nidx in neighbor_data:
                    if mask is None or nidx is None:
                        continue
                    if not torch.any(mask):
                        continue
                    sel = mask.nonzero(as_tuple=False).squeeze(-1)
                    if sel.numel() == 0:
                        continue
                    sel_nidx = nidx[sel]
                    # Use full targets for neighbor access (nidx are absolute indices into full arrays)
                    q_tgt_full = q_target_full if q_target_full is not None else q_target
                    s_tgt_full = s_target_full if s_target_full is not None else s_target
                    dq = (
                        (cand_qp_neg[sel] - q_tgt_full[sel_nidx].to(cand_qp_neg.dtype))
                        .abs()
                        .mean(dim=-1)
                        .to(torch.float32)
                    )
                    ds = (cand_sp[sel] - s_tgt_full[sel_nidx].to(cand_sp.dtype)).abs().mean(dim=-1).to(torch.float32)
                    score_neg[sel] += 0.5 * (dq + ds)

            improved_neg = score_neg < best_score
            if improved_neg.any():
                best_score[improved_neg] = score_neg[improved_neg]
                best_k[improved_neg] = k + 24

    return best_k


def _optimize_global_l1_once(
    quats_flat: Tensor,
    scales_flat: Tensor,
    q_proxy_flat: Tensor,
    s_proxy_flat: Tensor,
    q_target_flat: Tensor,
    s_target_flat: Tensor,
    *,
    q_min_ch: Tensor,
    q_max_ch: Tensor,
    s_min_ch: Tensor,
    s_max_ch: Tensor,
    active_flat: Tensor,
    basis_perm: Tensor,
    basis_qm: Tensor,
    identity_k: int,
    sign_mode: SignMode,
    dtype: torch.dtype,
    round_to_int: bool = True,
    proxy_quantize_max: float = 255.0,
) -> int:
    """Simple L1 optimization: directly optimize all active pixels against blurred target.

    No parity/neighborhood logic—just find the best candidate per pixel based on L1 distance to target.
    Used for blurred-radius (radius > 0) outer iterations to coarse-grained optimization.
    """
    active_idx = active_flat.nonzero(as_tuple=False).squeeze(-1)

    if active_idx.numel() == 0:
        return 0

    base_q = quats_flat[active_idx]
    base_s = scales_flat[active_idx]

    q_targ = q_target_flat[active_idx]
    s_targ = s_target_flat[active_idx]

    # Find best candidate per pixel
    best_k = _find_best_candidate_per_pixel(
        base_q,
        base_s,
        q_targ,
        s_targ,
        q_min_ch,
        q_max_ch,
        s_min_ch,
        s_max_ch,
        basis_perm,
        basis_qm,
        sign_mode,
        dtype,
        round_to_int=round_to_int,
        proxy_quantize_max=proxy_quantize_max,
    )

    flips = int((best_k != identity_k).sum().item())

    base_idx = best_k.remainder(24)
    sign = torch.where(best_k >= 24, -1.0, 1.0).to(dtype=torch.float32)

    perm = basis_perm.index_select(0, base_idx)  # (P, 3)
    new_s = base_s.gather(1, perm).to(dtype=dtype)

    qm = basis_qm.index_select(0, base_idx).to(torch.float32)
    new_q = quat_mul_wxyz(base_q.to(torch.float32), qm)
    new_q = normalize_quat_wxyz(new_q, dim=-1)
    new_q = new_q * sign.view(-1, 1)
    if sign_mode == "canonical_w":
        new_q = _canonicalize_w_nonnegative(new_q)
    new_q = new_q.to(dtype=dtype)

    quats_flat[active_idx] = new_q
    scales_flat[active_idx] = new_s

    q_proxy_flat[active_idx] = _proxy_quantize_u8(
        new_q.to(torch.float32), min_per_ch=q_min_ch, max_per_ch=q_max_ch, max_val=proxy_quantize_max
    ).to(torch.float16)
    s_proxy_flat[active_idx] = _proxy_quantize_u8(
        torch.log(new_s.to(torch.float32).clamp_min(1e-20)),
        min_per_ch=s_min_ch,
        max_per_ch=s_max_ch,
        max_val=proxy_quantize_max,
    ).to(torch.float16)

    return flips


def plas_like_covariance_symmetry_opt(
    quats_wxyz_hw4: Tensor,
    scales_hw3: Tensor,
    active_mask_hw: Tensor,
    *,
    max_inner_iters: int = 1,
    min_blur_radius: int = 1,
    sign_mode: SignMode = "optimize",
    verbose: bool = False,
    round_to_int: bool = True,
    proxy_quantize_max: float = 255.0,
) -> tuple[Tensor, Tensor, CovSymmetryOptimizeStats]:
    """PLAS-inspired driver: alternate creation of a blur target and run parity-wise optimization steps.

    This function keeps the original `optimize_covariance_symmetry_grid` unchanged and offers an
    alternative that constructs blurred proxy targets at decreasing radii and, for each radius,
    runs a single parity pass for each checkerboard parity (two parity passes per radius).

    Parameters
    - max_inner_iters: how many inner iterations (each consisting of two parity passes) to run for
      each blur radius. Each inner iteration runs both checkerboard parities (two parity passes).
    - min_blur_radius: minimum radius passed to the PLAS `radius_seq` generator. If set to 0, the
      sequence will exclude 0 and append it explicitly as the final outer iteration, ensuring the
      final optimization pass uses the unblurred proxy target.
    """
    device = quats_wxyz_hw4.device
    dtype = quats_wxyz_hw4.dtype

    quats = normalize_quat_wxyz(quats_wxyz_hw4, dim=-1).clone()
    if sign_mode == "canonical_w":
        quats = _canonicalize_w_nonnegative(quats)
    scales = scales_hw3.clone()
    active = active_mask_hw > 0

    H, W, _ = quats.shape
    quats_flat = quats.reshape(-1, 4)
    scales_flat = scales.reshape(-1, 3)
    active_flat = active.reshape(-1)

    # initial proxies
    q_min, q_max = _channelwise_minmax(quats)
    s_min, s_max = _channelwise_minmax(torch.log(scales.clamp_min(1e-20)))
    # per-channel squeezed ranges for quantization (frozen for the run)
    q_min_ch = q_min.squeeze(0).squeeze(0)
    q_max_ch = q_max.squeeze(0).squeeze(0)
    s_min_ch = s_min.squeeze(0).squeeze(0)
    s_max_ch = s_max.squeeze(0).squeeze(0)
    q_proxy = _proxy_quantize_u8(quats, min_per_ch=q_min, max_per_ch=q_max, max_val=proxy_quantize_max).to(
        torch.float16
    )
    s_proxy = _proxy_quantize_u8(
        torch.log(scales.clamp_min(1e-20)), min_per_ch=s_min, max_per_ch=s_max, max_val=proxy_quantize_max
    ).to(torch.float16)
    q_proxy_flat = q_proxy.reshape(-1, 4)
    s_proxy_flat = s_proxy.reshape(-1, 3)

    basis_perm = _BASIS.perm.to(device=device)
    basis_qm = _BASIS.q_m.to(device=device, dtype=dtype)
    identity_k = int(_BASIS.identity_index)

    # Generate radius sequence starting from min_blur_radius (always >= 1)
    radii = list(radius_seq(max(H, W) / 2 - 1, min_blur_radius, 0.5))
    if len(radii) == 0:
        radii = [min_blur_radius]

    tv_history: list[float] = []
    flips_history: list[int] = []

    with torch.no_grad():
        # Debug dump config (opt-in via env var)
        DEBUG_DUMP_BLUR = os.getenv("FFSPLAT_DEBUG_DUMP_BLUR", "0") == "1"
        DEBUG_BLUR_ROOT = Path(os.getenv("FFSPLAT_DEBUG_BLUR_DIR", "outputs/debug_blur")).resolve()
        debug_run_dir: Path | None = None
        if DEBUG_DUMP_BLUR:
            ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
            debug_run_dir = DEBUG_BLUR_ROOT / f"{ts}-{os.getpid()}"
            debug_run_dir.mkdir(parents=True, exist_ok=True)
            if verbose:
                print(f"plas_covsym: DEBUG blur dumps -> {debug_run_dir}")

        # outer iterations loop over each radius in the sequence
        for outer in range(len(radii)):
            radius = int(radii[outer])

            # Coarse-grained L1 optimization on blurred target: run up to max_inner_iters passes without neighbors
            for inner in range(max_inner_iters):
                # build blurred targets from the current proxies (in float32)
                q_t = _blur_proxy(q_proxy.reshape(H, W, 4).to(torch.float32), radius=radius).reshape(-1, 4)
                s_t = _blur_proxy(s_proxy.reshape(H, W, 3).to(torch.float32), radius=radius).reshape(-1, 3)

                # optional debug dump on first inner iteration: save HxW-shaped targets as PNGs
                if inner == 0 and DEBUG_DUMP_BLUR and debug_run_dir is not None:
                    try:
                        q_t_hwc = q_t.reshape(H, W, 4).cpu()
                        s_t_hwc = s_t.reshape(H, W, 3).cpu()
                        q_np = q_t_hwc.numpy()
                        s_np = s_t_hwc.numpy()

                        def to_uint8(arr: np.ndarray) -> np.ndarray:
                            if np.issubdtype(arr.dtype, np.floating):
                                vmin = float(arr.min())
                                vmax = float(arr.max())
                                if vmin >= 0.0 and vmax <= 255.0:
                                    out = np.clip(arr, 0.0, 255.0).astype(np.uint8)
                                else:
                                    # normalize to 0..255 for visualization
                                    if vmax - vmin < 1e-12:
                                        out = np.zeros_like(arr, dtype=np.uint8)
                                    else:
                                        out = (255.0 * (arr - vmin) / (vmax - vmin)).astype(np.uint8)
                            else:
                                out = arr.astype(np.uint8)
                            return out

                        q_img = to_uint8(q_np)
                        s_img = to_uint8(s_np)

                        # q -> RGBA, s -> RGB
                        q_pil = Image.fromarray(q_img, mode="RGBA")
                        s_pil = Image.fromarray(s_img, mode="RGB")

                        q_path = debug_run_dir / f"blur_radius_{radius:03d}_outer_{outer}_q_rgba.png"
                        s_path = debug_run_dir / f"blur_radius_{radius:03d}_outer_{outer}_s_rgb.png"
                        q_pil.save(q_path)
                        s_pil.save(s_path)

                        if verbose:
                            print(f"plas_covsym: dumped blur PNGs {q_path}, {s_path}")
                    except Exception as exc:  # pragma: no cover - best-effort debug
                        print(f"plas_covsym: failed to dump blur PNGs: {exc}")

                total_flips = 0
                t0 = time.perf_counter()

                flips = _optimize_global_l1_once(
                    quats_flat,
                    scales_flat,
                    q_proxy_flat,
                    s_proxy_flat,
                    q_t,
                    s_t,
                    q_min_ch=q_min_ch,
                    q_max_ch=q_max_ch,
                    s_min_ch=s_min_ch,
                    s_max_ch=s_max_ch,
                    active_flat=active_flat,
                    basis_perm=basis_perm,
                    basis_qm=basis_qm,
                    identity_k=identity_k,
                    sign_mode=sign_mode,
                    dtype=dtype,
                    proxy_quantize_max=proxy_quantize_max,
                )
                total_flips += flips

                dt = (time.perf_counter() - t0) * 1000.0
                tv = _masked_proxy_tv_l1(
                    q_proxy=q_proxy_flat.reshape(H, W, 4),
                    s_proxy=s_proxy_flat.reshape(H, W, 3),
                    active=active,
                )
                tv_history.append(float(tv.item()))
                flips_history.append(total_flips)

                if verbose:
                    print(
                        f"plas_covsym: outer={outer} inner={inner} radius={radius} tv={tv_history[-1]:.6f} flips={total_flips} ms={dt:.2f}"
                    )

                # early exit if no changes
                if total_flips == 0:
                    break

            # refresh proxies after finishing inner iterations for this outer radius
            q_proxy_flat = (
                _proxy_quantize_u8(
                    quats_flat.to(torch.float32).reshape(H, W, 4),
                    min_per_ch=q_min,
                    max_per_ch=q_max,
                    max_val=proxy_quantize_max,
                )
                .reshape(-1, 4)
                .to(torch.float16)
            )
            s_proxy_flat = (
                _proxy_quantize_u8(
                    torch.log(scales_flat.clamp_min(1e-20).to(torch.float32)),
                    min_per_ch=s_min,
                    max_per_ch=s_max,
                    max_val=proxy_quantize_max,
                )
                .reshape(-1, 3)
                .to(torch.float16)
            )

    return (
        quats_flat.reshape(H, W, 4),
        scales_flat.reshape(H, W, 3),
        CovSymmetryOptimizeStats(tv_per_iter=tv_history, flips_per_iter=flips_history, iter_ms=[]),
    )
