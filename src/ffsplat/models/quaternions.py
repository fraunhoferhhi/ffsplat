"""Quaternion helpers.

ffsplat uses **wxyz** quaternions throughout (matching gsplat).

The functions in this module are intentionally small and explicit, because
quaternion convention mismatches are easy to introduce and hard to debug.
"""

from __future__ import annotations

import roma
import torch


def normalize_quat_wxyz(quats_wxyz: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Normalize wxyz quaternions to unit length along `dim`."""
    eps = torch.finfo(quats_wxyz.dtype).eps
    norms = torch.linalg.norm(quats_wxyz, dim=dim, keepdim=True).clamp_min(eps)
    return quats_wxyz / norms


def canonicalize_quat_wxyz(quats_wxyz: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Normalize quaternions and enforce the w component (index 0) is non-negative.

    `q` and `-q` represent the same rotation. Picking a canonical sign improves
    quantization/compression and avoids random sign ambiguity across pipelines.
    """
    normalized = normalize_quat_wxyz(quats_wxyz, dim=dim)
    w = normalized.select(dim, 0)
    flip = w < 0
    if flip.any():
        normalized = normalized.clone()
        normalized[flip] *= -1
    return normalized


def quat_wxyz_to_xyzw(quats_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert wxyz to xyzw (roma convention)."""
    return roma.quat_wxyz_to_xyzw(quats_wxyz)


def quat_xyzw_to_wxyz(quats_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert xyzw (roma convention) to wxyz."""
    return roma.quat_xyzw_to_wxyz(quats_xyzw)
