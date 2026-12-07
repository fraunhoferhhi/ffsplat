from __future__ import annotations

from typing import cast

import roma
import torch

from .quaternions import quat_wxyz_to_xyzw


def covariance_from_quat_scales_wxyz(
    quaternions_wxyz: torch.Tensor,
    scales: torch.Tensor,
    *,
    apply_log: bool,
) -> torch.Tensor:
    """Build per-Gaussian covariance from rotation and scales.

    This matches the common 3DGS covariance construction:
      C = R @ diag(scales^2) @ R^T
    with an optional log on the diagonal terms:
      C = R @ diag(log(scales^2)) @ R^T

    Args:
        quaternions_wxyz: (..., 4) quaternion in wxyz convention.
        scales: (..., 3) axis-aligned scales in xyz.
        apply_log: If True, apply log to scales^2 before building the covariance.

    Returns:
        (..., 3, 3) covariance matrix.
    """
    q_xyzw = quat_wxyz_to_xyzw(quaternions_wxyz)
    q_xyzw = cast(torch.Tensor, roma.quat_normalize(q_xyzw))
    R = cast(torch.Tensor, roma.unitquat_to_rotmat(q_xyzw))

    diag = scales * scales
    if apply_log:
        diag = torch.log(diag.clamp_min(1e-20))

    # Equivalent to: R @ torch.diag_embed(diag) @ R^T, but avoids forming the diagonal matrix.
    R_scaled = R * diag.unsqueeze(-2)
    return R_scaled @ R.transpose(-1, -2)
