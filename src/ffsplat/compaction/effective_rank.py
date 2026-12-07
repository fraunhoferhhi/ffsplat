"""Effective-rank regularisation of Gaussian shapes.

Method: J. Hyung, S. Hong, S. Hwang, J. Lee, J. Choo, J.-H. Kim, "Effective Rank Analysis and Regularization for
Enhanced 3D Gaussian Splatting", NeurIPS 2024 (arXiv:2406.11672); used in KISS-GS, Eq. (erank_reg). Written from the
paper's equations.

The covariance of a Gaussian with scales s has the eigenvalues s_i^2. With the normalised eigenvalues
q_i = s_i^2 / sum_j s_j^2, the effective rank is erank = exp(-sum_i q_i log q_i): 3 for a sphere, 2 for a flat disk,
1 for a needle. The regulariser max(-log(erank - 1 + eps), 0) penalises needles; the smallest scale s_3 pushes the
Gaussians towards disks.
"""

import torch
from torch import Tensor


def effective_rank(scales: Tensor) -> Tensor:
    """Effective rank per Gaussian, from scales [N, 3] (after activation)."""
    eigenvalues = scales**2
    q = eigenvalues / eigenvalues.sum(dim=-1, keepdim=True)
    return torch.exp(torch.special.entr(q).sum(dim=-1))


def effective_rank_regularization(
    scales: Tensor,
    thinning_weight: float = 1.0,
    effective_rank_weight: float = 0.01,
    eps: float = 1e-7,
) -> Tensor:
    """Mean over the Gaussians of effective_rank_weight * max(-log(erank - 1 + eps), 0) + thinning_weight * s_3.

    The paper states eps = 1e-5; the KISS-GS experiments ran with 1e-7, which is kept as the default.
    """
    needle = torch.clamp(-torch.log(effective_rank(scales) - 1 + eps), min=0)
    smallest_scale = scales.min(dim=-1).values
    return effective_rank_weight * needle.mean() + thinning_weight * smallest_scale.mean()
