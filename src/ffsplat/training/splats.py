"""Trainable splats in gsplat's pre-activation parameterisation, and pruning with optimiser state.

Scales are stored as log-scales and opacities as logits; `as_gaussians` gives the physical
:class:`~ffsplat.models.gaussians.Gaussians` view that renderers and codecs use.
"""

from __future__ import annotations

import torch
from gsplat.strategy.ops import remove

from ..models.gaussians import Gaussians


class TrainableSplats(torch.nn.Module):
    """Trainable splats in gsplat's pre-activation parameterization."""

    PARAM_KEYS = ("means", "scales", "quats", "opacities", "sh0", "shN")

    def __init__(
        self,
        *,
        means: torch.Tensor,
        scales: torch.Tensor,
        quats: torch.Tensor,
        opacities: torch.Tensor,
        sh0: torch.Tensor,
        shN: torch.Tensor,
    ) -> None:
        super().__init__()
        self.means = torch.nn.Parameter(means)
        self.scales = torch.nn.Parameter(scales)
        self.quats = torch.nn.Parameter(quats)
        self.opacities = torch.nn.Parameter(opacities)
        self.sh0 = torch.nn.Parameter(sh0)
        self.shN = torch.nn.Parameter(shN)

    @classmethod
    def from_gaussians(cls, gaussians: Gaussians, *, device: str) -> TrainableSplats:
        eps = 1e-6
        sh = gaussians.sh.data.to(device, copy=True)
        return cls(
            means=gaussians.means.data.to(device, copy=True),
            scales=torch.log(torch.clamp(gaussians.scales.data.to(device), min=eps)),
            quats=gaussians.quaternions.data.to(device, copy=True),
            opacities=torch.logit(torch.clamp(gaussians.opacities.data.squeeze(-1).to(device), eps, 1 - eps)),
            sh0=sh[:, :1, :],
            shN=sh[:, 1:, :],
        ).to(device)

    @property
    def num_splats(self) -> int:
        return int(self.means.shape[0])

    def scales_phys(self) -> torch.Tensor:
        return torch.exp(self.scales)

    def opacities_phys(self) -> torch.Tensor:
        return torch.sigmoid(self.opacities)

    def sh(self) -> torch.Tensor:
        return torch.cat([self.sh0, self.shN], dim=1)

    def as_gaussians(self) -> Gaussians:
        return Gaussians.from_tensor_components_view(
            means=self.means,
            quaternions=self.quats,
            scales=self.scales_phys(),
            opacities=self.opacities_phys().unsqueeze(-1),
            sh=self.sh(),
            device=self.means.device,
        )


def prune_trainable_splats_and_optimizers(
    splats: TrainableSplats, optimizers: dict[str, torch.optim.Optimizer], prune_score: torch.Tensor, prune_ratio: float
) -> None:
    """Removes the `prune_ratio` share of splats with the lowest scores, with their rows of the Adam state."""
    num_pruned = round(prune_ratio * prune_score.numel())
    prune_mask = torch.zeros(prune_score.numel(), dtype=torch.bool, device=prune_score.device)
    prune_mask[torch.topk(prune_score.flatten(), num_pruned, largest=False).indices] = True
    params = {key: getattr(splats, key) for key in splats.PARAM_KEYS}
    remove(params, optimizers, {}, prune_mask)
    for key, param in params.items():
        setattr(splats, key, param)
