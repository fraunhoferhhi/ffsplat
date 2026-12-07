# SPDX-FileCopyrightText: 2024 Miao Yin
# SPDX-FileCopyrightText: 2025-2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors
# SPDX-License-Identifier: MIT
#
# Adapted from optimizing_spa.py of GaussianSpa
# (https://github.com/noodle-lab/GaussianSpa/blob/abdfaf6401834bbf9348079f7bd380f7514822a5/optimizing_spa.py, MIT
# licence, see THIRD_PARTY_NOTICES.md). Method: Y. Zhang, W. Jia, W. Niu, M. Yin, "GaussianSpa: An
# 'Optimizing-Sparsifying' Simplification Framework for Compact and High-Quality 3D Gaussian Splatting", CVPR 2025
# (arXiv:2411.06019). Modified by Fraunhofer HHI, 2025-2026: works on ffsplat's TrainableSplats, prunes z by top-k,
# no importance-score variant, no rho schedule.
#
# implements GaussianSpa (opacity based only) for ffsplat
import torch
from torch import Tensor

from ..training.splats import TrainableSplats


class GaussianSpa:
    """GaussianSpa's opacity sparsification: an auxiliary sparse opacity target, its penalty and its updates."""

    def __init__(self, splats: TrainableSplats, rho: float, prune_ratio: float, device: str) -> None:
        self.splats = splats  # reference to splats
        self.device = device
        self.rho = rho
        self.prune_ratio = prune_ratio
        opacity = splats.opacities_phys()
        self.u = torch.zeros(opacity.shape).to(device)  # dual lagrangian multiplier
        self.z = torch.Tensor(opacity.data.cpu().clone().detach()).to(
            device
        )  # auxiliary variable (exact sparse solution)

        self.update(update_u=False)

    def update(self, update_u: bool = True) -> None:
        "sparsifying step: update auxiliary variables"
        opacities = self.splats.opacities_phys().detach()
        z = opacities + self.u
        self.z = self.prune_z(z)
        if update_u:
            with torch.no_grad():
                diff = opacities - self.z
                self.u = self.u + diff

    def prune_z(self, z: Tensor) -> Tensor:
        k = len(z) - round(self.prune_ratio * len(z))  # keep k gaussians with opacity > 0
        indices = torch.topk(z.flatten(), k, largest=True).indices
        z_update = torch.zeros(z.shape).to(self.device)
        z_update[indices] = z[indices]
        return z_update

    def add_spa_loss(self, loss: Tensor) -> Tensor:
        "pushes opacities towards exactly sparse solution (in optimizing step)"
        spa_loss = 0.5 * self.rho * (torch.norm(self.splats.opacities_phys() - self.z + self.u, p=2)) ** 2
        return loss + spa_loss
