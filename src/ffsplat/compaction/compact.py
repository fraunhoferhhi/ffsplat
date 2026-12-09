"""`ffsplat compact`: prunes a scene to a budget with POP scores and GaussianSpa, under effective-rank regularisation.

Two pruning stages: POP scores at step 0 (prune_ratio1), then GaussianSpa sparsifies the opacities until
spa_stop_step, where POP scores prune the rest (prune_ratio2).
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import tqdm
import tyro
from gsplat.rendering import rasterization_importance
from torch import Tensor

from ..training.splats import prune_trainable_splats_and_optimizers
from ..training.trainer import TrainConfig, Trainer, result_ply
from .effective_rank import effective_rank_regularization
from .gaussian_spa import GaussianSpa


@dataclass
class CompactConfig(TrainConfig):
    """Defaults are the paper's compaction setting; give --budget, --total-prune-ratio, or both stage ratios.
    Writes the compacted scene to <output>/point_cloud.ply."""

    # Number of Gaussians to keep: the budget the paper's levels are named after (256000 for the level 256k)
    budget: int | None = None
    # Share of the input Gaussians to remove, instead of --budget (0 removes none)
    total_prune_ratio: float | None = None
    # Share of the Gaussians that POP scores remove at step 0 (first pruning stage), given with --prune-ratio2
    prune_ratio1: float | None = None
    # Share of the rest that POP scores remove at --spa-stop-step (second pruning stage), given with --prune-ratio1
    prune_ratio2: float | None = None
    # GaussianSpa: steps between two sparsifying updates of its opacity target
    spa_interval: int = 50
    # GaussianSpa: sets up its sparse opacity target at this step and adds its penalty after it
    spa_start_step: int = 200
    # GaussianSpa: its penalty stops here, and the second pruning stage runs at this step
    spa_stop_step: int = 5000
    # GaussianSpa's penalty weight rho on the distance of the opacities to their sparse target (0 turns it off)
    spa_rho: float = 0.0005
    # Effective-rank loss: added in the steps after this one
    erank_start_step: int = 0
    # Effective-rank loss: added in the steps before this one
    erank_stop_step: int = 5000
    # Effective-rank loss: weight of the smallest scale s_3 (thinning, pushes Gaussians towards flat disks)
    erank_thinning_weight: float = 1.0
    # Effective-rank loss: weight of the needle penalty max(-log(erank - 1 + eps), 0)
    erank_weight: float = 0.01

    def validate(self) -> None:
        has_stage_ratios = self.prune_ratio1 is not None or self.prune_ratio2 is not None
        has_total_ratio = self.total_prune_ratio is not None
        has_budget = self.budget is not None

        if has_stage_ratios:
            if self.prune_ratio1 is None or self.prune_ratio2 is None:
                raise ValueError("Specify both prune_ratio1 and prune_ratio2.")
            if has_total_ratio or has_budget:
                raise ValueError("Specify either both prune ratios, total_prune_ratio, or budget.")
        elif has_total_ratio == has_budget:
            raise ValueError("Specify either both prune ratios, total_prune_ratio, or budget.")

    def resolve_pruning_ratios(self, num_input_gaussians: int) -> None:
        self.validate()
        if self.total_prune_ratio is not None:
            self._set_ratios_for_total_prune_ratio(self.total_prune_ratio)
        elif self.budget is not None:
            if self.budget > num_input_gaussians:
                raise ValueError(f"budget {self.budget} exceeds the input ({num_input_gaussians})")
            self._set_ratios_for_total_prune_ratio(1.0 - self.budget / num_input_gaussians)
        prune_ratio1, prune_ratio2 = self.pruning_ratios()
        if prune_ratio2 > 0 and self.spa_stop_step >= self.max_steps:
            after_first = num_input_gaussians - round(prune_ratio1 * num_input_gaussians)
            raise ValueError(
                f"the second pruning stage runs at spa_stop_step {self.spa_stop_step}, but max_steps "
                f"is {self.max_steps}: {num_input_gaussians} Gaussians would end at {after_first} instead of "
                f"{after_first - round(prune_ratio2 * after_first)}; raise max_steps or lower spa_stop_step"
            )

    def pruning_ratios(self) -> tuple[float, float]:
        if self.prune_ratio1 is None or self.prune_ratio2 is None:
            raise RuntimeError("Pruning ratios have not been resolved.")
        return self.prune_ratio1, self.prune_ratio2

    def _set_ratios_for_total_prune_ratio(self, total_prune_ratio: float) -> None:
        prune_ratio2 = min(0.5, total_prune_ratio)
        self.prune_ratio1 = 1.0 - (1.0 - total_prune_ratio) / (1.0 - prune_ratio2)
        self.prune_ratio2 = prune_ratio2


class CompactTrainer(Trainer):
    cfg: CompactConfig
    gaussian_spa: GaussianSpa  # created at spa_start_step

    def __init__(self, cfg: CompactConfig) -> None:
        if Path(cfg.input).resolve() == result_ply(cfg.output).resolve():
            raise ValueError(f"--input {cfg.input} is the file this run writes; compact into another --output")
        super().__init__(cfg)
        cfg.resolve_pruning_ratios(self.splats.num_splats)

    def _spa_step(self, step: int) -> bool:
        c = self.cfg
        return c.spa_start_step < step < c.spa_stop_step and step % c.spa_interval == 0

    def add_losses(self, step: int, loss: Tensor) -> Tensor:
        c = self.cfg
        if c.erank_start_step < step < c.erank_stop_step:
            loss = loss + effective_rank_regularization(
                self.splats.scales_phys(), c.erank_thinning_weight, c.erank_weight
            )
        if self._spa_step(step):
            loss = self.gaussian_spa.add_spa_loss(loss)
        return loss

    def after_backward(self, step: int) -> None:
        c = self.cfg
        if step == c.spa_start_step:
            self.gaussian_spa = GaussianSpa(
                self.splats, rho=c.spa_rho, prune_ratio=c.pruning_ratios()[1], device=self.device
            )
        if self._spa_step(step):
            self.gaussian_spa.update()

        # Pruning drops the parameters' gradients, so the optimiser step of a pruning step updates nothing (as in the
        # paper runs).
        prune_ratio1, prune_ratio2 = c.pruning_ratios()
        if step == 0 and prune_ratio1 > 0:
            self._prune("first", prune_ratio1)
        if step == c.spa_stop_step and prune_ratio2 > 0:
            self._prune("second", prune_ratio2)

    def _prune(self, stage: str, ratio: float) -> None:
        print(f"Running {stage} pruning stage")
        print(f"{self.splats.num_splats} Gaussians before pruning")
        prune_trainable_splats_and_optimizers(self.splats, self.optimizers, self._pop_scores(), ratio)
        print(f"{self.splats.num_splats} Gaussians after pruning")

    def after_train(self) -> None:
        self.export_ply()

    @torch.no_grad()
    def _pop_scores(self) -> Tensor:
        """POP importance per Gaussian, summed over the training views."""
        splats = self.splats
        total_scores = torch.zeros(splats.num_splats, device=self.device)
        background = torch.zeros((1, 3), device=self.device)
        if self.trainset.white_background:
            background += 1.0

        data = self.train_images.data  # tensors or, for images of several sizes, lists of tensors
        for i in tqdm.trange(self.train_images.num_images, desc="Score Gaussians", disable=self.cfg.disable_progress):
            height, width = data["image"][i].shape[:2]
            scores, _ = rasterization_importance(
                means=splats.means,
                quats=splats.quats,
                scales=splats.scales_phys(),
                opacities=splats.opacities_phys(),
                colors=splats.sh(),
                # inverted on the CPU: the GPU inverse differs in the last bit and moves Gaussians across the threshold
                viewmats=torch.linalg.inv(data["camtoworld"][i].cpu()).to(self.device).unsqueeze(0),
                Ks=data["K"][i].unsqueeze(0),
                width=width,
                height=height,
                sh_degree=self.sh_degree,
                backgrounds=background,
            )
            total_scores += scores.squeeze(0)
        return total_scores


def run_cli() -> None:
    """Parse compaction CLI arguments and run training."""
    cfg = tyro.cli(CompactConfig)
    trainer = CompactTrainer(cfg)
    trainer.train()
    trainer.serve_viewer()


def main() -> None:
    """Module entry point for compaction."""
    run_cli()


if __name__ == "__main__":
    main()
