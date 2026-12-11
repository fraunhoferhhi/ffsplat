# SPDX-FileCopyrightText: 2025 Nerfstudio Team
# SPDX-FileCopyrightText: 2025-2026 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors
# SPDX-License-Identifier: Apache-2.0
#
# Derived from gsplat examples/simple_trainer.py at b60e917c95afc449c5be33a634f1f457e116ff5e
# (https://github.com/nerfstudio-project/gsplat). Modified by Fraunhofer HHI, 2025-2026: starts from an existing
# scene, keeps only the options the ffsplat commands use, evaluates through ffsplat.reports.evaluation, and exposes
# hooks for the fine-tuning and compaction commands.
"""Training loop shared by `ffsplat finetune` and `ffsplat compact`.

The commands subclass `Trainer` and override its hooks: `training_splats` (what is rendered in a training step),
`add_losses`, `after_backward`, `after_step`, `eval_extra` and `after_train`.
"""

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
import yaml
from gsplat import export_splats
from gsplat.rendering import rasterization
from nerfview import CameraState, RenderTabState, apply_float_colormap
from PIL import Image
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter

from ..coding.scene_decoder import decode_gaussians
from ..datasets.blenderparser import BlenderParser
from ..datasets.colmapparser import ColmapParser
from ..datasets.dataset import Dataset
from ..datasets.kind import dataset_kind
from ..errors import UsageError
from ..models.gaussians import Gaussians
from ..reports.evaluation import EvaluationConfig, evaluate_gaussians
from ..utils.seed import set_random_seed
from .gpu_images import GpuImages
from .gsplat_viewer import GsplatRenderTabState, GsplatViewer
from .splats import TrainableSplats

# means, quats, scales, opacities (activated), SH coefficients
SplatTensors = tuple[Tensor, Tensor, Tensor, Tensor, Tensor]


@dataclass
class TrainConfig:
    # Input scene: 3DGS-INRIA .ply file, or a SOG-XT folder or archive
    input: str = tyro.MISSING
    # Format of --input: 3DGS-INRIA.ply, SOG-XT or smurfx. Inferred from --input when omitted.
    input_format: str | None = None
    # Dataset directory (COLMAP or Blender)
    dataset_path: str = tyro.MISSING
    # Output directory: the result, the settings (cfg.yml), the metrics (stats/) and TensorBoard logs (tb/)
    output: str = tyro.MISSING
    # Size of the training photos (COLMAP; a Blender dataset has one size and takes only 1 or -1). Omitted: full size,
    # but stops and asks if the photos in images/ are larger than 1600 px. 1: full size, from images/. N = 2, 4, ...:
    # width and height divided by N, read from images_N_png/, or from images_N/ if it holds no JPEG files; else ffsplat
    # resizes images/ once and keeps the PNGs in $FFSPLAT_IMAGE_CACHE_DIR or $TMPDIR/ffsplat_image_cache/. -1: longest
    # side at most 1600 px (images_1600px_png/, images_1600px/, else resized the same way).
    train_data_factor: int | None = None
    # Size of the test photos, as for --train-data-factor. -1: longest side at most 1600 px.
    eval_data_factor: int = -1
    # Every N images there is a test image. COLMAP only: Blender datasets have their own test split.
    test_every: int = 8
    # Seed of random, numpy and torch; fine-tuning also starts each random step of its encoder from it
    seed: int = 42

    # Number of training steps
    max_steps: int = 10_000
    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # Steps after which the test views are evaluated; --max-steps always is
    eval_steps: list[int] = field(default_factory=lambda: [0, 5_000, 10_000])

    # Weight for SSIM loss
    ssim_lambda: float = 0.2
    # Use random background for training to discourage transparency
    random_bkgd: bool = False

    # LR for 3D point positions
    means_lr: float = 1.6e-4
    # LR for Gaussian scale factors
    scales_lr: float = 5e-3
    # LR for alpha blending weights
    opacities_lr: float = 5e-2
    # LR for orientation (quaternions)
    quats_lr: float = 1e-3
    # LR for SH band 0 (brightness)
    sh0_lr: float = 2.5e-3
    # LR for higher-order SH (detail)
    shN_lr: float = 2.5e-3 / 20
    # The means learning rate decays to 0.01 of its start value over --max-steps; this offset starts the decay as if
    # that many steps had been taken already (the rate is multiplied by 0.01 ** (offset / --max-steps)).
    global_step_offset: int = 0

    # Write the training losses to TensorBoard (<output>/tb) every this many steps; 0: never
    tb_every: int = 100
    # Progress bars; --no-progress also hides the dataset reader's messages
    progress: bool = True
    # Serve the nerfview viewer during training and keep it running afterwards (the command then does not return)
    viewer: bool = False
    # Port for the viewer server
    port: int = 8080


def result_ply(output: str) -> Path:
    """The ply that `compact` (and `finetune --save-ply`) writes."""
    return Path(output) / "point_cloud.ply"


def train_data_factor(cfg: TrainConfig) -> int:
    """--train-data-factor, or when omitted 1 (full size); then it stops if the photos in images/ exceed 1600 px."""
    if cfg.train_data_factor is not None:
        return cfg.train_data_factor
    images = Path(cfg.dataset_path) / "images"  # COLMAP; Blender photos are 800 px and have no images/
    photos = (
        sorted(p for p in images.iterdir() if p.is_file() and not p.name.startswith(".")) if images.is_dir() else []
    )
    if photos:
        with Image.open(photos[0]) as image:
            side = max(image.size)
        if side > 1600:
            raise UsageError(
                f"The photos in {images} are {side} px on the longest side, and --train-data-factor was not given. "
                "Choose one: --train-data-factor 4 trains on 1/4-size images (the KISS-GS paper uses 4 for the "
                "Mip-NeRF 360 outdoor scenes and 2 for the indoor scenes), -1 limits the longest side to 1600 px, "
                "1 trains at full size."
            )
    return 1


def check_inputs(cfg: TrainConfig) -> Literal["colmap", "blender"]:
    """Stop on what the user has to fix, before anything is written or loaded: photos too large for an omitted
    --train-data-factor (which this resolves, see `train_data_factor`), a dataset folder `dataset_kind` does not take,
    a missing --input. Returns the kind of the dataset."""
    cfg.train_data_factor = train_data_factor(cfg)
    kind = dataset_kind(
        Path(cfg.dataset_path), train_data_factor=cfg.train_data_factor, eval_data_factor=cfg.eval_data_factor
    )
    if not Path(cfg.input).exists():
        raise UsageError(f"--input {cfg.input} does not exist")
    return kind


def create_optimizers(
    splats: TrainableSplats, cfg: TrainConfig, scene_scale: float
) -> dict[str, torch.optim.Optimizer]:
    """One Adam per parameter, with gsplat's batch scaling: lr * sqrt(batch_size), eps / sqrt(batch_size)."""
    params = [
        ("means", splats.means, cfg.means_lr * scene_scale),
        ("scales", splats.scales, cfg.scales_lr),
        ("quats", splats.quats, cfg.quats_lr),
        ("opacities", splats.opacities, cfg.opacities_lr),
        ("sh0", splats.sh0, cfg.sh0_lr),
        ("shN", splats.shN, cfg.shN_lr),
    ]
    return {
        name: torch.optim.Adam(
            [{"params": param, "lr": lr * math.sqrt(cfg.batch_size), "name": name}],
            eps=1e-15 / math.sqrt(cfg.batch_size),
            betas=(0.9, 0.999),
        )
        for name, param, lr in params
    }


class Trainer:
    """Optimises an existing scene against a dataset (photometric L1 + SSIM loss)."""

    def __init__(self, cfg: TrainConfig) -> None:
        kind = check_inputs(cfg)
        set_random_seed(cfg.seed)

        self.cfg = cfg
        self.device = "cuda"
        self._train_step = 0
        self.update_seconds = 0.0

        self.stats_dir = f"{cfg.output}/stats"
        self.render_dir = f"{cfg.output}/renders"  # created when written to
        os.makedirs(self.stats_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=f"{cfg.output}/tb")

        dataset_path = Path(cfg.dataset_path)
        if kind == "blender":
            train_parser = BlenderParser(str(dataset_path), disable_progress=not cfg.progress)
            eval_parser = train_parser
        else:
            train_parser, eval_parser = (
                ColmapParser(
                    data_dir=str(dataset_path),
                    factor=factor,
                    test_every=cfg.test_every,
                    disable_progress=not cfg.progress,
                    quiet=not cfg.progress,
                )
                for factor in (train_data_factor(cfg), cfg.eval_data_factor)  # given now: check_inputs set it
            )
        self.trainset = Dataset(train_parser, split="train")
        self.valset = Dataset(eval_parser, split="eval")
        self.scene_scale = train_parser.scene_scale * 1.1
        print("Scene scale:", self.scene_scale)

        gaussians = decode_gaussians(cfg.input, cfg.input_format).to(self.device)
        self.sh_degree = gaussians.sh_degree
        self.splats = TrainableSplats.from_gaussians(gaussians, device=self.device)
        self.optimizers = create_optimizers(self.splats, cfg, self.scene_scale)
        print("Model initialized. Number of GS:", self.splats.num_splats)

        if cfg.viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = GsplatViewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                output_dir=Path(cfg.output),
                mode="training",
            )

    # Hooks, overridden by the commands.

    def training_splats(self, step: int) -> SplatTensors:
        """The splats rendered in training step `step` (and in the viewer)."""
        return (
            self.splats.means,
            self.splats.quats,
            self.splats.scales_phys(),
            self.splats.opacities_phys(),
            self.splats.sh(),
        )

    def add_losses(self, step: int, loss: Tensor) -> Tensor:
        return loss

    def after_backward(self, step: int) -> None:
        """Runs between backward and the optimiser step."""

    def after_step(self, completed_step: int) -> None:
        """Runs after the optimiser step, before the evaluation of `completed_step`."""

    def eval_extra(self, step: int, gaussians: Gaussians) -> dict[str, Any]:
        """Further entries for the stats JSON of an evaluation."""
        return {}

    def after_train(self) -> None:
        """Runs after the last step and its evaluation: writes the result."""

    # Training.

    def rasterize(
        self,
        *,
        means: Tensor,
        quats: Tensor,
        scales: Tensor,
        opacities: Tensor,
        colors: Tensor,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Tensor | None = None,
        rasterize_mode: Literal["classic", "antialiased"] = "classic",  # as evaluation; the training viewer can switch
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor, dict]:
        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),
            Ks=Ks,
            width=width,
            height=height,
            packed=False,  # gsplat's default is packed=True
            rasterize_mode=rasterize_mode,
            **kwargs,
        )
        if masks is not None:
            render_colors[~masks] = 0
        return render_colors, render_alphas, info

    def train(self) -> None:
        from fused_ssim import fused_ssim  # a CUDA build; imported here so that the configs import without it

        cfg = self.cfg
        device = self.device

        with open(f"{cfg.output}/cfg.yml", "w") as f:
            yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        eval_steps = set(cfg.eval_steps) | {max_steps}

        if 0 in eval_steps:
            self.eval(step=0)

        # The means learning rate decays to 0.01 of its initial value over max_steps; global_step_offset advances the
        # schedule as if that many steps had been taken already.
        scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps))
        if cfg.global_step_offset > 0:
            factor = scheduler.gamma**cfg.global_step_offset
            for group in scheduler.optimizer.param_groups:
                group["lr"] *= factor
            scheduler.last_epoch = cfg.global_step_offset - 1

        self.train_images = GpuImages(self.trainset, device)
        batches = self.train_images.batches(cfg.batch_size, cfg.seed)

        global_tic = time.time()
        pbar = tqdm.tqdm(range(max_steps), disable=not cfg.progress)
        for step in pbar:
            self._train_step = step
            if cfg.viewer:
                while self.viewer.state == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
            tic = time.time()

            update_started = time.perf_counter()
            data = next(batches)
            camtoworlds = data["camtoworld"]  # [B, 4, 4]
            Ks = data["K"]  # [B, 3, 3]
            pixels = data["image"]  # [B, H, W, 3]
            num_train_rays_per_step = pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            masks = data.get("mask")  # [B, H, W]
            height, width = pixels.shape[1:3]

            means, quats, scales, opacities, colors = self.training_splats(step)
            colors, alphas, _ = self.rasterize(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=self.sh_degree,
                render_mode="RGB",
                masks=masks,
            )

            if self.trainset.white_background:
                bkgd = torch.ones(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)
            elif cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
                colors = colors + bkgd * (1.0 - alphas)

            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid")
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda
            loss = self.add_losses(step, loss)

            loss.backward()
            if cfg.progress:  # loss.item() waits for the GPU
                pbar.set_description(f"loss={loss.item():.3f}")
            self.after_backward(step)

            if cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", self.splats.num_splats, step)
                self.writer.add_scalar("train/mem", mem, step)
                self.writer.flush()

            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            self.update_seconds += time.perf_counter() - update_started
            completed_step = step + 1

            if completed_step == max_steps:
                stats = {
                    "mem": torch.cuda.max_memory_allocated() / 1024**3,
                    "elapsed_time": time.time() - global_tic,
                    "num_GS": self.splats.num_splats,
                }
                print("Step: ", completed_step, stats)
                with open(f"{self.stats_dir}/train_step{completed_step:04d}.json", "w") as f:
                    json.dump(stats, f)

            self.after_step(completed_step)

            if completed_step in eval_steps:
                self.eval(step=completed_step)

            if cfg.viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / max(time.time() - tic, 1e-10)
                self.viewer.render_tab_state.num_train_rays_per_sec = num_train_rays_per_step * num_train_steps_per_sec
                self.viewer.update(step, num_train_rays_per_step)

        self.after_train()

    def export_ply(self) -> None:
        """Writes the trained Gaussians to <output>/point_cloud.ply (3DGS-INRIA ply)."""
        gaussians = self.splats.as_gaussians()
        # gsplat's PLY exporter expects log-scales and logit-opacities.
        export_splats(
            means=gaussians.means.data,
            scales=gaussians.scales.data.log(),
            quats=gaussians.quaternions.data,
            opacities=self.splats.opacities,
            sh0=gaussians.sh.data[:, :1, :],
            shN=gaussians.sh.data[:, 1:, :],
            format="ply",
            save_to=str(result_ply(self.cfg.output)),
        )

    def eval_config(self, step: int, prefix: str, *, save_images: bool) -> EvaluationConfig:
        return EvaluationConfig(
            device=self.device,
            compute_lpips=True,
            compute_dreamsim=False,
            save_images=save_images,
            image_dir=Path(self.render_dir) / f"val_step{step:06d}" / prefix if save_images else None,
            image_name_prefix="",
            image_layout="render",
            quiet=False,
        )

    @torch.no_grad()
    def eval(self, step: int) -> None:
        print("Running evaluation...")
        gaussians = self.splats.as_gaussians()
        run = evaluate_gaussians(
            gaussians=gaussians, dataset=self.valset, config=self.eval_config(step, "raw", save_images=False)
        )
        raw = {
            "psnr": run.mean_metrics.get("psnr", float("nan")),
            "ssim": run.mean_metrics.get("ssim", float("nan")),
            "lpips": run.mean_metrics.get("lpips", float("nan")),
            "elapsed_seconds_per_image": run.mean_elapsed_seconds,
            "num_gaussians": self.splats.num_splats,
        }
        for key in ("psnr", "ssim", "lpips", "num_gaussians"):
            self.writer.add_scalar(f"val/raw/{key}", float(raw[key]), step)
        print(
            f"Raw PSNR: {raw['psnr']:.3f}, SSIM: {raw['ssim']:.4f}, LPIPS: {raw['lpips']:.4f} "
            f"Time: {raw['elapsed_seconds_per_image']:.3f}s/image "
            f"Number of GS: {raw['num_gaussians']}"
        )

        stats = {"step": step, "raw": raw, **self.eval_extra(step, gaussians)}
        with open(f"{self.stats_dir}/val_step{step:06d}.json", "w") as f:
            json.dump(stats, f)
        self.writer.flush()

    def serve_viewer(self) -> None:
        """Keeps the viewer running after training (does not return)."""
        if self.cfg.viewer:
            self.viewer.complete()
            print("Viewer running... Ctrl+C to exit.")
            time.sleep(1000000)

    @torch.no_grad()
    def _viewer_render_fn(self, camera_state: CameraState, render_tab_state: RenderTabState) -> np.ndarray:
        if not isinstance(render_tab_state, GsplatRenderTabState):
            raise TypeError("render_tab_state must be a GsplatRenderTabState instance.")
        if render_tab_state.preview_render:
            width = render_tab_state.render_width
            height = render_tab_state.render_height
        else:
            width = render_tab_state.viewer_width
            height = render_tab_state.viewer_height
        c2w = torch.from_numpy(camera_state.c2w).float().to(self.device)
        K = torch.from_numpy(camera_state.get_K((width, height))).float().to(self.device)

        RENDER_MODE_MAP = {
            "rgb": "RGB",
            "depth(accumulated)": "D",
            "depth(expected)": "ED",
            "alpha": "RGB",
        }

        means, quats, scales, opacities, colors = self.training_splats(self._train_step)
        render_tab_state.total_gs_count = int(means.shape[0])
        render_colors, render_alphas, info = self.rasterize(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            camtoworlds=c2w[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=min(render_tab_state.max_sh_degree, self.sh_degree),
            near_plane=render_tab_state.near_plane,
            far_plane=render_tab_state.far_plane,
            radius_clip=render_tab_state.radius_clip,
            eps2d=render_tab_state.eps2d,
            backgrounds=torch.tensor([render_tab_state.backgrounds], device=self.device) / 255.0,
            render_mode=RENDER_MODE_MAP[render_tab_state.render_mode],
            rasterize_mode=render_tab_state.rasterize_mode,
            camera_model=render_tab_state.camera_model,
        )
        render_tab_state.rendered_gs_count = (info["radii"] > 0).all(-1).sum().item()

        if render_tab_state.render_mode == "rgb":
            # colors represented with sh are not guaranteed to be in [0, 1]
            return render_colors[0, ..., 0:3].clamp(0, 1).cpu().numpy()
        if render_tab_state.render_mode in ["depth(accumulated)", "depth(expected)"]:
            # normalize depth to [0, 1]
            depth = render_colors[0, ..., 0:1]
            if render_tab_state.normalize_nearfar:
                near_plane = render_tab_state.near_plane
                far_plane = render_tab_state.far_plane
            else:
                near_plane = depth.min()
                far_plane = depth.max()
            depth_norm = torch.clip((depth - near_plane) / (far_plane - near_plane + 1e-10), 0, 1)
            if render_tab_state.inverse:
                depth_norm = 1 - depth_norm
            return apply_float_colormap(depth_norm, render_tab_state.colormap).cpu().numpy()
        alpha = render_alphas[0, ..., 0:1]
        if render_tab_state.inverse:
            alpha = 1 - alpha
        return apply_float_colormap(alpha, render_tab_state.colormap).cpu().numpy()
