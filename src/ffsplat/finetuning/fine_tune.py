"""`ffsplat finetune`: encoding-aware fine-tuning with a SOG-XT encode/decode round trip in every step.

The fine-tuned scene (planes + meta.json) is written to `<output>/scene.sog-xt`: one stored ZIP, or with `--folder` a
folder of that name (the layout of the published scenes)."""

import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import tyro
from torch import Tensor

from ..coding.scene_decoder import decode_gaussians
from ..datasets.kind import dataset_kind
from ..models.gaussians import Gaussians
from ..reports.context import ReportContext
from ..reports.evaluation import evaluate_gaussians
from ..reports.finetune_summary import write_finetune_summary_html
from ..training.trainer import SplatTensors, TrainConfig, Trainer, result_ply, train_data_factor
from .sogxt_finetune import SogXtFineTuneAdapter, final_container_path


@dataclass
class SogXtFormatConfig:
    """SOG-XT as fine-tuned in the paper."""

    # Lossless image codec used by the SOG-XT planes.
    image_codec: Literal["png", "webp", "avif"] = "webp"
    # WebP: lossless mode (Pillow's lossless; used with --sog-xt.image-codec webp, as are the next four)
    webp_lossless: bool = True
    # WebP: Pillow's quality, the compression effort in lossless mode
    webp_quality: int = 100
    # WebP: Pillow's method, 0 (fast) to 6 (small)
    webp_method: int = 4
    # WebP: Pillow's exact, keeps the RGB values of transparent pixels
    webp_exact: bool = True
    # WebP: encoder threads
    webp_threads: int = 1
    # SOG-XT grid padding multiple (controls output image side length).
    align_multiple: int = 8
    # PLAS min block size (controls sort granularity for both grid + centroids).
    plas_min_block_size: int = 8
    # Means signed-log quantization max value (min is always 0; stored via 2x uint8 bytes).
    means_quant_max_u16: int = 65535
    # Opacity-logit quantization max value (min is always 0).
    opacities_quant_max: int = 255
    # Scale-log quantization max value (min is always 0).
    scales_quant_max: int = 255
    # Quaternion quantization max value for SOG-XT simple min/max quantization (codes 1..max+1, at most 254).
    quat_quant_max: int = 99
    # SH DC quantization max value (min is always 0).
    f_dc_quant_max: int = 255
    # SH-rest centroids quantization max value (min is always 0).
    f_rest_centroids_quant_max: int = 99
    # SH-rest centroids min/max mode: "rgb" computes min/max in tiled image space (3 channels), "coeff45" per SH-rest
    # coefficient (45 channels). With "rgb" the fine-tuned scene is described by container_meta.yaml, not meta.json.
    f_rest_centroids_range_mode: Literal["rgb", "coeff45"] = "coeff45"
    # SH-rest centroid sorting in VQ refresh (reorders the codebook + remaps labels).
    sh_centroid_sort: Literal["plas", "lexicographic", "none"] = "plas"
    # SOG-XT SH-rest VQ clusters, used with --sog-xt.sh-cluster-divisor None.
    num_sh_clusters: int = 65536
    # SOG-XT SH-rest VQ clusters: the Gaussian count divided by this, rounded down to a square of a multiple of 8
    # (None: --sog-xt.num-sh-clusters)
    sh_cluster_divisor: int | None = 8
    # Lower bound of the cluster count from --sog-xt.sh-cluster-divisor
    min_sh_clusters: int | None = 64
    # Upper bound of the cluster count from --sog-xt.sh-cluster-divisor
    max_sh_clusters: int = 65536
    # PLAS ordering: weight of the low byte of the means (0 leaves the feature out, as for the next four)
    layout_feat_means_b0_weight: float = 0.2
    # PLAS ordering: weight of the high byte of the means
    layout_feat_means_b1_weight: float = 1.0
    # PLAS ordering: weight of the log scales
    layout_feat_scales_weight: float = 0.0
    # PLAS ordering: weight of the quaternions
    layout_feat_quats_weight: float = 0.0
    # PLAS ordering: weight of the opacities
    layout_feat_opacities_weight: float = 0.0


@dataclass
class SogXtTrainConfig:
    """The paper's fine-tuning schedule."""

    # Enable SOG-XT compression-aware fine-tuning via an encode->decode roundtrip in the training forward pass.
    train_roundtrip: bool = True
    # Write SOG-XT containers at evaluation steps: a PNG proxy (size tracking), and after the last step the fine-tuned
    # scene instead. Without it fine-tuning writes no SOG-XT scene (and needs --no-summary-html).
    save_container_at_eval: bool = True
    # Do a final SOG-XT PLAS/layout refresh when writing the *final* container.
    # This does not affect fine-tuning, only the final container byte size.
    final_layout_refresh: bool = False
    # SOG-XT aux losses (all terms): start of their linear warmup, as a fraction of --max-steps
    aux_warmup_start_frac: float = 0.35
    # SOG-XT aux losses (all terms): length of their linear warmup to the full weight, as a fraction of --max-steps
    aux_warmup_frac: float = 0.25
    # Re-warmup of the SOG-XT aux losses after a layout refresh (--sog-xt-train.layout-refresh-steps), as a fraction
    # of --max-steps; 0: none.
    aux_post_layout_refresh_warmup_frac: float = 0.0
    # Weight for masked TV loss on the SOG-XT quaternion image (plane quaternions).
    quat_tv_lambda: float = 1e-2
    # Weight for masked TV loss on the SOG-XT opacities image (plane opacities).
    opacities_tv_lambda: float = 1e-4
    # Weight for masked TV loss on the SOG-XT scales image (plane scales).
    scales_tv_lambda: float = 1e-4
    # Weight for masked TV loss on the SOG-XT means bytes images (planes means_bytes_0/1).
    means_bytes_tv_lambda: float = 1e-4
    # Weight for masked TV loss on the SOG-XT f_dc image (plane f_dc).
    f_dc_tv_lambda: float = 1e-4
    # Weight for TV loss on the untiled SH-rest codebook (plane f_rest_centroids).
    f_rest_centroids_tv_lambda: float = 0.0
    # JPEG quality used for SOG-XT quaternion JPEG+residual containers and residual regularization.
    # None: quaternions are stored as the normal lossless image field. When set, the fine-tuned
    # scene is described by container_meta.yaml, not meta.json.
    quat_jpeg_q: int | None = None
    # Weight for L1 loss on the signed quaternion JPEG residual (differentiable JPEG simulation).
    quat_residual_l1_lambda: float = 0.0
    # Weight for a JPEG "rate proxy" term computed from quantized DCT coefficients.
    quat_jpeg_rate_lambda: float = 0.0
    # Weight for a residual "rate proxy" term: mean(abs(residual)) + beta * TV(residual).
    quat_residual_rate_lambda: float = 0.0
    # Beta used inside the residual rate proxy: residual_l1 + beta * residual_tv.
    quat_residual_rate_tv_beta: float = 0.0
    # Refresh non-differentiable SOG-XT structure at these steps.
    structure_refresh_steps: list[int] = field(default_factory=lambda: [0])
    # Refresh SOG-XT layout structure (padding + PLAS order) at these steps.
    layout_refresh_steps: list[int] = field(default_factory=list)
    # Refresh SOG-XT VQ structure (labels / codebook assignment) at these steps.
    vq_refresh_steps: list[int] = field(default_factory=list)
    # Refresh SOG-XT quantization ranges at these steps.
    range_refresh_steps: list[int] = field(default_factory=list)
    # Run covariance symmetry optimization (SOG-grid-covsym) whenever SOG-XT layout is refreshed.
    covsym_on_layout_refresh: bool = True
    # Run covariance symmetry optimization at these fractions of --max-steps. Only used without
    # --sog-xt-train.covsym-steps; give this option without values to turn it off.
    covsym_step_fracs: list[float] = field(default_factory=lambda: [0.6, 0.8])
    # Run covariance symmetry optimization at these steps (without requiring a layout refresh), instead of
    # --sog-xt-train.covsym-step-fracs.
    covsym_steps: list[int] = field(default_factory=list)
    # Covariance symmetry optimization sign mode.
    covsym_sign_mode: Literal["canonical_w", "optimize"] = "optimize"
    # Max iterations for covariance symmetry optimization.
    covsym_max_iters: int = 8
    # Covariance symmetry optimization driver.
    covsym_driver: Literal["local", "plas"] = "plas"
    # Minimum blur radius for the PLAS-like covsym driver.
    covsym_min_blur_radius: int = 1


@dataclass
class FinetuneConfig(TrainConfig):
    """Defaults are the paper's fine-tuning setting; only the data factors depend on the dataset.
    Writes the fine-tuned scene to <output>/scene.sog-xt."""

    # Number of training steps
    max_steps: int = 4_000
    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 8
    # Steps after which the test views are evaluated; --max-steps always is, and step 0 unless --no-summary-html
    eval_steps: list[int] = field(default_factory=list)
    # Paper setting: 40000 with --max-steps 4000 multiplies the means learning rate by 0.01 ** 10 = 1e-20, so the
    # positions stay where the input put them; the other learning rates are not scheduled.
    global_step_offset: int = 40_000

    sog_xt: SogXtFormatConfig = field(default_factory=SogXtFormatConfig)
    sog_xt_train: SogXtTrainConfig = field(default_factory=SogXtTrainConfig)
    # Write the fine-tuned scene <output>/scene.sog-xt as a folder instead of one ZIP.
    folder: bool = False
    # Also write the fine-tuned Gaussians before encoding, as a 3DGS-INRIA ply: <output>/point_cloud.ply
    save_ply: bool = False
    # Write <output>/finetune_summary.html, before and after fine-tuning side by side (evaluates step 0 as well).
    summary_html: bool = True


class FinetuneTrainer(Trainer):
    """Renders the decoded SOG-XT round trip of the splats in every step and adds the codec's auxiliary losses."""

    cfg: FinetuneConfig

    def __init__(self, cfg: FinetuneConfig) -> None:
        proxies = Path(cfg.output) / "proxy_containers"
        written = (final_container_path(cfg), proxies, *([result_ply(cfg.output)] if cfg.save_ply else []))
        if any(Path(cfg.input).resolve().is_relative_to(p.resolve()) for p in written):
            raise ValueError(
                f"--input {cfg.input} is the scene this run writes or one of its proxies; fine-tune into another --output"
            )
        # These two may stop the run: before the old run's files go.
        cfg.train_data_factor = train_data_factor(cfg)
        dataset_kind(
            Path(cfg.dataset_path), train_data_factor=cfg.train_data_factor, eval_data_factor=cfg.eval_data_factor
        )
        shutil.rmtree(Path(cfg.output) / "stats", ignore_errors=True)  # the report reads every stats file there
        shutil.rmtree(proxies, ignore_errors=True)  # an older run's proxies would sit next to the new scene
        if cfg.summary_html:  # the summary compares the final container with step 0
            cfg.eval_steps = sorted(set(cfg.eval_steps) | {0})
        train = cfg.sog_xt_train
        if not train.covsym_steps and train.covsym_step_fracs:
            train.covsym_steps = [int(frac * cfg.max_steps) for frac in train.covsym_step_fracs]
        super().__init__(cfg)
        self.timing_report = (
            ReportContext(profile="fine_tune", profile_version="1", output_path=str(cfg.output), level="full")
            if cfg.summary_html
            else None
        )
        self.sogxt = SogXtFineTuneAdapter(cfg=cfg, timing_report=self.timing_report)
        self.sogxt.refresh_if_due(step=0, splats=self.splats)
        self._sogxt_images = None

    def training_splats(self, step: int) -> SplatTensors:
        if not self.sogxt.train_roundtrip_enabled:
            return super().training_splats(step)
        decoded, self._sogxt_images = self.sogxt.roundtrip_with_images(self.splats.as_gaussians())
        return (
            decoded.means.data,
            decoded.quaternions.data,
            decoded.scales.data,
            decoded.opacities.data.squeeze(-1),
            decoded.sh.data,
        )

    def add_losses(self, step: int, loss: Tensor) -> Tensor:
        if self._sogxt_images is None:
            return loss
        aux = self.sogxt.compute_aux_losses(images=self._sogxt_images, step=step, max_steps=self.cfg.max_steps)
        if self.cfg.tb_every > 0 and step % self.cfg.tb_every == 0:
            for term in aux.terms:
                self.writer.add_scalar(f"train/sog_xt_{term.loss_name}", term.loss.item(), step)
                self.writer.add_scalar(f"train/sog_xt_{term.weight_name}", float(term.weight), step)
        return loss + aux.total

    def after_step(self, completed_step: int) -> None:
        self.sogxt.refresh_if_due(step=completed_step, splats=self.splats)

    @torch.no_grad()
    def eval_extra(self, step: int, gaussians: Gaussians) -> dict[str, Any]:
        """Encode the splats, write the proxy container (the final one at max_steps), evaluate the decoded scene."""
        cfg = self.cfg
        if not cfg.sog_xt_train.save_container_at_eval:
            return {"sog_xt": None, "sog_xt_path": None, "sog_xt_file_sizes": None}

        final = step == cfg.max_steps
        if final and cfg.sog_xt_train.final_layout_refresh:
            self.sogxt.final_layout_refresh(gaussians, step=step)
        storage = self.sogxt.encode_storage(gaussians, step=step)
        write = self.sogxt.write_final_container if final else self.sogxt.write_proxy_container
        sogxt_container_path, size_bytes, sogxt_container_file_sizes, image_encode_seconds, sogxt_quat_stats = write(
            storage, step=step
        )
        kind = "final" if final else "proxy"

        if final or cfg.sog_xt_train.quat_jpeg_q is not None:
            decoded = decode_gaussians(sogxt_container_path, "SOG-XT", verbose=False)
        else:
            decoded = self.sogxt.core.decode_from_tensor_storage(storage)

        sogxt_run = evaluate_gaussians(
            gaussians=decoded,
            dataset=self.valset,
            config=self.eval_config(step, "sog_xt", save_images=cfg.summary_html),
        )
        sogxt_metrics = {
            "psnr": float(sogxt_run.mean_metrics.get("psnr", float("nan"))),
            "ssim": float(sogxt_run.mean_metrics.get("ssim", float("nan"))),
            "lpips": float(sogxt_run.mean_metrics.get("lpips", float("nan"))),
            "elapsed_seconds_per_image": float(sogxt_run.mean_elapsed_seconds),
            "num_gaussians": int(self.splats.num_splats),
            f"container_size_bytes_{kind}": int(size_bytes),
            f"image_encode_seconds_{kind}": float(image_encode_seconds),
            "container_size_bytes": int(size_bytes),
        }

        if cfg.summary_html:
            with open(f"{self.stats_dir}/val_sog_xt_run_step{step:06d}.json", "w") as f:
                json.dump(sogxt_run.to_dict(), f)

        tb = {
            f"container_size_bytes_{kind}": size_bytes,
            f"image_encode_seconds_{kind}": image_encode_seconds,
            **(sogxt_quat_stats or {}),
            "psnr": sogxt_metrics["psnr"],
            "ssim": sogxt_metrics["ssim"],
            "lpips": sogxt_metrics["lpips"],
        }
        for key, value in tb.items():
            self.writer.add_scalar(f"val-sog-xt/{key}", float(value), step)

        container = f"Final({cfg.sog_xt.image_codec})" if final else "Proxy(PNG)"
        print(
            f"SOG-XT PSNR: {sogxt_metrics['psnr']:.3f}, SSIM: {sogxt_metrics['ssim']:.4f}, "
            f"LPIPS: {sogxt_metrics['lpips']:.4f} "
            f"{container}: {size_bytes / 1_000_000:.2f} MB @ {image_encode_seconds:.3f}s"
        )
        return {
            "sog_xt": sogxt_metrics,
            "sog_xt_path": sogxt_container_path,
            "sog_xt_file_sizes": sogxt_container_file_sizes,
        }

    def after_train(self) -> None:
        if self.cfg.save_ply:
            self.export_ply()
        if not self.cfg.summary_html:
            return
        if self.timing_report is not None:
            steps = self.cfg.max_steps
            train_stage_coding_seconds = sum(
                event.elapsed_ms / 1000.0
                for event in self.timing_report.ops
                if event.params.get("source") == "fine_tune"
                and event.params.get("stage") == "train"
                and event.op_type.startswith("sogxt_")
            )
            training_updates_end = time.perf_counter()
            self.timing_report.add_op_event(
                op_type="fine_tune_updates",
                params={
                    "source": "fine_tune",
                    "stage": "train",
                    "phase": "updates",
                    "steps": steps,
                    "includes_eval": False,
                },
                start_perf=training_updates_end - self.update_seconds,
                end_perf=training_updates_end,
                category="compute",
                timing_label="Fine-tuning optimization updates",
            )
            fine_tune_total_seconds = self.update_seconds + train_stage_coding_seconds
            self.timing_report.add_op_event(
                op_type="fine_tune_total_excluding_eval",
                params={
                    "source": "fine_tune",
                    "stage": "train",
                    "phase": "total_excluding_eval",
                    "steps": steps,
                    "includes_eval": False,
                    "training_update_seconds": self.update_seconds,
                    "train_stage_coding_seconds": train_stage_coding_seconds,
                },
                start_perf=training_updates_end - fine_tune_total_seconds,
                end_perf=training_updates_end,
                category="other",
                timing_label="Fine-tuning total (excluding eval)",
            )
            self.sogxt.timing.resolve_cuda_events()
        write_finetune_summary_html(
            output_dir=Path(self.cfg.output),
            input_path=Path(self.cfg.input),
            stats_dir=Path(self.stats_dir),
            timing_report=self.timing_report,
        )


def run_cli() -> None:
    """Parse fine-tuning CLI arguments and run training."""
    cfg = tyro.cli(FinetuneConfig)
    if cfg.summary_html and not cfg.sog_xt_train.save_container_at_eval:
        raise ValueError("--summary-html needs --sog-xt-train.save-container-at-eval; add --no-summary-html")

    trainer = FinetuneTrainer(cfg)
    trainer.train()
    trainer.serve_viewer()


def main() -> None:
    """Module entry point for fine-tuning."""
    run_cli()


if __name__ == "__main__":
    main()
