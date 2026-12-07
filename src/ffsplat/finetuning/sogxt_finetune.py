from __future__ import annotations

import shutil
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ..containers import SOG_XT_FORMAT, write_container
from ..reports import ReportContext, TimingRecorder
from ..sogxt.container import SogXtContainerWriter
from ..sogxt.core import SogXtCore, SogXtQuantizedImages, SogXtState, SogXtTensorStorage
from ..sogxt.losses import (
    f_rest_centroids_codebook_tv_loss,
    jpeg_residual_rate_proxy_losses,
    masked_image_tv_l1,
    quaternion_image_tv_loss,
    quaternion_jpeg_residual_l1_loss,
)
from ..storage import write_container_to_path

if TYPE_CHECKING:
    from ..models.gaussians import Gaussians
    from ..training.splats import TrainableSplats
    from .fine_tune import FinetuneConfig


def final_container_path(cfg: FinetuneConfig) -> Path:
    """The fine-tuned scene (planes + meta.json): one ZIP, or with --folder a folder, at <output>/scene.sog-xt."""
    return Path(cfg.output) / "scene.sog-xt"


@dataclass(frozen=True)
class SogXtWeightedLossTerm:
    loss_name: str
    loss: torch.Tensor
    weight_name: str
    weight: float


@dataclass(frozen=True)
class SogXtAuxLosses:
    zero: torch.Tensor
    terms: tuple[SogXtWeightedLossTerm, ...]

    @property
    def total(self) -> torch.Tensor:
        total = self.zero
        for term in self.terms:
            total = total + term.weight * term.loss
        return total


class SogXtFineTuneAdapter:
    """SOG-XT fine-tuning integration: refresh state, roundtrip, aux losses, eval containers."""

    def __init__(self, *, cfg: FinetuneConfig, timing_report: ReportContext | None = None) -> None:
        self.cfg = cfg
        self.timing = TimingRecorder(timing_report)

        train = cfg.sog_xt_train
        fmt = cfg.sog_xt

        self.train_roundtrip_enabled = bool(train.train_roundtrip)
        self._structure_refresh_steps = set(train.structure_refresh_steps)
        self._layout_refresh_steps = set(train.layout_refresh_steps)
        self._vq_refresh_steps = set(train.vq_refresh_steps)
        self._range_refresh_steps = set(train.range_refresh_steps)
        self._covsym_steps = set(train.covsym_steps)

        image_codec_params: dict[str, object] | None = None
        if str(fmt.image_codec) == "webp":
            image_codec_params = {
                "lossless": bool(fmt.webp_lossless),
                "quality": int(fmt.webp_quality),
                "method": int(fmt.webp_method),
                "exact": bool(fmt.webp_exact),
                "threads": int(fmt.webp_threads),
            }

        self.core = SogXtCore(fmt, timing_recorder=self.timing)
        self.writer = SogXtContainerWriter(image_codec=fmt.image_codec, image_codec_params=image_codec_params)
        self.proxy_writer = SogXtContainerWriter(
            image_codec="png", optimize_png=False, image_codec_params={"compress_level": 1, "optimize": False}
        )

        self.state: SogXtState | None = None
        self.last_layout_refresh_step: int | None = None

    def should_refresh(self, step: int) -> bool:
        return (
            step in self._structure_refresh_steps
            or step in self._layout_refresh_steps
            or step in self._vq_refresh_steps
            or step in self._range_refresh_steps
            or step in self._covsym_steps
        )

    def refresh_if_due(self, *, step: int, splats: TrainableSplats) -> None:
        if not self.should_refresh(step):
            return

        gaussians = splats.as_gaussians()

        fmt = self.cfg.sog_xt
        train = self.cfg.sog_xt_train

        num_sh_rest_clusters = int(fmt.num_sh_clusters)
        if fmt.sh_cluster_divisor is not None:
            from ..utils.cluster_count import resolve_square_cluster_count_from_divisor

            num_sh_rest_clusters = resolve_square_cluster_count_from_divisor(
                num_primitives=int(gaussians.means.data.shape[0]),
                cluster_divisor=int(fmt.sh_cluster_divisor),
                min_clusters=fmt.min_sh_clusters,
                max_clusters=int(fmt.max_sh_clusters),
            )

        did_structure_refresh = step in self._structure_refresh_steps or self.state is None
        did_layout_refresh = did_structure_refresh or step in self._layout_refresh_steps

        if did_structure_refresh:
            with self.timing.scope(step=step, stage="train", source="fine_tune"):
                self.state = self.core.structure_refresh(
                    gaussians,
                    seed=self.cfg.seed,
                    refresh_ranges=True,
                    num_sh_rest_clusters=num_sh_rest_clusters,
                )
        else:
            with self.timing.scope(step=step, stage="train", source="fine_tune"):
                if step in self._layout_refresh_steps:
                    self.state.layout = self.core.refresh_layout(gaussians, seed=self.cfg.seed)
                if step in self._vq_refresh_steps:
                    self.state.vq = self.core.refresh_vq(
                        gaussians,
                        layout=self.state.layout,
                        seed=self.cfg.seed,
                        num_clusters=num_sh_rest_clusters,
                    )
                if step in self._range_refresh_steps:
                    self.state.ranges = self.core.refresh_ranges(gaussians, self.state)

        covsym_on_layout_refresh = bool(train.covsym_on_layout_refresh)
        covsym_due = covsym_on_layout_refresh and did_layout_refresh
        covsym_due = covsym_due or (step in self._covsym_steps)
        if covsym_due:
            with self.timing.scope(step=step, stage="train", source="fine_tune"):
                gaussians_opt, _stats = self.core.optimize_covariance_symmetry(
                    gaussians,
                    self.state,
                    sign_mode=train.covsym_sign_mode,
                    max_iters=int(train.covsym_max_iters),
                    driver=train.covsym_driver,
                    min_blur_radius=int(train.covsym_min_blur_radius),
                )
            splats.quats.data.copy_(gaussians_opt.quaternions.data)
            splats.scales.data.copy_(torch.log(gaussians_opt.scales.data))
            self.state.ranges = self.core.refresh_ranges(gaussians_opt, self.state)

        if step in self._layout_refresh_steps:
            self.last_layout_refresh_step = step

    def roundtrip_with_images(self, gaussians: Gaussians) -> tuple[Gaussians, SogXtQuantizedImages]:
        if not self.train_roundtrip_enabled:
            raise RuntimeError("SOG-XT train roundtrip is not enabled.")
        if self.state is None:
            raise RuntimeError("SOG-XT roundtrip requires a structure refresh before use.")

        from torch.profiler import record_function

        with record_function("sogxt_roundtrip"):
            with record_function("sogxt_encode_tensor_storage"):
                storage = self.core.encode_tensor_storage_from_state(gaussians, self.state)
            with record_function("sogxt_decode_from_tensor_storage"):
                decoded = self.core.decode_from_tensor_storage(storage)
        return decoded, storage.images

    def encode_storage(self, gaussians: Gaussians, *, step: int | None = None) -> SogXtTensorStorage:
        if self.state is None:
            raise RuntimeError("SOG-XT encoding requires a structure refresh before use.")
        with self.timing.record(
            "Quantized image build",
            op_type="sogxt_quantized_image_build",
            params={"step": step, "stage": "val", "source": "fine_tune"},
            category="compute",
            cuda=True,
        ):
            return self.core.encode_tensor_storage_from_state(gaussians, self.state)

    def final_layout_refresh(self, gaussians: Gaussians, *, step: int | None = None) -> None:
        if self.state is None:
            raise RuntimeError("SOG-XT final layout refresh requires state to be initialized.")
        with self.timing.scope(step=step, stage="val", phase="final_layout_refresh", source="fine_tune"):
            self.state.layout = self.core.refresh_layout(gaussians, seed=self.cfg.seed)

    def compute_aux_losses(self, *, images: SogXtQuantizedImages, step: int, max_steps: int) -> SogXtAuxLosses:
        """The format's losses on the quantized planes, one row each: loss name, weight name, lambda, loss. Rows with
        lambda 0 are skipped; the others are weighted by lambda times the warm-up factor."""
        zero = images.quaternions.new_tensor(0.0)
        if not self.train_roundtrip_enabled:
            return SogXtAuxLosses(zero=zero, terms=())
        train = self.cfg.sog_xt_train
        fmt = self.cfg.sog_xt

        warmup_start = int(train.aux_warmup_start_frac * max_steps)
        warmup_steps = max(1, int(train.aux_warmup_frac * max_steps))
        warmup_t = max(0.0, min(1.0, (step - warmup_start) / warmup_steps))
        post_steps = int(train.aux_post_layout_refresh_warmup_frac * max_steps)
        refreshed = self.last_layout_refresh_step
        if refreshed is not None and step >= refreshed and post_steps > 0:
            warmup_t *= max(0.0, min(1.0, (step - refreshed) / post_steps))

        tv = partial(masked_image_tv_l1, active_mask=images.active_mask)
        rows = [
            ("quat_tvloss", "quat_tv_weight", train.quat_tv_lambda,
             lambda: quaternion_image_tv_loss(images, quant_max=fmt.quat_quant_max)),
            ("opacities_tvloss", "opacities_tv_weight", train.opacities_tv_lambda,
             lambda: tv(images.opacities, value_scale=fmt.opacities_quant_max)),
            ("scales_tvloss", "scales_tv_weight", train.scales_tv_lambda,
             lambda: tv(images.scales, value_scale=fmt.scales_quant_max)),
            ("means_bytes_0_tvloss", "means_bytes_0_tv_weight", train.means_bytes_tv_lambda,
             lambda: tv(images.means_bytes_0, value_scale=255.0)),
            ("means_bytes_1_tvloss", "means_bytes_1_tv_weight", train.means_bytes_tv_lambda,
             lambda: tv(images.means_bytes_1, value_scale=255.0)),
            ("f_dc_tvloss", "f_dc_tv_weight", train.f_dc_tv_lambda,
             lambda: tv(images.f_dc, value_scale=fmt.f_dc_quant_max)),
            ("f_rest_centroids_tvloss", "f_rest_centroids_tv_weight", train.f_rest_centroids_tv_lambda,
             lambda: f_rest_centroids_codebook_tv_loss(images, value_scale=fmt.f_rest_centroids_quant_max)),
        ]  # fmt: skip
        jpeg_q = train.quat_jpeg_q
        if jpeg_q is not None:  # quaternions as JPEG + residual
            rates = cache(lambda: jpeg_residual_rate_proxy_losses(
                images.quaternions, active_mask=images.active_mask, jpeg_quality=jpeg_q,
                residual_tv_beta=train.quat_residual_rate_tv_beta,
            ))  # fmt: skip
            rows += [
                ("quat_residual_l1", "quat_residual_l1_weight", train.quat_residual_l1_lambda,
                 lambda: quaternion_jpeg_residual_l1_loss(images, jpeg_quality=jpeg_q)),
                ("quat_jpeg_rate_proxy", "quat_jpeg_rate_weight", train.quat_jpeg_rate_lambda,
                 lambda: rates().jpeg_rate_proxy),
                ("quat_residual_rate_proxy", "quat_residual_rate_weight", train.quat_residual_rate_lambda,
                 lambda: rates().residual_rate_proxy),
            ]  # fmt: skip
        terms = tuple(
            SogXtWeightedLossTerm(name, loss(), weight_name, lam * warmup_t)
            for name, weight_name, lam, loss in rows
            if lam > 0.0
        )
        return SogXtAuxLosses(zero=zero, terms=terms)

    def write_proxy_container(
        self, storage: SogXtTensorStorage, *, step: int
    ) -> tuple[str, int, dict[str, int], float, dict[str, float] | None]:
        """The fast PNG proxy of an evaluation step, <output>/proxy_containers/val_step<step>/, for its size."""
        return self._write(storage, step=step, final=False)

    def write_final_container(
        self, storage: SogXtTensorStorage, *, step: int
    ) -> tuple[str, int, dict[str, int], float, dict[str, float] | None]:
        """The fine-tuned scene, <output>/scene.sog-xt."""
        return self._write(storage, step=step, final=True)

    def _write(
        self, storage: SogXtTensorStorage, *, step: int, final: bool
    ) -> tuple[str, int, dict[str, int], float, dict[str, float] | None]:
        """Path, size, size per file, image encoding seconds, quaternion JPEG stats."""
        writer = self.writer if final else self.proxy_writer
        with self.timing.record(
            "Image encoding",
            op_type="sogxt_image_encoding",
            params={"step": step, "stage": "val", "phase": "final" if final else "proxy", "source": "fine_tune"},
            category="io",
        ):
            container, image_encode_seconds, quat_stats = writer.encode_image_container(
                storage, quat_jpeg_quality=self.cfg.sog_xt_train.quat_jpeg_q
            )
        if final:
            root = final_container_path(self.cfg)
            # a previous run's folder or ZIP: no stale files, no mixed meta.json and container_meta.yaml
            if root.is_dir():
                shutil.rmtree(root)
            root.unlink(missing_ok=True)
            write_container(container, root, output_format=SOG_XT_FORMAT, folder=self.cfg.folder)
        else:
            root = Path(self.cfg.output) / "proxy_containers" / f"val_step{step:06d}"
            write_container_to_path(container, root)
        sizes = {key: container.size_bytes(key) for key in container.list()}
        return str(root), container.total_size_bytes(), sizes, image_encode_seconds, quat_stats
