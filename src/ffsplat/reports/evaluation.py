from __future__ import annotations

import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from gsplat import rasterization
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from ..datasets.blenderparser import BlenderParser
from ..datasets.colmapparser import ColmapParser
from ..datasets.dataset import Dataset
from ..models.gaussians import Gaussians

DEFAULT_DEVICE = "cuda"


def _resolve_dreamsim_cache_dir() -> str:
    return os.environ.get("DREAMSIM_CACHE_DIR") or str(Path(torch.hub.get_dir()).parent / "dreamsim")


@torch.no_grad()
def rasterize_splats(
    gaussians: Gaussians,
    camtoworlds: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    masks: Tensor | None = None,
    use_white_background: bool = False,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    colors = gaussians.sh.data
    background = None
    if use_white_background:
        background = torch.ones(camtoworlds.shape[-3], colors.shape[-1], device=gaussians.device)  # [C, 3]
    render_colors, render_alphas, info = rasterization(
        means=gaussians.means.data,
        quats=gaussians.quaternions.data,
        scales=gaussians.scales.data,
        opacities=gaussians.opacities.data.squeeze(),
        colors=colors,
        viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
        Ks=Ks,  # [C, 3, 3]
        width=width,
        height=height,
        sh_degree=gaussians.sh_degree,
        backgrounds=background,
        packed=True,
    )
    if masks is not None:
        render_colors[~masks] = 0
    return render_colors, render_alphas, info


def tensor_to_pil_image(tensor: Tensor) -> Image.Image:
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    array = tensor.detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
    array = (array * 255.0).astype(np.uint8)
    return Image.fromarray(array)


@dataclass
class ViewSample:
    index: int
    name: str
    dataset_path: Path | None
    metrics: dict[str, float]
    render_path: Path | None
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "dataset_path": str(self.dataset_path) if self.dataset_path else None,
            "metrics": self.metrics,
            "render_path": str(self.render_path) if self.render_path else None,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass
class EvaluationRun:
    variant: str
    per_view: list[ViewSample]
    mean_metrics: dict[str, float]
    mean_elapsed_seconds: float
    assets_dir: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "mean_metrics": self.mean_metrics,
            "mean_elapsed_seconds": self.mean_elapsed_seconds,
            "assets_dir": str(self.assets_dir) if self.assets_dir else None,
            "per_view": [sample.to_dict() for sample in self.per_view],
        }


@dataclass
class EvaluationConfig:
    device: str = DEFAULT_DEVICE
    compute_lpips: bool = True
    compute_dreamsim: bool = True
    save_images: bool = True
    image_dir: Path | None = None
    image_name_prefix: str = ""
    image_layout: Literal["render", "side_by_side"] = "render"
    quiet: bool = False
    strict_image_size: bool = False


def load_dataset(
    dataset_path: Path,
    *,
    quiet: bool = False,
    factor: int = -1,
    test_every: int = 8,
    disable_progress: bool | None = None,
) -> Dataset:
    """Load a dataset from path, automatically detecting COLMAP vs Blender. Blender has its own test split and one
    image size: ``factor`` must be 1 or -1 there."""
    if disable_progress is None:
        disable_progress = quiet or os.getenv("FFSPLAT_NO_PROGRESS") == "1" or not sys.stderr.isatty()
    colmap_dir = dataset_path / "sparse" / "0"
    if not colmap_dir.exists():
        colmap_dir = dataset_path / "sparse"
    parser: Any
    if colmap_dir.exists():
        parser = ColmapParser(
            str(dataset_path), factor=factor, test_every=test_every, disable_progress=disable_progress, quiet=quiet
        )
    elif (dataset_path / "transforms_train.json").exists():
        if factor not in (1, -1):
            raise ValueError(
                f"--eval-data-factor {factor}: {dataset_path} is a Blender dataset, its images have one size; "
                "use 1 or -1 (the default)."
            )
        parser = BlenderParser(str(dataset_path), disable_progress=disable_progress, quiet=quiet)
    else:
        raise ValueError(f"Unsupported dataset format at {dataset_path}")
    return Dataset(parser)


def _ensure_dir(path: Path | None) -> None:
    if path is None:
        return
    path.mkdir(parents=True, exist_ok=True)


def _build_metric_modules(
    *, device: str, compute_lpips: bool, compute_dreamsim: bool
) -> tuple[
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
    LearnedPerceptualImagePatchSimilarity | None,
    tuple[torch.nn.Module, Any] | None,
]:
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)

    lpips = None
    if compute_lpips:
        lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=False).to(device)

    dreamsim_bundle: tuple[torch.nn.Module, Any] | None = None
    if compute_dreamsim:
        from dreamsim import dreamsim  # imported when used: it loads slowly

        model, preprocess = dreamsim(
            pretrained=True,
            device=device,
            cache_dir=_resolve_dreamsim_cache_dir(),
        )
        model.eval()
        dreamsim_bundle = (model, preprocess)

    return psnr, ssim, lpips, dreamsim_bundle


def _save_canvas(
    *,
    render: Tensor,
    target: Tensor,
    layout: Literal["render", "side_by_side"],
    output_path: Path,
) -> None:
    render_np = render.squeeze(0).detach().cpu().numpy()
    target_np = target.squeeze(0).detach().cpu().numpy()
    render_img = (render_np * 255.0).clip(0, 255).astype(np.uint8)
    target_img = (target_np * 255.0).clip(0, 255).astype(np.uint8)

    if layout == "render":
        Image.fromarray(render_img).save(output_path)
        return

    if layout == "side_by_side":
        canvas = np.concatenate([target_img, render_img], axis=1)
        Image.fromarray(canvas).save(output_path)
        return

    raise ValueError(f"Unsupported layout: {layout}")


def _render_view(
    *,
    gaussians: Gaussians,
    device: str,
    dataset: Dataset,
    camtoworlds: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    masks: Tensor | None,
) -> tuple[Tensor, float]:
    use_cuda_events = device.startswith("cuda") and torch.cuda.is_available()
    start_time: float | None = None
    start_event: torch.cuda.Event | None = None
    end_event: torch.cuda.Event | None = None
    if use_cuda_events:
        torch.cuda.synchronize()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    else:
        start_time = time.perf_counter()

    colors, _, _ = rasterize_splats(
        gaussians=gaussians,
        camtoworlds=camtoworlds,
        Ks=Ks,
        width=width,
        height=height,
        masks=masks,
        use_white_background=dataset.white_background,
    )

    if use_cuda_events and start_event is not None and end_event is not None:
        end_event.record()
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event) / 1000.0
    else:
        end_time = time.perf_counter()
        elapsed_time = end_time - (start_time if start_time is not None else end_time)

    colors = torch.clamp(colors, 0.0, 1.0)
    return colors, elapsed_time


def _collect_sample_metrics(
    *,
    colors: Tensor,
    pixels: Tensor,
    device: str,
    metrics_lists: dict[str, list[Tensor]],
    psnr: PeakSignalNoiseRatio,
    ssim: StructuralSimilarityIndexMeasure,
    lpips: LearnedPerceptualImagePatchSimilarity | None,
    dreamsim_model: torch.nn.Module | None,
    dreamsim_preprocess: Any,
) -> dict[str, float]:
    pixels_p = pixels.permute(0, 3, 1, 2)
    colors_p = colors.permute(0, 3, 1, 2)

    sample_metrics: dict[str, float] = {}

    psnr_value = psnr(colors_p, pixels_p)
    metrics_lists["psnr"].append(psnr_value)
    sample_metrics["psnr"] = psnr_value.item()

    ssim_value = ssim(colors_p, pixels_p)
    metrics_lists["ssim"].append(ssim_value)
    sample_metrics["ssim"] = ssim_value.item()

    if lpips is not None:
        lpips_value = lpips(colors_p, pixels_p)
        metrics_lists["lpips"].append(lpips_value)
        sample_metrics["lpips"] = lpips_value.item()

    if dreamsim_model is not None and dreamsim_preprocess is not None:
        render_image = tensor_to_pil_image(colors_p)
        target_image = tensor_to_pil_image(pixels_p)
        render_tensor = dreamsim_preprocess(render_image)
        target_tensor = dreamsim_preprocess(target_image)
        if render_tensor.dim() == 3:
            render_tensor = render_tensor.unsqueeze(0)
        if target_tensor.dim() == 3:
            target_tensor = target_tensor.unsqueeze(0)
        render_tensor = render_tensor.to(device)
        target_tensor = target_tensor.to(device)
        dreamsim_value = dreamsim_model(render_tensor, target_tensor).mean()
        metrics_lists["dreamsim"].append(dreamsim_value)
        sample_metrics["dreamsim"] = dreamsim_value.item()

    return sample_metrics


def _resolve_dataset_path(dataset: Dataset, dataset_index: int) -> Path | None:
    parser = getattr(dataset, "parser", None)
    if parser is None or getattr(parser, "image_paths", None) is None:
        return None
    try:
        return Path(parser.image_paths[dataset_index])
    except (IndexError, TypeError, KeyError):
        return None


def evaluate_gaussians(
    *,
    gaussians: Gaussians,
    dataset: Dataset,
    config: EvaluationConfig,
) -> EvaluationRun:
    """Evaluate rendered Gaussians against a dataset and optionally save renders."""
    device = config.device
    gaussians = gaussians.to(device)
    psnr, ssim, lpips, dreamsim_bundle = _build_metric_modules(
        device=device,
        compute_lpips=config.compute_lpips,
        compute_dreamsim=config.compute_dreamsim,
    )
    dreamsim_model = None
    dreamsim_preprocess = None
    if dreamsim_bundle is not None:
        dreamsim_model, dreamsim_preprocess = dreamsim_bundle

    dataloader: DataLoader[Any] = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)
    elapsed_total = 0.0
    metrics_lists: dict[str, list[Tensor]] = defaultdict(list)

    _ensure_dir(config.image_dir if config.save_images else None)

    samples: list[ViewSample] = []

    for i, data in enumerate(dataloader):
        camtoworlds = data["camtoworld"].to(device)
        Ks = data["K"].to(device)
        pixels = data["image"].to(device)
        masks = data["mask"].to(device) if "mask" in data else None
        height, width = pixels.shape[1:3]

        colors, elapsed_time = _render_view(
            gaussians=gaussians,
            device=device,
            dataset=dataset,
            camtoworlds=camtoworlds,
            Ks=Ks,
            width=width,
            height=height,
            masks=masks,
        )
        elapsed_total += elapsed_time

        sample_metrics = _collect_sample_metrics(
            colors=colors,
            pixels=pixels,
            device=device,
            metrics_lists=metrics_lists,
            psnr=psnr,
            ssim=ssim,
            lpips=lpips,
            dreamsim_model=dreamsim_model,
            dreamsim_preprocess=dreamsim_preprocess,
        )

        output_path: Path | None = None
        if config.save_images and config.image_dir is not None:
            prefix = config.image_name_prefix
            base_name = f"{prefix}{i:04d}.png" if prefix else f"view_{i:04d}.png"
            output_path = config.image_dir / base_name
            _save_canvas(render=colors, target=pixels, layout=config.image_layout, output_path=output_path)

        image_index = int(data.get("image_id", torch.tensor(i)).item())
        dataset_indices = getattr(dataset, "indices", None)
        dataset_index = dataset_indices[i] if dataset_indices is not None else image_index
        dataset_path = _resolve_dataset_path(dataset, dataset_index)

        view_name = dataset_path.stem if dataset_path is not None else f"view_{i:04d}"
        sample = ViewSample(
            index=image_index,
            name=view_name,
            dataset_path=dataset_path,
            metrics=sample_metrics,
            render_path=output_path,
            elapsed_seconds=elapsed_time,
        )
        samples.append(sample)

    mean_metrics = {key: torch.stack(values).mean().item() for key, values in metrics_lists.items()}
    mean_elapsed = elapsed_total / max(len(samples), 1)

    return EvaluationRun(
        variant=config.image_name_prefix.rstrip("_") or "run",
        per_view=samples,
        mean_metrics=mean_metrics,
        mean_elapsed_seconds=mean_elapsed,
        assets_dir=config.image_dir,
    )


def _load_rendered_image_tensor(
    *,
    path: Path,
    width: int,
    height: int,
    device: str,
    resize_filter: Image.Resampling,
    allow_resize: bool,
) -> tuple[Tensor, tuple[int, int]]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        original_size = rgb.size
        if rgb.size != (width, height):
            if not allow_resize:
                raise ValueError(f"Resolution mismatch for {path}: expected {(width, height)}, got {original_size}.")
            rgb = rgb.resize((width, height), resample=resize_filter)
        array = np.asarray(rgb, dtype=np.float32) / 255.0

    tensor = torch.from_numpy(array).unsqueeze(0).to(device)
    return tensor, original_size


def evaluate_rendered_images(
    *,
    image_paths: Sequence[Path],
    dataset: Dataset,
    config: EvaluationConfig,
    resize_filter: Image.Resampling = Image.Resampling.BICUBIC,
    warnings: list[str] | None = None,
) -> EvaluationRun:
    """Evaluate pre-rendered RGB images against a dataset and optionally save normalized copies."""
    if len(image_paths) != len(dataset):
        raise ValueError(
            f"Expected {len(dataset)} rendered images for the selected dataset views, received {len(image_paths)}."
        )

    device = config.device
    psnr, ssim, lpips, dreamsim_bundle = _build_metric_modules(
        device=device,
        compute_lpips=config.compute_lpips,
        compute_dreamsim=config.compute_dreamsim,
    )
    dreamsim_model = None
    dreamsim_preprocess = None
    if dreamsim_bundle is not None:
        dreamsim_model, dreamsim_preprocess = dreamsim_bundle

    dataloader: DataLoader[Any] = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=1)
    elapsed_total = 0.0
    metrics_lists: dict[str, list[Tensor]] = defaultdict(list)

    _ensure_dir(config.image_dir if config.save_images else None)

    samples: list[ViewSample] = []

    for i, (data, image_path) in enumerate(zip(dataloader, image_paths, strict=True)):
        pixels = data["image"].to(device)
        height, width = pixels.shape[1:3]

        start_time = time.perf_counter()
        colors, original_size = _load_rendered_image_tensor(
            path=image_path,
            width=width,
            height=height,
            device=device,
            resize_filter=resize_filter,
            allow_resize=not config.strict_image_size,
        )
        elapsed_time = time.perf_counter() - start_time
        elapsed_total += elapsed_time

        if warnings is not None and original_size != (width, height):
            warnings.append(
                "Resolution mismatch for "
                f"{image_path}: expected {(width, height)}, got {original_size}; resampled before evaluation."
            )

        sample_metrics = _collect_sample_metrics(
            colors=colors,
            pixels=pixels,
            device=device,
            metrics_lists=metrics_lists,
            psnr=psnr,
            ssim=ssim,
            lpips=lpips,
            dreamsim_model=dreamsim_model,
            dreamsim_preprocess=dreamsim_preprocess,
        )

        output_path: Path | None = None
        if config.save_images and config.image_dir is not None:
            prefix = config.image_name_prefix
            base_name = f"{prefix}{i:04d}.png" if prefix else f"view_{i:04d}.png"
            output_path = config.image_dir / base_name
            _save_canvas(render=colors, target=pixels, layout="render", output_path=output_path)

        image_index = int(data.get("image_id", torch.tensor(i)).item())
        dataset_indices = getattr(dataset, "indices", None)
        dataset_index = dataset_indices[i] if dataset_indices is not None else image_index
        dataset_path = _resolve_dataset_path(dataset, dataset_index)
        view_name = dataset_path.stem if dataset_path is not None else f"view_{i:04d}"
        sample = ViewSample(
            index=image_index,
            name=view_name,
            dataset_path=dataset_path,
            metrics=sample_metrics,
            render_path=output_path if output_path is not None else image_path,
            elapsed_seconds=elapsed_time,
        )
        samples.append(sample)

    mean_metrics = {key: torch.stack(values).mean().item() for key, values in metrics_lists.items()}
    mean_elapsed = elapsed_total / max(len(samples), 1)

    return EvaluationRun(
        variant=config.image_name_prefix.rstrip("_") or "run",
        per_view=samples,
        mean_metrics=mean_metrics,
        mean_elapsed_seconds=mean_elapsed,
        assets_dir=config.image_dir,
    )


def write_metrics_csv(path: Path, runs: Iterable[EvaluationRun]) -> None:
    """Write per-view metrics for the provided runs to a CSV file."""
    import csv

    runs = list(runs)
    if not runs:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    view_keys: set[str] = set()
    metric_names: set[str] = set()
    for run in runs:
        for sample in run.per_view:
            metric_names.update(sample.metrics.keys())
            view_keys.add(sample.name)

    metric_headers = sorted(metric_names)

    with path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        header = ["view", "variant", *metric_headers, "render_path"]
        writer.writerow(header)

        for run in runs:
            for sample in run.per_view:
                row = [sample.name, run.variant]
                for metric in metric_headers:
                    value = sample.metrics.get(metric)
                    row.append(f"{value:.6f}" if value is not None else "")
                row.append(str(sample.render_path) if sample.render_path else "")
                writer.writerow(row)


def save_diff_image(baseline: Path, compressed: Path, output_path: Path) -> None:
    """Save an absolute-difference image between two RGB images."""
    baseline_img = Image.open(baseline).convert("RGB")
    compressed_img = Image.open(compressed).convert("RGB")
    baseline_np = np.asarray(baseline_img, dtype=np.int16)
    compressed_np = np.asarray(compressed_img, dtype=np.int16)
    diff = np.abs(baseline_np - compressed_np).astype(np.uint8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(diff).save(output_path)


__all__ = [
    "EvaluationConfig",
    "EvaluationRun",
    "ViewSample",
    "evaluate_gaussians",
    "evaluate_rendered_images",
    "load_dataset",
    "rasterize_splats",
    "save_diff_image",
    "tensor_to_pil_image",
    "write_metrics_csv",
]
