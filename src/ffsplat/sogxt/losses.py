from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch

from .core import SogXtQuantizedImages

if TYPE_CHECKING:
    pass


def masked_image_tv_l1(
    image: torch.Tensor,
    *,
    active_mask: torch.Tensor,
    value_scale: float,
) -> torch.Tensor:
    x = image.to(torch.float32) / float(value_scale)
    if x.ndim == 2:
        return masked_tv_l1(x, active_mask=active_mask)
    x_chw = x.permute(2, 0, 1).contiguous()
    return masked_tv_l1(x_chw, active_mask=active_mask)


def quaternion_image_tv_loss(images: SogXtQuantizedImages, *, quant_max: float = 255.0) -> torch.Tensor:
    q = images.quaternions.to(torch.float32) / float(quant_max)  # (H, W, 4)
    m = images.active_mask > 0  # (H, W)

    dx = q[:, 1:, :] - q[:, :-1, :]
    dy = q[1:, :, :] - q[:-1, :, :]

    mx = m[:, 1:] & m[:, :-1]
    my = m[1:, :] & m[:-1, :]

    tvx = (dx.abs().sum(dim=-1) * mx).sum() / mx.sum()
    tvy = (dy.abs().sum(dim=-1) * my).sum() / my.sum()
    return tvx + tvy


def masked_tv_l1(x: torch.Tensor, *, active_mask: torch.Tensor) -> torch.Tensor:
    """Masked L1 total variation for BCHW-like tensors.

    Args:
        x: Tensor shaped (B, H, W) or (H, W).
        active_mask: Mask shaped (H, W) with active pixels > 0.
    """
    if x.ndim == 2:
        x = x[None]

    m = active_mask > 0  # (H, W)
    dx = x[..., 1:] - x[..., :-1]  # (B, H, W-1)
    dy = x[:, 1:, :] - x[:, :-1, :]  # (B, H-1, W)

    mx = m[:, 1:] & m[:, :-1]  # (H, W-1)
    my = m[1:, :] & m[:-1, :]  # (H-1, W)

    tvx = (dx.abs() * mx[None]).sum() / mx.sum()
    tvy = (dy.abs() * my[None]).sum() / my.sum()
    return tvx + tvy


def f_rest_centroids_codebook_tv_loss(images: SogXtQuantizedImages, *, value_scale: float = 63.0) -> torch.Tensor:
    from ..utils.tiling import untile_feature_grid_canonical

    centroids = images.f_rest_centroids.to(torch.float32) / float(value_scale)  # (3*S, 5*S, 3)
    untiled = untile_feature_grid_canonical(centroids, tile_rows=3, tile_cols=5)  # (S, S, 3, 15)
    S = int(untiled.shape[0])
    x = untiled.reshape(S, S, 45).permute(2, 0, 1).contiguous()  # (45, S, S)
    full = torch.full((S, S), 255, dtype=torch.uint8, device=x.device)
    return masked_tv_l1(x, active_mask=full)


@dataclass(frozen=True)
class JpegResidualRateProxyLosses:
    jpeg_rate_proxy: torch.Tensor
    residual_l1: torch.Tensor
    residual_tv: torch.Tensor
    residual_rate_proxy: torch.Tensor


JpegRateProxyKind = Literal["log1p_abs"]


def jpeg_residual_rate_proxy_losses(
    image: torch.Tensor,
    *,
    active_mask: torch.Tensor,
    jpeg_quality: float,
    residual_tv_beta: float,
    jpeg_rate_kind: JpegRateProxyKind = "log1p_abs",
) -> JpegResidualRateProxyLosses:
    """Rate proxy terms for a (lossy) grayscale JPEG + (lossless) residual representation.

    This operates in *batched* mode: each channel is treated as a separate grayscale
    image. This matches our intended "one JPEG per channel" modeling used in training,
    while container export may tile channels for I/O convenience.

    Args:
        image: Tensor shaped (H, W, C) with values in [0,255] (uint8 or float32).
        active_mask: Tensor shaped (H, W) with active pixels > 0.
        jpeg_quality: JPEG quality (1..99-ish).
        residual_tv_beta: Weight for the residual TV term inside `residual_rate_proxy`.
        jpeg_rate_kind: Choice of JPEG rate proxy.
    """
    from ..codecs.jpeg_gray import DEFAULT_LUMA_QUANT_TABLE_8X8, jpeg_gray_decode, jpeg_gray_encode

    x_hw_c = image.to(torch.float32)  # (H, W, C)
    x = x_hw_c.permute(2, 0, 1).contiguous()  # (C, H, W)
    jpeg_q = torch.full((x.shape[0],), float(jpeg_quality), device=x.device, dtype=torch.float32)

    encoded = jpeg_gray_encode(x, jpeg_q, DEFAULT_LUMA_QUANT_TABLE_8X8)
    recon = jpeg_gray_decode(encoded)

    match jpeg_rate_kind:
        case "log1p_abs":
            jpeg_rate_proxy = torch.log1p(encoded.coeffs_q.abs()).mean()

    residual = x - recon
    residual_l1 = residual.abs().mean()
    residual_tv = masked_tv_l1(residual, active_mask=active_mask)
    residual_rate_proxy = residual_l1 + float(residual_tv_beta) * residual_tv
    return JpegResidualRateProxyLosses(
        jpeg_rate_proxy=jpeg_rate_proxy,
        residual_l1=residual_l1,
        residual_tv=residual_tv,
        residual_rate_proxy=residual_rate_proxy,
    )


def quaternion_jpeg_residual_l1_loss(
    images: SogXtQuantizedImages,
    *,
    jpeg_quality: float,
) -> torch.Tensor:
    from ..codecs.jpeg_gray import DEFAULT_LUMA_QUANT_TABLE_8X8, jpeg_gray_roundtrip

    q = images.quaternions.to(torch.float32)  # (H, W, 4) in [0,255]
    x = q.permute(2, 0, 1).contiguous()  # (4, H, W)
    jpeg_q = torch.full((x.shape[0],), float(jpeg_quality), device=x.device, dtype=torch.float32)
    recon = jpeg_gray_roundtrip(x, jpeg_q, DEFAULT_LUMA_QUANT_TABLE_8X8)
    residual = x - recon
    return residual.abs().mean()
