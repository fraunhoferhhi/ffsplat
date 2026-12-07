from __future__ import annotations

import pytest
import torch
import torchvision.io

from ffsplat.codecs.jpeg_gray import (
    DEFAULT_LUMA_QUANT_TABLE_8X8,
    JpegGrayRoundtripMode,
    jpeg_gray_encode,
    jpeg_gray_roundtrip_mode,
)
from ffsplat.io.jpeg_dct import encode_jpeg_gray_from_quantized_dct


def _decode_grayscale_jpeg_bytes(jpeg_bytes: torch.Tensor) -> torch.Tensor:
    decoded = torchvision.io.decode_image(jpeg_bytes).permute(1, 2, 0)
    if decoded.ndim == 3 and decoded.shape[-1] in (3, 4):
        decoded = decoded[..., 0]
    elif decoded.ndim == 3 and decoded.shape[-1] == 1:
        decoded = decoded.squeeze(-1)
    return decoded.to(dtype=torch.float32)


def _reference_decode_from_quantized_coeffs(
    x_u8: torch.Tensor,
    *,
    quality: int,
) -> torch.Tensor:
    q = torch.tensor([float(quality)], device=x_u8.device, dtype=torch.float32)
    encoded = jpeg_gray_encode(x_u8.to(torch.float32), q, DEFAULT_LUMA_QUANT_TABLE_8X8)
    qt_u8 = encoded.qt_scaled[0].detach().round().clamp(1.0, 255.0).to(torch.uint8)
    jpeg_bytes = encode_jpeg_gray_from_quantized_dct(encoded.coeffs_q[0], qt_u8=qt_u8)
    return _decode_grayscale_jpeg_bytes(jpeg_bytes).to(x_u8.device)


def _make_inputs(h: int, w: int, device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    xs = torch.linspace(0.0, 255.0, w, device=device, dtype=torch.float32)
    ys = torch.linspace(0.0, 255.0, h, device=device, dtype=torch.float32)
    blocks = torch.randint(0, 256, (h // 8, w // 8), device=device, dtype=torch.uint8)
    return {
        "random": torch.randint(0, 256, (h, w), device=device, dtype=torch.uint8),
        "ramp": torch.round((ys[:, None] + xs[None, :]) * 0.5).clamp(0.0, 255.0).to(torch.uint8),
        "blocky": blocks.repeat_interleave(8, dim=0).repeat_interleave(8, dim=1),
    }


@pytest.mark.parametrize("quality", [50, 90])
@pytest.mark.parametrize("pattern", ["random", "ramp", "blocky"])
@pytest.mark.parametrize("mode", ["surrogate", "perfect_match"])
def test_jpeg_gray_roundtrip_matches_reference_decode(
    quality: int,
    pattern: str,
    mode: JpegGrayRoundtripMode,
    device: torch.device,
) -> None:
    x_u8 = _make_inputs(64, 64, device)[pattern]

    q = torch.tensor([float(quality)], device=device, dtype=torch.float32)
    out = jpeg_gray_roundtrip_mode(x_u8.to(torch.float32), q, DEFAULT_LUMA_QUANT_TABLE_8X8, mode=mode)[0]
    ref = _reference_decode_from_quantized_coeffs(x_u8, quality=quality)

    diff = (out - ref).abs()
    mae = float(diff.mean().item())
    max_abs = float(diff.max().item())

    if mode == "perfect_match":
        assert torch.equal(out, ref), f"perfect_match mode must be exact (quality={quality}, pattern={pattern})"
    else:
        assert mae < 0.2, (
            f"surrogate mismatch too high: {mae} (max_abs={max_abs}, quality={quality}, pattern={pattern})"
        )
        assert max_abs <= 1.0, (
            f"surrogate mismatch must be <= 1 LSB: max_abs={max_abs} (mae={mae}, quality={quality}, pattern={pattern})"
        )
