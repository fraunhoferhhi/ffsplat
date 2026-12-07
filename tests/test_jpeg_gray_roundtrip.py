from __future__ import annotations

import math

import pytest
import torch
from torch import Tensor

from ffsplat.codecs.jpeg_gray import (
    DEFAULT_LUMA_QUANT_TABLE_8X8,
    JpegGrayRoundtripMode,
    _blockify_8x8,
    _dct_8x8_blocks,
    _dct_matrix,
    _idct_8x8_blocks,
    jpeg_gray_encode,
    jpeg_gray_roundtrip_mode,
    scale_quant_table,
)
from ffsplat.utils.tiling import tile_channels_tensor, untile_channels_tensor


def _slow_dct_8x8_blocks(blocks: Tensor) -> Tensor:
    # blocks: (B, Hb, Wb, 8, 8)
    device = blocks.device
    dtype = blocks.dtype

    idx = torch.arange(8, device=device, dtype=dtype)
    x, y, u, v = torch.meshgrid(idx, idx, idx, idx, indexing="ij")
    basis = torch.cos((2.0 * x + 1.0) * u * (math.pi / 16.0)) * torch.cos((2.0 * y + 1.0) * v * (math.pi / 16.0))

    alpha = torch.ones(8, device=device, dtype=dtype)
    alpha[0] = 1.0 / math.sqrt(2.0)
    scale = (torch.outer(alpha, alpha) * 0.25).view(1, 1, 1, 8, 8)

    b, hb, wb, _, _ = blocks.shape
    flat = blocks.reshape(b * hb * wb, 8, 8)
    out = torch.tensordot(flat, basis, dims=2).reshape(b, hb, wb, 8, 8)
    return out * scale


def test_dct_matches_slow_reference(device: torch.device) -> None:
    x = torch.randn(2, 16, 16, device=device, dtype=torch.float32)
    blocks = _blockify_8x8(x)

    dct_mat = _dct_matrix(device=x.device, dtype=x.dtype)
    fast = _dct_8x8_blocks(blocks, dct_mat=dct_mat)
    slow = _slow_dct_8x8_blocks(blocks)

    assert torch.allclose(fast, slow, atol=1e-4, rtol=1e-4)


def test_idct_inverts_dct(device: torch.device) -> None:
    x = torch.randn(1, 16, 16, device=device, dtype=torch.float32)
    blocks = _blockify_8x8(x)
    dct_mat = _dct_matrix(device=x.device, dtype=x.dtype)

    coeffs = _dct_8x8_blocks(blocks, dct_mat=dct_mat)
    recon = _idct_8x8_blocks(coeffs, dct_mat=dct_mat)

    assert torch.allclose(recon, blocks, atol=1e-4, rtol=1e-4)


def test_qt_scaling_is_integer_and_clipped(device: torch.device) -> None:
    q = torch.tensor([50.0, 10.0], device=device, dtype=torch.float32)
    qt = scale_quant_table(DEFAULT_LUMA_QUANT_TABLE_8X8, q)
    assert qt.shape == (2, 8, 8)
    assert (qt >= 1).all()
    assert (qt <= 255).all()
    assert torch.equal(qt, torch.round(qt))


@pytest.mark.parametrize("mode", ["surrogate", "perfect_match"])
def test_roundtrip_has_finite_gradients(mode: JpegGrayRoundtripMode, device: torch.device) -> None:
    x = torch.randint(0, 256, (1, 16, 16), device=device, dtype=torch.uint8).to(torch.float32)
    x.requires_grad_(True)
    q = torch.tensor([50.0], device=device, dtype=torch.float32, requires_grad=True)

    y = jpeg_gray_roundtrip_mode(x, q, DEFAULT_LUMA_QUANT_TABLE_8X8, mode=mode)
    loss = y.mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()


def test_encode_coeffs_are_integer_valued(device: torch.device) -> None:
    x = torch.randint(0, 256, (3, 16, 16), device=device, dtype=torch.uint8).to(torch.float32)
    q = torch.full((3,), 80.0, device=device, dtype=torch.float32)

    encoded = jpeg_gray_encode(x, q, DEFAULT_LUMA_QUANT_TABLE_8X8)
    assert encoded.coeffs_q.shape[-2:] == (8, 8)
    assert torch.equal(encoded.coeffs_q, torch.round(encoded.coeffs_q))


@pytest.mark.parametrize("mode", ["surrogate", "perfect_match"])
def test_jpeg_roundtrip_tiled_vs_batched_channels_equivalent(mode: JpegGrayRoundtripMode, device: torch.device) -> None:
    h, w, c = 64, 64, 4
    x_hwc = torch.randint(0, 256, (h, w, c), device=device, dtype=torch.uint8).to(torch.float32)
    q = torch.full((c,), 50.0, device=device, dtype=torch.float32)

    # Batched path: (C, H, W)
    x_chw = x_hwc.permute(2, 0, 1).contiguous()
    recon_chw = jpeg_gray_roundtrip_mode(x_chw, q, DEFAULT_LUMA_QUANT_TABLE_8X8, mode=mode)
    recon_hwc_a = recon_chw.permute(1, 2, 0).contiguous()

    # Tiled path: (C*H, W)
    tiled = tile_channels_tensor(x_hwc, channel_dim=2, tile_dim=0, append_channel_dim=False)
    recon_tiled = jpeg_gray_roundtrip_mode(tiled, q[:1], DEFAULT_LUMA_QUANT_TABLE_8X8, mode=mode)[0]
    recon_hwc_b = untile_channels_tensor(
        recon_tiled,
        channels=c,
        channel_dim=2,
        tile_dim=0,
        append_channel_dim=False,
    )

    assert torch.allclose(recon_hwc_a, recon_hwc_b, atol=1e-4, rtol=1e-4)
