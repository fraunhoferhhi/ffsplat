# The differentiable JPEG surrogates (straight-through rounding with gradient 3(x - round(x))^2, floor shifted by 0.5,
# clipping gradient outside the range) and the IJG quality scaling follow Diff-JPEG: C. Reich, B. Debnath, D. Patel,
# S. Chakradhar, "Differentiable JPEG: The Devil is in the Details", WACV 2024 (https://github.com/necla-ml/Diff-JPEG).
# Independent reimplementation; no code from Diff-JPEG is included.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch.autograd import Function

# Standard JPEG luma quantization table (8x8), as commonly used as a base table.
DEFAULT_LUMA_QUANT_TABLE_8X8: Tensor = torch.tensor(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=torch.float32,
)

_DCT_MAT_CACHE: dict[tuple[str, int | None, torch.dtype], Tensor] = {}


# torch types Function.backward as (ctx, *grad_outputs); fixed-arity overrides are its documented pattern.
class _RoundSTE(Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return torch.round(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor]:  # ty: ignore[invalid-method-override]
        (x,) = ctx.saved_tensors
        grad = 3.0 * (x - torch.round(x)).pow(2) * grad_output
        return (grad,)


class _FloorSTE(Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor) -> Tensor:
        ctx.save_for_backward(x)
        return torch.floor(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor]:  # ty: ignore[invalid-method-override]
        (x,) = ctx.saved_tensors
        x_shifted = x - 0.5
        grad = 3.0 * (x_shifted - torch.round(x_shifted)).pow(2) * grad_output
        return (grad,)


class _ClipSTE(Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, lo: float, hi: float, gamma: float) -> Tensor:
        ctx.save_for_backward(x)
        ctx.lo = float(lo)
        ctx.hi = float(hi)
        ctx.gamma = float(gamma)
        return x.clamp(min=lo, max=hi)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None, None]:  # ty: ignore[invalid-method-override]
        (x,) = ctx.saved_tensors
        inside = (x >= ctx.lo) & (x <= ctx.hi)
        grad = torch.where(inside, torch.ones_like(grad_output), torch.full_like(grad_output, ctx.gamma)) * grad_output
        return grad, None, None, None


def round_ste(x: Tensor) -> Tensor:
    return _RoundSTE.apply(x)


def floor_ste(x: Tensor) -> Tensor:
    return _FloorSTE.apply(x)


def clip_ste(x: Tensor, lo: float, hi: float, *, gamma: float = 1e-3) -> Tensor:
    return _ClipSTE.apply(x, lo, hi, gamma)


def jpeg_quality_to_scale(jpeg_quality: Tensor) -> Tensor:
    """Map JPEG quality in [1,99] to the integer-ish scaling factor used by standard JPEG."""
    q = jpeg_quality
    return floor_ste(torch.where(q < 50.0, 5000.0 / q, 200.0 - 2.0 * q))


def scale_quant_table(qt_base: Tensor, jpeg_quality: Tensor) -> Tensor:
    """Scale + floor + clip the base quant table to an integer-valued [1,255] table (STE-forward)."""
    qt = qt_base.to(device=jpeg_quality.device, dtype=jpeg_quality.dtype)
    scale = jpeg_quality_to_scale(jpeg_quality).view(-1, 1, 1)
    qt_scaled = qt.view(1, 8, 8) * scale
    qt_scaled = floor_ste((qt_scaled + 50.0) / 100.0)
    return clip_ste(qt_scaled, 1.0, 255.0)


def _dct_matrix(*, device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (device.type, device.index, dtype)
    cached = _DCT_MAT_CACHE.get(key)
    if cached is not None:
        return cached

    u = torch.arange(8, device=device, dtype=dtype)[:, None]
    x = torch.arange(8, device=device, dtype=dtype)[None, :]
    alpha = torch.ones((8, 1), device=device, dtype=dtype)
    alpha[0, 0] = 1.0 / math.sqrt(2.0)
    mat = alpha * torch.cos((2.0 * x + 1.0) * u * (math.pi / 16.0))
    _DCT_MAT_CACHE[key] = mat
    return mat


def _blockify_8x8(x: Tensor) -> Tensor:
    # (B, H, W) -> (B, Hb, Wb, 8, 8)
    b, h, w = x.shape
    hb = h // 8
    wb = w // 8
    return x.view(b, hb, 8, wb, 8).permute(0, 1, 3, 2, 4).contiguous()


def _unblockify_8x8(blocks: Tensor) -> Tensor:
    # (B, Hb, Wb, 8, 8) -> (B, H, W)
    b, hb, wb, _, _ = blocks.shape
    return blocks.permute(0, 1, 3, 2, 4).contiguous().view(b, hb * 8, wb * 8)


def _dct_8x8_blocks(blocks: Tensor, *, dct_mat: Tensor) -> Tensor:
    # blocks: (B, Hb, Wb, 8, 8)
    b, hb, wb, _, _ = blocks.shape
    flat = blocks.reshape(-1, 8, 8)
    tmp = torch.matmul(dct_mat, flat)
    out = torch.matmul(tmp, dct_mat.t())
    return (0.25 * out).reshape(b, hb, wb, 8, 8)


def _idct_8x8_blocks(coeffs: Tensor, *, dct_mat: Tensor) -> Tensor:
    # coeffs: (B, Hb, Wb, 8, 8)
    b, hb, wb, _, _ = coeffs.shape
    flat = coeffs.reshape(-1, 8, 8)
    tmp = torch.matmul(dct_mat.t(), flat)
    out = torch.matmul(tmp, dct_mat)
    return (0.25 * out).reshape(b, hb, wb, 8, 8)


@dataclass(frozen=True)
class GrayJpegEncoded:
    coeffs_q: Tensor  # (B, Hb, Wb, 8, 8) float32, integer-valued forward
    qt_scaled: Tensor  # (B, 8, 8) float32, integer-valued forward
    height: int
    width: int


JpegGrayRoundtripMode = Literal["surrogate", "perfect_match"]


def jpeg_gray_encode(
    x: Tensor,
    jpeg_quality: Tensor,
    qt_base: Tensor,
) -> GrayJpegEncoded:
    """Encode grayscale images into quantized 8x8 DCT coefficients (no entropy coding)."""
    if x.ndim == 2:
        x = x[None]
    x_f = x.to(torch.float32)
    b, h, w = x_f.shape

    jpeg_q = jpeg_quality.to(device=x_f.device, dtype=torch.float32)
    if jpeg_q.ndim == 0:
        jpeg_q = jpeg_q.expand(b)

    qt_scaled = scale_quant_table(qt_base.to(torch.float32), jpeg_q)  # (B, 8, 8)
    dct_mat = _dct_matrix(device=x_f.device, dtype=x_f.dtype)

    blocks = _blockify_8x8(x_f)
    coeffs = _dct_8x8_blocks(blocks - 128.0, dct_mat=dct_mat)
    coeffs_q = round_ste(coeffs / qt_scaled[:, None, None]).to(torch.float32)
    return GrayJpegEncoded(coeffs_q=coeffs_q, qt_scaled=qt_scaled.to(torch.float32), height=int(h), width=int(w))


def jpeg_gray_decode(encoded: GrayJpegEncoded) -> Tensor:
    """Decode quantized 8x8 DCT coefficients back to grayscale images."""
    coeffs = encoded.coeffs_q
    qt_scaled = encoded.qt_scaled.to(device=coeffs.device, dtype=coeffs.dtype)
    dct_mat = _dct_matrix(device=coeffs.device, dtype=coeffs.dtype)

    dequant = coeffs * qt_scaled[:, None, None]
    blocks = _idct_8x8_blocks(dequant, dct_mat=dct_mat) + 128.0
    img = _unblockify_8x8(blocks)
    # JPEG decoding yields integer pixel values; mimic uint8 semantics with STE rounding.
    img = clip_ste(img, 0.0, 255.0)
    return round_ste(img)


def jpeg_gray_roundtrip(x: Tensor, jpeg_quality: Tensor, qt_base: Tensor) -> Tensor:
    """Convenience wrapper: encode + decode grayscale JPEG lossy path.

    This function exists for backwards compatibility. Prefer calling
    :func:`jpeg_gray_roundtrip_mode` directly when you need explicit control
    over the forward-pass reference.
    """
    return jpeg_gray_roundtrip_mode(x, jpeg_quality, qt_base, mode="surrogate")


def _jpeg_gray_decode_perfect_match(encoded: GrayJpegEncoded) -> Tensor:
    """Decode using libjpeg's integer IDCT (via jpeglib + torchvision decode).

    This exists to support a "perfect match" forward pass relative to the JPEG
    file that would be produced from the same quantized DCT coefficients.

    Important properties:
    - Forward is exact w.r.t. libjpeg's decode for the coefficient stream.
    - Backward is undefined (file codec + integer IDCT is non-differentiable).
      The caller should use an STE/surrogate strategy for gradients.
    - This is slow and involves temporary files (jpeglib writes to disk).
      It is intended as an opt-in mode for research, not the default path.
    """

    import torchvision.io

    from ..io.jpeg_dct import encode_jpeg_gray_from_quantized_dct

    coeffs_q = encoded.coeffs_q
    device = coeffs_q.device

    outputs: list[Tensor] = []
    for i in range(int(coeffs_q.shape[0])):
        qt_u8 = encoded.qt_scaled[i].detach().round().clamp(1.0, 255.0).to(torch.uint8)
        jpeg_bytes = encode_jpeg_gray_from_quantized_dct(coeffs_q[i], qt_u8=qt_u8)

        decoded = torchvision.io.decode_image(jpeg_bytes).permute(1, 2, 0)
        if decoded.ndim == 3 and decoded.shape[-1] in (3, 4):
            decoded = decoded[..., 0]
        elif decoded.ndim == 3 and decoded.shape[-1] == 1:
            decoded = decoded.squeeze(-1)
        outputs.append(decoded.to(device=device, dtype=torch.float32))

    return torch.stack(outputs, dim=0)


def jpeg_gray_roundtrip_mode(
    x: Tensor,
    jpeg_quality: Tensor,
    qt_base: Tensor,
    *,
    mode: JpegGrayRoundtripMode = "surrogate",
) -> Tensor:
    """Encode + decode grayscale JPEG lossy path, with selectable forward reference.

    Modes:
    - `surrogate`: Fast, fully-torch forward pass (float DCT/IDCT) with STE-style
      discretizations. This is the default for performance.
    - `perfect_match`: Forward pass matches libjpeg's decode output for the same
      quantized DCT coefficients and quantization table. Backprop uses the
      `surrogate` gradients via an STE-style "detach swap":

        y = y_perfect.detach() + (y_surrogate - y_surrogate.detach())

      This gives "perfect" forward parity while keeping gradients stable.
    """

    encoded = jpeg_gray_encode(x, jpeg_quality, qt_base)
    if mode == "surrogate":
        return jpeg_gray_decode(encoded)

    perfect = _jpeg_gray_decode_perfect_match(encoded)
    surrogate = jpeg_gray_decode(encoded)
    return perfect.detach() + (surrogate - surrogate.detach())


def scale_quant_table_u8(qt_base: Tensor, *, jpeg_quality: int) -> Tensor:
    """Scale a base quant table using standard JPEG integer arithmetic.

    Returns a uint8 (8,8) table with values in [1,255].
    """
    q = int(jpeg_quality)
    scale = 5000 // q if q < 50 else 200 - 2 * q
    qt_i32 = qt_base.to(torch.int32)
    scaled = (qt_i32 * scale + 50) // 100
    return scaled.clamp(1, 255).to(torch.uint8)
