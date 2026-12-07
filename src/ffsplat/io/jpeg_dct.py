from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

import jpeglib
import numpy as np
import torch
from torch import Tensor


def encode_jpeg_gray_from_quantized_dct(
    coeffs_q: Tensor,
    *,
    qt_u8: Tensor,
    flags: list[str] | None = None,
) -> Tensor:
    """Encode a grayscale JPEG bitstream from quantized DCT coefficients (lossless write).

    This uses libjpeg via `jpeglib` to emit a JPEG file containing the provided
    quantized coefficients and quantization table. Entropy coding + headers are
    handled by libjpeg; no pixel-domain re-encoding occurs.

    Args:
        coeffs_q: Quantized DCT coefficients shaped `(Hb, Wb, 8, 8)` (integer-valued).
        qt_u8: Quantization table shaped `(8, 8)` in `[1,255]`.
        flags: Optional libjpeg compression flags (passed to `write_dct`).

    Returns:
        JPEG file bytes as a 1-D uint8 tensor on CPU.
    """
    coeffs_np = coeffs_q.detach().to("cpu", dtype=torch.int16).contiguous().numpy()
    qt_np = qt_u8.detach().to("cpu", dtype=torch.uint8).contiguous().numpy()

    jpeg = jpeglib.from_dct(coeffs_np, qt=qt_np)
    tmp_path: str | None = None
    try:
        with NamedTemporaryFile(suffix=".jpeg", delete=False) as tmp:
            tmp_path = tmp.name
        jpeg.write_dct(tmp_path, quality=-1, flags=list(flags or []))
        payload = Path(tmp_path).read_bytes()
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)

    return torch.tensor(np.frombuffer(payload, dtype=np.uint8), dtype=torch.uint8)
