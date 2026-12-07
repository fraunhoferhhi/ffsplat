from __future__ import annotations

from .jpeg_gray import (
    DEFAULT_LUMA_QUANT_TABLE_8X8,
    GrayJpegEncoded,
    JpegGrayRoundtripMode,
    jpeg_gray_decode,
    jpeg_gray_encode,
    jpeg_gray_roundtrip,
    jpeg_gray_roundtrip_mode,
    jpeg_quality_to_scale,
    scale_quant_table,
    scale_quant_table_u8,
)

__all__ = [
    "DEFAULT_LUMA_QUANT_TABLE_8X8",
    "GrayJpegEncoded",
    "JpegGrayRoundtripMode",
    "jpeg_gray_decode",
    "jpeg_gray_encode",
    "jpeg_gray_roundtrip",
    "jpeg_gray_roundtrip_mode",
    "jpeg_quality_to_scale",
    "scale_quant_table",
    "scale_quant_table_u8",
]
