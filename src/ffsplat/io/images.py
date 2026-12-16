from __future__ import annotations

import functools
import io
import sys
import warnings
from typing import Any, Literal

import numpy as np
import torch
import torchvision.io
from PIL import Image

from ..utils.device import default_device

CodecName = Literal["png", "jpeg", "avif", "webp", "jxl"]

Image.init()


@functools.cache
def register_avif() -> None:
    """Register pillow-heif's AVIF plugin with Pillow; call before reading or writing AVIF.

    pillow-heif is the optional extra `heif` because its binary wheels bundle GPL-licensed codecs (x265).
    """
    try:
        from pillow_heif import register_avif_opener
    except ImportError as e:
        if sys.version_info >= (3, 14):
            raise ImportError(
                "AVIF images need pillow-heif, which has no build for Python 3.14: install with Python 3.13, e.g. "
                "uv sync --python 3.13 --locked --extra cu13 --extra heif"
            ) from e
        raise ImportError(
            "AVIF images need the optional extra heif: add --extra heif to your uv sync command, e.g. "
            "uv sync --locked --extra cu13 --extra heif"
        ) from e
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The AVIF support in this library is marked as deprecated.*",
            category=DeprecationWarning,
        )
        register_avif_opener()


def _ensure_uint8_vector(data: torch.Tensor) -> torch.Tensor:
    if data.dtype is not torch.uint8:
        raise TypeError(f"Expected torch.uint8 bytes, received {data.dtype}")
    if data.dim() != 1:
        raise ValueError(f"Encoded bytes must be 1-D, received shape {tuple(data.shape)}")
    if data.device.type != "cpu":
        data = data.to("cpu")
    if not data.is_contiguous():
        data = data.contiguous()
    return data


def _tensor_from_pil(image: Image.Image) -> torch.Tensor:
    array = np.array(image)
    tensor = torch.from_numpy(array)
    return tensor.to(torch.uint8)


def decode_image_bytes(data: torch.Tensor, codec: CodecName) -> torch.Tensor:
    buffer = _ensure_uint8_vector(data)
    match codec:
        case "png" | "jpeg":
            decoded = torchvision.io.decode_image(buffer)  # (C, H, W)
            tensor = decoded.permute(1, 2, 0)
            if tensor.shape[-1] == 1:
                tensor = tensor.squeeze(-1)
            result = tensor.to(torch.uint8)
        case "avif" | "webp":
            if codec == "avif":
                register_avif()
            with Image.open(io.BytesIO(buffer.numpy().tobytes())) as img:
                result = _tensor_from_pil(img)
        case "jxl":
            import imagecodecs

            array = imagecodecs.jpegxl_decode(buffer.numpy().tobytes())
            tensor = torch.from_numpy(array).to(torch.uint8)
            if tensor.ndim == 3 and tensor.shape[-1] == 1:
                tensor = tensor.squeeze(-1)
            result = tensor
        case _:
            raise ValueError(f"Unsupported image codec: {codec}")
    return result.to(default_device())


def encode_image_bytes(image: torch.Tensor, codec: CodecName, **params: Any) -> torch.Tensor:
    if image.dtype is not torch.uint8:
        raise TypeError(f"Expected torch.uint8 image data, received {image.dtype}")
    if image.ndim not in (2, 3):
        raise ValueError(f"Images must be rank-2 or rank-3 tensors, received shape {tuple(image.shape)}")

    cpu = image.detach().to("cpu")
    if cpu.ndim == 2:
        array = cpu.contiguous().numpy()
    else:
        if cpu.shape[-1] not in (1, 3, 4):
            raise ValueError(f"Unsupported channel count for encoding: {cpu.shape[-1]}")
        array = cpu.contiguous().numpy()

    match codec:
        case "png" | "jpeg" | "webp" | "avif":
            if codec == "avif":
                register_avif()
            img = Image.fromarray(array.squeeze(-1) if array.ndim == 3 and array.shape[-1] == 1 else array)
            buffer = io.BytesIO()
            save_kwargs = dict(params)
            if codec == "jpeg" and array.ndim == 3 and array.shape[-1] == 4:
                raise ValueError("JPEG does not support alpha channel")
            img.save(buffer, format=codec.upper(), **save_kwargs)
            payload = buffer.getvalue()
        case "jxl":
            import imagecodecs

            jxl_array = array.squeeze(-1) if array.ndim == 3 and array.shape[-1] == 1 else array
            payload = imagecodecs.jpegxl_encode(jxl_array, **dict(params))
        case _:
            raise ValueError(f"Unsupported image codec: {codec}")

    return torch.tensor(np.frombuffer(payload, dtype=np.uint8), dtype=torch.uint8)


def encode_jpeg_gray_bytes_with_qtable(
    image: torch.Tensor,
    *,
    qtable_u8: torch.Tensor,
    optimize: bool = False,
) -> torch.Tensor:
    if image.dtype is not torch.uint8:
        raise TypeError(f"Expected torch.uint8 image data, received {image.dtype}")
    if image.ndim != 2:
        raise ValueError(f"Grayscale JPEG expects a rank-2 tensor, received shape {tuple(image.shape)}")
    if qtable_u8.shape != (8, 8):
        raise ValueError(f"Expected an (8,8) quant table, received shape {tuple(qtable_u8.shape)}")

    qtable_list = [int(v) for v in qtable_u8.to(torch.int32).reshape(-1).tolist()]

    img = Image.fromarray(image.detach().to("cpu").contiguous().numpy(), mode="L")
    buffer = io.BytesIO()
    img.save(
        buffer,
        format="JPEG",
        qtables=[qtable_list],
        optimize=bool(optimize),
    )
    payload = buffer.getvalue()
    return torch.tensor(np.frombuffer(payload, dtype=np.uint8), dtype=torch.uint8)
