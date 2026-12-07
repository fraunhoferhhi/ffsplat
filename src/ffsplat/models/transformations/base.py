import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import torch
from PIL import Image
from torch import Tensor

from ...io.images import register_avif
from ..fields import Field

if TYPE_CHECKING:
    from ..fields import Operation


def convert_to_dtype(field_data: Tensor, dtype_str: str) -> Tensor:
    match dtype_str:
        case "uint8":
            if field_data.min() < 0 or field_data.max() > 255:
                raise ValueError(
                    f"Field data out of range for uint8 conversion: {field_data.min().item()} - {field_data.max().item()}"
                )
            field_data = field_data.to(torch.uint8)
        case "uint16":
            if field_data.min() < 0 or field_data.max() > 65535:
                raise ValueError(
                    f"Field data out of range for uint16 conversion: {field_data.min().item()} - {field_data.max().item()}"
                )
            field_data = field_data.to(torch.uint16)
        case "int32":
            if field_data.min() < -2147483648 or field_data.max() > 2147483647:
                raise ValueError(
                    f"Field data out of range for int32 conversion: {field_data.min().item()} - {field_data.max().item()}"
                )
            field_data = field_data.to(torch.int32)
        case "int64":
            field_data = field_data.to(torch.int64)
        case "uint32":
            if field_data.min() < 0 or field_data.max() > 4294967295:
                raise ValueError(
                    f"Field data out of range for uint32 conversion: {field_data.min().item()} - {field_data.max().item()}"
                )
            field_data = field_data.to(torch.uint32)
        case "float32":
            field_data = field_data.to(torch.float32)
        case "float64":
            field_data = field_data.to(torch.float64)
        case _:
            raise ValueError(f"Unsupported dtype for quantization: {dtype_str}")

    return field_data


def write_image(output_file_path: Path, field_data: Tensor, file_type: str, coding_params: dict[str, Any]) -> None:
    match file_type:
        case "png":
            if field_data.ndim == 3:
                # convert RGBA to BGRA for OpenCV, otherwise convert RGB to BGR
                field_data = field_data[:, :, [2, 1, 0, 3]] if field_data.shape[2] == 4 else field_data.flip(-1)
            cv2.imwrite(
                str(output_file_path),
                field_data.cpu().numpy(),
                [cv2.IMWRITE_PNG_COMPRESSION, coding_params.get("compression_level", 3)],
            )
        case "jpeg":
            # if field_data.ndim == 2 or field_data.shape[2] == 1:
            if True:
                # fallback to OpenCV: torchvision only supports 3-channel images for JPEG
                if field_data.ndim == 3:
                    field_data = field_data.flip(-1)  # convert RGB to BGR for OpenCV

                cv2.imwrite(
                    str(output_file_path),
                    field_data.cpu().numpy(),
                    [cv2.IMWRITE_JPEG_QUALITY, coding_params.get("quality", 100)],
                )
            # there's random encoding failures with torchvision for some images
            # even with 3-channel images @ torchvision 0.24
            # else:
            #     jpeg_bytes = torchvision.io.encode_jpeg(
            #         field_data.permute(2, 0, 1),
            #         quality=coding_params.get("quality", 100),
            #     )
            #     torchvision.io.write_file(str(output_file_path), jpeg_bytes.cpu())
        case "avif":
            register_avif()
            Image.fromarray(field_data.cpu().numpy()).save(
                output_file_path,
                format="AVIF",
                quality=coding_params.get("quality", -1),
                chroma=coding_params.get("chroma", 444),
                matrix_coefficients=coding_params.get("matrix_coefficients", 0),
            )
        case "webp":
            Image.fromarray(field_data.cpu().numpy()).save(
                output_file_path,
                format="WEBP",
                quality=coding_params.get("quality", 100),
                lossless=coding_params.get("lossless", True),
                method=coding_params.get("method", 6),
                exact=coding_params.get("exact", True),
            )
        case _:
            raise ValueError(f"Unsupported file type: {file_type}")


def write_json(output_file_path: Path, data: dict[str, Any]) -> None:
    """Write a dictionary to a JSON file."""

    with open(output_file_path, "w") as f:
        json.dump(data, f, indent=2)


def standardize(tensor: Tensor) -> Tensor:
    """Standardize a tensor by removing the mean and scaling to unit variance."""
    tensor = tensor - tensor.mean()
    std = tensor.std(correction=0)
    if std > 0:
        tensor = tensor / std
    return tensor


def minmax(tensor: Tensor) -> Tensor:
    """Scale a tensor to the range [0, 1]."""
    tensor = tensor - tensor.min()
    if tensor.max() - tensor.min() > 0:
        tensor = tensor / (tensor.max() - tensor.min())
    return tensor


class Transformation(ABC):
    @staticmethod
    @abstractmethod
    def apply(
        params: dict[str, Any], parentOp: "Operation", verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        """Apply the transformation to the input fields. returns new/updated fields and decoding updates.
        Transformations that are only available for decoding do return empty decoding updates"""
        pass

    @staticmethod
    def emit_stats(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        """Return optional statistics for reporting."""
        return None

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""
        return []

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        """Return a concise one-liner describing what this transform does."""
        return None

    @staticmethod
    def pseudocode(params: dict[str, Any]) -> str | None:
        """Return optional short pseudo-code for complex transforms."""
        return None
