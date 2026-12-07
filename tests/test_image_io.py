from __future__ import annotations

import sys

import pytest
import torch

from ffsplat.io import images
from ffsplat.io.images import CodecName, decode_image_bytes, encode_image_bytes
from ffsplat.utils.device import default_device

LOSSLESS: dict[str, dict[str, object]] = {
    "png": {"compress_level": 4},
    "webp": {"lossless": True, "exact": True},  # without exact, libwebp rewrites RGB where alpha is 0
    "jxl": {"lossless": True, "distance": 0.0, "effort": 9, "usecontainer": True, "numthreads": 1},
}


@pytest.mark.parametrize("channels", [1, 3, 4])
@pytest.mark.parametrize("codec", list(LOSSLESS))
def test_lossless_image_codecs_are_exact(codec: CodecName, channels: int) -> None:
    """Planes come back bit-exact, on the decode device; one channel is a 2-D plane (webp stores it as RGB)."""
    shape = (9, 7) if channels == 1 else (9, 7, channels)
    image = torch.randint(0, 256, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(channels))
    image = image.to(default_device())  # the formats hand over planes on the GPU when there is one

    payload = encode_image_bytes(image, codec, **LOSSLESS[codec])
    decoded = decode_image_bytes(payload.to(image.device), codec)

    assert decoded.device == image.device
    if codec == "webp" and channels == 1:
        decoded = decoded[..., 0]
    assert torch.equal(decoded, image)


def test_avif_without_pillow_heif_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pillow_heif", None)  # makes `import pillow_heif` raise ImportError
    images.register_avif.cache_clear()
    with pytest.raises(ImportError, match="--extra heif"):
        images.register_avif()
    images.register_avif.cache_clear()
