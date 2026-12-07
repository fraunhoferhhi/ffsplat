from __future__ import annotations

import torch

from ffsplat.utils.tiling import tile_channels_tensor, untile_channels_tensor


def test_tile_untile_channels_roundtrip_hwc_vertical(device: torch.device) -> None:
    x = torch.randn(32, 48, 4, device=device)
    tiled = tile_channels_tensor(x, channel_dim=2, tile_dim=0, append_channel_dim=False)
    restored = untile_channels_tensor(tiled, channels=4, channel_dim=2, tile_dim=0, append_channel_dim=False)
    assert torch.equal(restored, x)


def test_tile_untile_channels_roundtrip_hwc_horizontal(device: torch.device) -> None:
    x = torch.randn(16, 20, 3, device=device)
    tiled = tile_channels_tensor(x, channel_dim=2, tile_dim=1, append_channel_dim=True)
    restored = untile_channels_tensor(tiled, channels=3, channel_dim=2, tile_dim=1, append_channel_dim=True)
    assert torch.equal(restored, x)
