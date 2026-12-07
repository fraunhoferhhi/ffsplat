from __future__ import annotations

import torch
from torch import Tensor


def tile_channels_tensor(
    tensor: Tensor,
    *,
    channel_dim: int,
    tile_dim: int,
    append_channel_dim: bool = True,
) -> Tensor:
    """Tile channels by concatenating each channel slice along `tile_dim`.

    This mirrors the behavior of the `tile_channels` transformation, but operates
    on raw tensors (no Field/Operation plumbing).

    Args:
        tensor: Input tensor.
        channel_dim: Dimension containing channels (must be resolved to a non-negative index).
        tile_dim: Dimension along which channels are concatenated (must be resolved to a non-negative index).
        append_channel_dim: If true, append a trailing singleton channel dimension.
    """
    num_channels = int(tensor.shape[channel_dim])
    if num_channels == 1:
        tiled = tensor
    else:
        pieces = torch.unbind(tensor, dim=channel_dim)
        cat_dim = tile_dim if tile_dim < channel_dim else tile_dim - 1
        tiled = torch.cat(pieces, dim=cat_dim)
    if append_channel_dim:
        tiled = tiled.unsqueeze(-1)
    return tiled


def untile_channels_tensor(
    tensor: Tensor,
    *,
    channels: int,
    channel_dim: int,
    tile_dim: int,
    append_channel_dim: bool = True,
) -> Tensor:
    """Inverse of :func:`tile_channels_tensor`.

    Args:
        tensor: Tiled tensor.
        channels: Number of channels to restore.
        channel_dim: Dimension to insert channels at (must be resolved to a non-negative index in the output rank).
        tile_dim: Dimension that was used for concatenation (must be resolved to a non-negative index).
        append_channel_dim: If true, expects and removes a trailing singleton channel dimension.
    """
    if append_channel_dim:
        tensor = tensor.squeeze(-1)

    cat_dim = tile_dim if tile_dim < channel_dim else tile_dim - 1
    chunks = torch.chunk(tensor, channels, dim=cat_dim)
    return torch.stack(chunks, dim=channel_dim)


def tile_feature_grid_canonical(tensor: Tensor, *, tile_rows: int, tile_cols: int) -> Tensor:
    """Tile a canonical feature grid into a bigger spatial grid.

    Input is expected to be in canonical layout `(H, W, C, F)` where `F = tile_rows * tile_cols`.
    Output is `(tile_rows * H, tile_cols * W, C)`.
    """
    height, width, channels, features = tensor.shape
    if features == 1:
        return tensor[..., 0]
    permuted = tensor.reshape(height, width, channels, tile_rows, tile_cols)
    permuted = permuted.permute(3, 0, 4, 1, 2)
    return permuted.reshape(tile_rows * height, tile_cols * width, channels)


def untile_feature_grid_canonical(tensor: Tensor, *, tile_rows: int, tile_cols: int) -> Tensor:
    """Inverse of :func:`tile_feature_grid_canonical`.

    Input is expected to be `(tile_rows * H, tile_cols * W, C)`.
    Output is canonical `(H, W, C, tile_rows * tile_cols)`.
    """
    total_height, total_width, channels = tensor.shape
    height = total_height // tile_rows
    width = total_width // tile_cols
    permuted = tensor.reshape(tile_rows, height, tile_cols, width, channels)
    permuted = permuted.permute(1, 3, 4, 0, 2)
    return permuted.reshape(height, width, channels, tile_rows * tile_cols)
