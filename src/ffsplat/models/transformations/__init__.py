from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

from ..fields import Field
from .base import (
    Transformation,
    convert_to_dtype,
    minmax,
    standardize,
    write_image,
    write_json,
)
from .cluster import Cluster, CodebookQuantize
from .covariance_symmetry_opt import CovarianceSymmetryOptimize
from .io_ops import ReadFile, WriteFile
from .mask_ops import MakeGridIndices, PadToGridWithMask, PruneActiveMask
from .sort_ops import PLAS, PLASConfig, Sort
from .tensor_ops import (
    AddResidualMod256,
    Combine,
    Flatten,
    Lookup,
    MeansSortBytesSignedlogU16,
    PackF32AsRGBA,
    Permute,
    Reindex,
    Remapping,
    Reparametrize,
    Reshape,
    SimpleQuantize,
    Split,
    SplitBytes,
    TileChannels,
    TileComponentsToMatrix,
    TileFeatureGrid,
    ToDType,
    ToField,
    ToUVGrid,
    UnpackRGBAtoF32,
    UntileChannels,
    UntileComponentsFromMatrix,
    UntileFeatureGrid,
    UVToIndices,
)

if TYPE_CHECKING:
    from ..fields import Operation

__all__ = [
    "PLAS",
    "AddResidualMod256",
    "Cluster",
    "CodebookQuantize",
    "Combine",
    "CovarianceSymmetryOptimize",
    "Flatten",
    "Lookup",
    "MeansSortBytesSignedlogU16",
    "PLASConfig",
    "PackF32AsRGBA",
    "PadToGridWithMask",
    "Permute",
    "PruneActiveMask",
    "ReadFile",
    "Reindex",
    "Remapping",
    "Reparametrize",
    "Reshape",
    "SimpleQuantize",
    "Sort",
    "Split",
    "SplitBytes",
    "TileChannels",
    "TileComponentsToMatrix",
    "TileFeatureGrid",
    "ToDType",
    "ToField",
    "ToUVGrid",
    "Transformation",
    "UVToIndices",
    "UnpackRGBAtoF32",
    "UntileChannels",
    "UntileComponentsFromMatrix",
    "UntileFeatureGrid",
    "WriteFile",
    "apply_transform",
    "convert_to_dtype",
    "get_dynamic_params",
    "minmax",
    "standardize",
    "transformation_map",
    "write_image",
    "write_json",
]

transformation_map = {
    "cluster": Cluster,
    "covariance_symmetry_optimize": CovarianceSymmetryOptimize,
    "split": Split,
    "flatten": Flatten,
    "reshape": Reshape,
    "remapping": Remapping,
    "reparametrize": Reparametrize,
    "to_field": ToField,
    "permute": Permute,
    "to_dtype": ToDType,
    "split_bytes": SplitBytes,
    "reindex": Reindex,
    "sort": Sort,
    "lookup": Lookup,
    "pad_to_grid_with_mask": PadToGridWithMask,
    "make_grid_indices": MakeGridIndices,
    "prune_active_mask": PruneActiveMask,
    "codebook_quantize": CodebookQuantize,
    "tile_channels": TileChannels,
    "untile_channels": UntileChannels,
    "combine": Combine,
    "add_residual_mod256": AddResidualMod256,
    "pack_f32_as_rgba": PackF32AsRGBA,
    "write_file": WriteFile,
    "read_file": ReadFile,
    "simple_quantize": SimpleQuantize,
    "unpack_rgba_to_f32": UnpackRGBAtoF32,
    "means_sort_bytes_signedlog_u16": MeansSortBytesSignedlogU16,
    "tile_components_to_matrix": TileComponentsToMatrix,
    "untile_components_from_matrix": UntileComponentsFromMatrix,
    "tile_feature_grid": TileFeatureGrid,
    "untile_feature_grid": UntileFeatureGrid,
    "to_uv_grid": ToUVGrid,
    "uv_to_indices": UVToIndices,
}


def apply_transform(
    parentOp: Operation,
    verbose: bool,
    decoding_params_hashable: str | None,
    **kwargs: Any,
) -> tuple[dict[str, Field], list[dict[str, Any]]]:
    transformation = transformation_map.get(parentOp.transform_type)
    if transformation is None:
        raise ValueError(f"Unknown transformation: {parentOp.transform_type}")
    elif transformation is WriteFile:
        decoding_ops: list[dict[str, Any]] = []
        if decoding_params_hashable is not None:
            decoding_ops = yaml.load(decoding_params_hashable, Loader=yaml.SafeLoader)["ops"]
        return transformation.apply(
            parentOp.params[parentOp.transform_type],
            parentOp,
            verbose=verbose,
            decoding_ops=decoding_ops,
            **kwargs,
        )
    else:
        return transformation.apply(parentOp.params[parentOp.transform_type], parentOp, verbose=verbose, **kwargs)


def get_dynamic_params(params: dict[str, dict[str, Any]], input_field: list | str) -> list[dict[str, Any]]:
    """Get the dynamic parameters for a given transformation type. This might modify the values in params."""
    transform_type = next(iter(params.keys()))
    transformation = transformation_map.get(transform_type)
    if transformation is None:
        raise ValueError(f"Unknown transformation: {transform_type}")
    elif (
        transformation is Sort
        and params[transform_type]["method"] == "plas"
        and "weights" not in params[transform_type]
    ):
        params[transform_type]["weights"] = dict.fromkeys(input_field, 1.0)

    return transformation.get_dynamic_params(params[transform_type])
