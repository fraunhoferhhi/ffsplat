"""Unit tests for helper functions and transformations in ``ffsplat.models.transformations``."""

from __future__ import annotations

import math

import pytest
import torch

from ffsplat.models.fields import Field
from ffsplat.models.operations import Operation
from ffsplat.models.transformations import (
    PLAS,
    AddResidualMod256,
    CodebookQuantize,
    Combine,
    Lookup,
    PackF32AsRGBA,
    PadToGridWithMask,
    PLASConfig,
    PruneActiveMask,
    Reindex,
    TileComponentsToMatrix,
    TileFeatureGrid,
    ToDType,
    UnpackRGBAtoF32,
    UntileComponentsFromMatrix,
    UntileFeatureGrid,
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_add_residual_mod256_reconstructs_uint8() -> None:
    orig = torch.randint(0, 256, (7, 9, 4), dtype=torch.uint8)
    base = torch.randint(0, 256, orig.shape, dtype=torch.uint8)
    residual_s16 = orig.to(torch.int16) - base.to(torch.int16)
    residual_u8 = torch.remainder(residual_s16 + 128, 256).to(torch.uint8)

    base_field = Field.from_tensor(base, field_name="base")
    residual_field = Field.from_tensor(residual_u8, field_name="residual")
    op = Operation({"base": base_field, "residual": residual_field}, {"add_residual_mod256": {"to_field": "out"}})
    outputs, _ = AddResidualMod256.apply(op.params["add_residual_mod256"], op)

    assert torch.equal(outputs["out"].data, orig)


def test_pack_unpack_rgba_round_trip() -> None:
    """Packing and unpacking float32 tensors should round-trip bit-perfectly."""

    data = torch.linspace(0.0, 1.0, steps=3 * 256, dtype=torch.float32).view(3, 256)
    source_field = Field.from_tensor(data, field_name="codebook")

    pack_op = Operation({"codebook": source_field}, {"pack_f32_as_rgba": {}})
    packed_fields, decoding_update = PackF32AsRGBA.apply(
        pack_op.params["pack_f32_as_rgba"],
        pack_op,
    )

    packed_field = packed_fields["codebook"]
    assert packed_field.data.dtype == torch.uint8
    assert packed_field.data.shape == (3, 256, 4)

    assert len(decoding_update) == 1
    decode_entry = decoding_update[0]
    assert decode_entry["input_fields"] == ["codebook"]
    assert decode_entry["transforms"] == [
        {
            "unpack_rgba_to_f32": {
                "layout": "rows_by_component",
                "endianness": "little",
                "mode": "rgba32",
            }
        }
    ]

    unpack_params = decode_entry["transforms"][0]["unpack_rgba_to_f32"]
    unpack_op = Operation({"codebook": packed_field}, {"unpack_rgba_to_f32": unpack_params})
    unpacked_fields, _ = UnpackRGBAtoF32.apply(
        unpack_op.params["unpack_rgba_to_f32"],
        unpack_op,
    )

    restored = unpacked_fields["codebook"].data
    assert restored.dtype == torch.float32
    assert torch.equal(restored, data)


def test_tile_feature_grid_round_trip_with_swapped_feature_channel() -> None:
    """Tilings with swapped feature/channel axes should invert losslessly."""

    height, width = 2, 3
    tile_rows, tile_cols = 4, 4
    channels = 3
    features = tile_rows * tile_cols

    data = torch.arange(height * width * features * channels, dtype=torch.float32)
    data = data.reshape(height, width, features, channels)
    source_field = Field.from_tensor(data, field_name="grid")

    tile_params = {
        "tile_rows": tile_rows,
        "tile_cols": tile_cols,
        "height_dim": 0,
        "width_dim": 1,
        "feature_dim": 2,
        "channels_dim": 3,
    }

    tile_op = Operation({"grid": source_field}, {"tile_feature_grid": dict(tile_params)})
    tiled_fields, decoding_update = TileFeatureGrid.apply(
        tile_op.params["tile_feature_grid"],
        tile_op,
    )

    tiled_field = tiled_fields["grid"]
    assert tiled_field.data.shape == (tile_rows * height, tile_cols * width, channels)

    assert len(decoding_update) == 1
    decode_entry = decoding_update[0]
    assert decode_entry["input_fields"] == ["grid"]
    untile_params = decode_entry["transforms"][0]["untile_feature_grid"]
    assert untile_params["feature_dim"] == tile_params["feature_dim"]

    untile_op = Operation({"grid": tiled_field}, {"untile_feature_grid": untile_params})
    untiled_fields, untile_decoding_update = UntileFeatureGrid.apply(
        untile_op.params["untile_feature_grid"],
        untile_op,
    )

    restored = untiled_fields["grid"].data
    assert restored.shape == data.shape
    assert torch.equal(restored, data)

    assert len(untile_decoding_update) == 1
    re_tile_params = untile_decoding_update[0]["transforms"][0]["tile_feature_grid"]
    assert re_tile_params == tile_params


def test_tile_components_to_matrix_grid_mode_round_trip() -> None:
    data = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    source_field = Field.from_tensor(data, field_name="attr")

    op = Operation({"attr": source_field}, {"tile_components_to_matrix": {"tile_width": "grid"}})
    outputs, decode_updates = TileComponentsToMatrix.apply(
        op.params["tile_components_to_matrix"],
        op,
    )

    tiled = outputs["attr"].data
    assert tiled.shape == (6, 2)

    assert len(decode_updates) == 1
    decode_params = decode_updates[0]["transforms"][0]["untile_components_from_matrix"]
    untile_op = Operation({"attr": outputs["attr"]}, {"untile_components_from_matrix": decode_params})
    untiled_fields, _ = UntileComponentsFromMatrix.apply(
        untile_op.params["untile_components_from_matrix"],
        untile_op,
    )

    restored = untiled_fields["attr"].data
    torch.testing.assert_close(restored, data)


def test_tile_components_to_matrix_preserves_dtype() -> None:
    data = torch.arange(12, dtype=torch.uint8).reshape(4, 3)
    source_field = Field.from_tensor(data, field_name="mask")

    tile_op = Operation({"mask": source_field}, {"tile_components_to_matrix": {}})
    outputs, decode_updates = TileComponentsToMatrix.apply(
        tile_op.params["tile_components_to_matrix"],
        tile_op,
    )

    tiled = outputs["mask"].data
    assert tiled.dtype == torch.uint8

    decode_params = decode_updates[0]["transforms"][0]["untile_components_from_matrix"]
    untile_op = Operation({"mask": outputs["mask"]}, {"untile_components_from_matrix": decode_params})
    untiled_fields, _ = UntileComponentsFromMatrix.apply(
        untile_op.params["untile_components_from_matrix"],
        untile_op,
    )

    restored = untiled_fields["mask"].data
    assert restored.dtype == torch.uint8
    torch.testing.assert_close(restored.to(torch.int32), data.to(torch.int32))


def test_pack_f32_as_rgba_rejects_non_float() -> None:
    """``pack_f32_as_rgba`` should reject tensors that are not float32."""

    data = torch.zeros((2, 256), dtype=torch.float16)
    source_field = Field.from_tensor(data, field_name="codebook")

    pack_op = Operation({"codebook": source_field}, {"pack_f32_as_rgba": {}})

    try:
        PackF32AsRGBA.apply(pack_op.params["pack_f32_as_rgba"], pack_op)
    except ValueError as exc:
        assert "expects float32" in str(exc)
    else:
        raise AssertionError("pack_f32_as_rgba should fail for non-float32 inputs")


def test_prune_active_mask_basic() -> None:
    """Active rows are kept, mask field is dropped."""

    mask = torch.tensor([255, 0, 255, 0], dtype=torch.uint8)
    means = torch.arange(12, dtype=torch.float32).view(4, 3)
    scales = torch.ones((4, 3), dtype=torch.float32)

    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "scales": Field.from_tensor(scales, field_name="scales"),
        "active_mask": Field.from_tensor(mask, field_name="active_mask"),
    }

    op = Operation(fields, {"prune_active_mask": {}})
    outputs, updates = PruneActiveMask.apply(op.params["prune_active_mask"], op)

    assert updates == []
    assert set(outputs) == {"means", "scales"}
    torch.testing.assert_close(outputs["means"].data, means[[0, 2]])
    torch.testing.assert_close(outputs["scales"].data, scales[[0, 2]])


def test_prune_active_mask_explicit_fields() -> None:
    """Explicit target list restricts pruning to listed fields."""

    mask = torch.tensor([0, 255, 255], dtype=torch.uint8)
    means = torch.arange(9, dtype=torch.float32).view(3, 3)
    opacities = torch.linspace(0.0, 1.0, steps=3, dtype=torch.float32).view(3, 1)

    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "opacities": Field.from_tensor(opacities, field_name="opacities"),
        "active_mask": Field.from_tensor(mask.to(torch.int16), field_name="active_mask"),
    }

    op = Operation(fields, {"prune_active_mask": {"fields": ["opacities"]}})
    outputs, _ = PruneActiveMask.apply(op.params["prune_active_mask"], op)

    assert set(outputs) == {"opacities"}
    torch.testing.assert_close(outputs["opacities"].data, opacities[[1, 2]])


def test_prune_active_mask_rejects_invalid_values() -> None:
    mask = torch.tensor([0, 1, 255], dtype=torch.uint8)
    fields = {
        "means": Field.from_tensor(torch.zeros((3, 3), dtype=torch.float32), field_name="means"),
        "active_mask": Field.from_tensor(mask, field_name="active_mask"),
    }

    op = Operation(fields, {"prune_active_mask": {}})

    with pytest.raises(ValueError):
        PruneActiveMask.apply(op.params["prune_active_mask"], op)


def test_prune_active_mask_raises_on_length_mismatch() -> None:
    mask = torch.tensor([255, 0], dtype=torch.uint8)
    fields = {
        "means": Field.from_tensor(torch.zeros((3, 3), dtype=torch.float32), field_name="means"),
        "active_mask": Field.from_tensor(mask, field_name="active_mask"),
    }

    op = Operation(fields, {"prune_active_mask": {}})

    with pytest.raises(ValueError):
        PruneActiveMask.apply(op.params["prune_active_mask"], op)


def test_prune_active_mask_accepts_column_vector() -> None:
    mask = torch.tensor([[255], [0], [255]], dtype=torch.uint8)
    means = torch.tensor(
        [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "active_mask": Field.from_tensor(mask, field_name="active_mask"),
    }

    op = Operation(fields, {"prune_active_mask": {}})
    outputs, _ = PruneActiveMask.apply(op.params["prune_active_mask"], op)

    restored = outputs["means"].data
    assert restored.shape[0] == 2
    torch.testing.assert_close(restored[:, 0], torch.tensor([1.0, 3.0], dtype=torch.float32))


def test_pad_to_grid_with_mask_basic() -> None:
    means = torch.arange(9, dtype=torch.float32).view(3, 3)
    scales = torch.ones((3, 3), dtype=torch.float32)

    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "scales": Field.from_tensor(scales, field_name="scales"),
    }

    op = Operation(fields, {"pad_to_grid_with_mask": {}})
    outputs, decode_updates = PadToGridWithMask.apply(op.params["pad_to_grid_with_mask"], op)

    assert set(outputs) == {"means", "scales", "active_mask"}
    assert outputs["means"].data.shape[0] == 4
    assert outputs["scales"].data.shape[0] == 4
    mask = outputs["active_mask"].data
    assert mask.shape == (4,)
    assert torch.equal(mask[:3], torch.full((3,), 255, dtype=torch.uint8))
    assert torch.equal(mask[3:], torch.zeros((1,), dtype=torch.uint8))

    padded_means = outputs["means"].data
    padded_scales = outputs["scales"].data
    assert torch.allclose(padded_means[3], torch.zeros_like(padded_means[3]))
    assert torch.allclose(padded_scales[3], torch.zeros_like(padded_scales[3]))

    assert len(decode_updates) == 1
    update = decode_updates[0]
    assert update["input_fields"] == ["means", "scales", "active_mask"]
    assert update["transforms"] == [
        {
            "prune_active_mask": {
                "mask_field": "active_mask",
                "fields": ["means", "scales"],
            }
        }
    ]


def test_pad_to_grid_with_mask_alignment() -> None:
    means = torch.zeros((5, 3), dtype=torch.float32)
    op = Operation(
        {"means": Field.from_tensor(means, field_name="means")}, {"pad_to_grid_with_mask": {"align_multiple": 4}}
    )
    outputs, _ = PadToGridWithMask.apply(op.params["pad_to_grid_with_mask"], op)
    assert outputs["means"].data.shape[0] == 16
    assert outputs["active_mask"].data.shape[0] == 16


def test_pad_and_prune_round_trip() -> None:
    means = torch.randn((7, 3), dtype=torch.float32)
    quats = torch.randn((7, 4), dtype=torch.float32)

    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "quaternions": Field.from_tensor(quats, field_name="quaternions"),
    }

    pad_op = Operation(fields, {"pad_to_grid_with_mask": {}})
    padded_fields, decode_updates = PadToGridWithMask.apply(pad_op.params["pad_to_grid_with_mask"], pad_op)

    decode_params = decode_updates[0]["transforms"][0]["prune_active_mask"]
    prune_inputs = {name: padded_fields[name] for name in ("means", "quaternions", "active_mask")}
    prune_op = Operation(prune_inputs, {"prune_active_mask": decode_params})
    pruned_fields, _ = PruneActiveMask.apply(prune_op.params["prune_active_mask"], prune_op)

    torch.testing.assert_close(pruned_fields["means"].data, means)
    torch.testing.assert_close(pruned_fields["quaternions"].data, quats)


def test_pad_to_grid_with_mask_opacity_min_fill() -> None:
    opacities = torch.tensor([[0.5], [0.2], [0.9]], dtype=torch.float32)
    fields = {"opacities": Field.from_tensor(opacities, field_name="opacities")}

    op = Operation(fields, {"pad_to_grid_with_mask": {}})
    outputs, _ = PadToGridWithMask.apply(op.params["pad_to_grid_with_mask"], op)

    padded = outputs["opacities"].data
    assert padded.shape[0] == 4
    assert torch.allclose(padded[-1], torch.tensor([0.2], dtype=torch.float32))


def test_pad_to_grid_with_mask_custom_fill() -> None:
    quats = torch.randn((5, 4), dtype=torch.float32)
    fields = {"quaternions": Field.from_tensor(quats, field_name="quaternions")}

    params = {"pad_to_grid_with_mask": {"pad_fill": {"quaternions": [0.0, 0.0, 0.0, 0.5]}}}
    op = Operation(fields, params)
    outputs, _ = PadToGridWithMask.apply(op.params["pad_to_grid_with_mask"], op)

    padded = outputs["quaternions"].data
    assert padded.shape[0] == 9
    assert torch.allclose(padded[-1], torch.tensor([0.0, 0.0, 0.0, 0.5], dtype=torch.float32))


def test_to_dtype_decode_override_preserves_target_type() -> None:
    data = torch.tensor([[0.0], [1.0]], dtype=torch.float32)
    field = Field.from_tensor(data, field_name="active_mask")

    params = {"to_dtype": {"dtype": "uint8", "round_to_int": True, "decode_dtype": "uint8"}}
    op = Operation({"active_mask": field}, params)
    outputs, decode_updates = ToDType.apply(op.params["to_dtype"], op)

    converted = outputs["active_mask"].data
    assert converted.dtype == torch.uint8
    assert converted.shape == data.shape

    assert decode_updates == [{"input_fields": ["active_mask"], "transforms": [{"to_dtype": {"dtype": "uint8"}}]}]


def test_reindex_with_decode_index_field_emits_inverse_step() -> None:
    data = torch.arange(4, dtype=torch.float32).unsqueeze(-1)
    sorted_idx = torch.tensor([2, 1, 3, 0], dtype=torch.int64)
    fields = {
        "data": Field.from_tensor(data, field_name="data"),
        "sorted": Field.from_tensor(sorted_idx, field_name="sorted"),
    }

    params = {"reindex": {"src_field": "data", "index_field": "sorted", "decode_index_field": "inverse"}}
    op = Operation(fields, params)
    outputs, decode_updates = Reindex.apply(op.params["reindex"], op)

    expected = data.index_select(0, sorted_idx)
    torch.testing.assert_close(outputs["data"].data, expected)

    assert decode_updates == [
        {
            "input_fields": ["data", "inverse"],
            "transforms": [{"reindex": {"src_field": "data", "index_field": "inverse"}}],
        }
    ]


def test_combine_sum() -> None:
    base = torch.tensor([1.0, -2.0, 3.5], dtype=torch.float32)
    delta = torch.tensor([-0.5, 0.25, 0.5], dtype=torch.float32)
    op = Operation(
        {
            "base": Field.from_tensor(base, field_name="base"),
            "delta": Field.from_tensor(delta, field_name="delta"),
        },
        {"combine": {"method": "sum", "to_field": "base"}},
    )

    outputs, decode_updates = Combine.apply(op.params["combine"], op)

    assert "base" in outputs
    result = outputs["base"].data
    assert torch.allclose(result, base + delta)
    assert decode_updates == []


def test_plas_auto_weights_per_channel() -> None:
    means = torch.ones((4, 1), dtype=torch.float32)
    sh = torch.ones((4, 9), dtype=torch.float32)
    fields = {
        "means": Field.from_tensor(means, field_name="means"),
        "sh": Field.from_tensor(sh, field_name="sh"),
    }

    cfg = PLASConfig(
        prune_by=None,
        scaling_fn="none",
        shuffle=False,
        improvement_break=1e-4,
        to_field="sorted_indices",
        weights={"means": 1.0, "sh": 1.0},
        auto_weights="per_channel",
    )

    preprocess = PLAS.plas_preprocess(cfg, fields, verbose=False)
    params_tensor = preprocess["params_tensor"]

    assert params_tensor.shape == (4, 10)
    torch.testing.assert_close(params_tensor[:, 0], torch.ones(4, dtype=torch.float32))
    expected_scale = torch.full((4, 9), 1.0 / math.sqrt(9), dtype=torch.float32)
    torch.testing.assert_close(params_tensor[:, 1:], expected_scale)


@pytest.mark.gpu
def test_codebook_quantize_per_component_round_trip() -> None:
    data = torch.stack(
        [
            torch.linspace(-1.0, 1.0, steps=64, dtype=torch.float32),
            torch.linspace(0.0, 2.0, steps=64, dtype=torch.float32),
        ],
        dim=1,
    ).cuda()
    source_field = Field.from_tensor(data, field_name="attr")

    params = {"K": 4, "component_dim": 1, "quantizer_mode": "lloyd"}
    op = Operation({"attr": source_field}, {"codebook_quantize": params})
    outputs, decode_updates = CodebookQuantize.apply(op.params["codebook_quantize"], op)

    assert "attr" in outputs
    assert "attr_labels" in outputs
    assert "attr_codebook" in outputs
    labels = outputs["attr_labels"].data
    codebook = outputs["attr_codebook"].data

    assert labels.dtype == torch.uint8
    assert labels.shape == data.shape
    assert codebook.shape == (2, 4)
    assert torch.all(codebook[:, :-1] <= codebook[:, 1:])
    assert decode_updates and decode_updates[0]["transforms"][0]["lookup"]["component_dim"] == 1

    lookup_op = Operation(
        {
            "attr_labels": outputs["attr_labels"],
            "attr_codebook": outputs["attr_codebook"],
        },
        {
            "lookup": {
                "labels": "attr_labels",
                "table": "attr_codebook",
                "to_field": "restored",
                "component_dim": 1,
                "codebook_scope": "per_component",
            }
        },
    )

    restored_fields, _ = Lookup.apply(lookup_op.params["lookup"], lookup_op)
    restored = restored_fields["restored"].data
    mse = torch.mean((restored - data) ** 2).item()
    assert mse < 0.05


def test_codebook_quantize_uniform_per_component() -> None:
    data = torch.tensor(
        [
            [0.0, -1.0],
            [0.5, 0.5],
            [1.0, 1.5],
            [1.5, 3.0],
        ],
        dtype=torch.float32,
    )
    source_field = Field.from_tensor(data, field_name="attr")
    params = {"K": 4, "component_dim": 1, "quantizer_mode": "uniform"}
    op = Operation({"attr": source_field}, {"codebook_quantize": params})
    outputs, decode_updates = CodebookQuantize.apply(op.params["codebook_quantize"], op)

    labels = outputs["attr_labels"].data
    codebook = outputs["attr_codebook"].data

    assert labels.dtype == torch.uint8
    assert labels.shape == data.shape
    assert codebook.shape == (2, 4)
    expected_codebook = torch.stack(
        [
            torch.linspace(0.0, 1.5, steps=4),
            torch.linspace(-1.0, 3.0, steps=4),
        ],
        dim=0,
    )
    assert torch.allclose(codebook.cpu(), expected_codebook, atol=1e-6)

    lookup_op = Operation(
        {
            "attr_labels": outputs["attr_labels"],
            "attr_codebook": outputs["attr_codebook"],
        },
        {
            "lookup": {
                "labels": "attr_labels",
                "table": "attr_codebook",
                "to_field": "restored",
                "component_dim": 1,
                "codebook_scope": "per_component",
            }
        },
    )
    restored_fields, _ = Lookup.apply(lookup_op.params["lookup"], lookup_op)
    restored = restored_fields["restored"].data
    assert torch.max(torch.abs(restored - data)).item() <= 0.7
    assert decode_updates and decode_updates[0]["transforms"][0]["lookup"]["codebook_scope"] == "per_component"


def test_codebook_quantize_uniform_shared_scope() -> None:
    data = torch.tensor(
        [
            [1.0, 3.0],
            [2.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=torch.float32,
    )
    source_field = Field.from_tensor(data, field_name="feat")
    params = {
        "K": 5,
        "component_dim": 1,
        "codebook_scope": "shared_across_components",
        "quantizer_mode": "uniform",
    }
    op = Operation({"feat": source_field}, {"codebook_quantize": params})
    outputs, decode_updates = CodebookQuantize.apply(op.params["codebook_quantize"], op)

    labels = outputs["feat_labels"].data
    codebook = outputs["feat_codebook"].data
    assert labels.dtype == torch.uint8
    assert labels.shape == data.shape
    assert codebook.shape == (1, 5)
    expected_codebook = torch.linspace(1.0, 6.0, steps=5).unsqueeze(0)
    assert torch.allclose(codebook.cpu(), expected_codebook, atol=1e-6)
    assert labels.max().item() <= 4

    lookup_op = Operation(
        {
            "feat_labels": outputs["feat_labels"],
            "feat_codebook": outputs["feat_codebook"],
        },
        {
            "lookup": {
                "labels": "feat_labels",
                "table": "feat_codebook",
                "to_field": "restored",
                "component_dim": 1,
                "codebook_scope": "shared_across_components",
            }
        },
    )
    restored_fields, _ = Lookup.apply(lookup_op.params["lookup"], lookup_op)
    restored = restored_fields["restored"].data
    assert torch.max(torch.abs(restored - data)).item() <= 0.75
    assert decode_updates and decode_updates[0]["input_fields"] == ["feat_labels", "feat_codebook"]


def test_codebook_quantize_uniform_handles_constant_input() -> None:
    data = torch.ones((8, 3), dtype=torch.float32)
    source_field = Field.from_tensor(data, field_name="const")
    params = {"K": 4, "component_dim": 1, "quantizer_mode": "uniform"}
    op = Operation({"const": source_field}, {"codebook_quantize": params})
    outputs, _ = CodebookQuantize.apply(op.params["codebook_quantize"], op)

    labels = outputs["const_labels"].data
    codebook = outputs["const_codebook"].data
    assert torch.all(labels == 0)
    assert torch.all(codebook == 1.0)


@pytest.mark.gpu
def test_codebook_quantize_shared_codebook() -> None:
    base = torch.linspace(-0.5, 0.5, steps=96, dtype=torch.float32)
    data = torch.stack((base, 0.3 * base + 0.1), dim=1).cuda()
    source_field = Field.from_tensor(data, field_name="feat")

    params = {
        "K": 6,
        "component_dim": 1,
        "codebook_scope": "shared_across_components",
        "labels_field": "feat_labels",
    }
    op = Operation({"feat": source_field}, {"codebook_quantize": params})
    outputs, decode_updates = CodebookQuantize.apply(op.params["codebook_quantize"], op)

    assert "feat_labels" in outputs
    assert "feat_codebook" in outputs
    labels = outputs["feat_labels"].data
    codebook = outputs["feat_codebook"].data

    assert labels.dtype == torch.uint8
    assert labels.shape == data.shape
    assert codebook.shape == (1, 6)
    assert decode_updates and decode_updates[0]["input_fields"] == ["feat_labels", "feat_codebook"]

    lookup_op = Operation(
        {
            "feat_labels": outputs["feat_labels"],
            "feat_codebook": outputs["feat_codebook"],
        },
        {
            "lookup": {
                "labels": "feat_labels",
                "table": "feat_codebook",
                "to_field": "restored",
                "component_dim": 1,
                "codebook_scope": "shared_across_components",
            }
        },
    )

    restored_fields, _ = Lookup.apply(lookup_op.params["lookup"], lookup_op)
    restored = restored_fields["restored"].data
    mse = torch.mean((restored - data) ** 2).item()
    assert mse < 0.05


@pytest.mark.gpu
def test_codebook_quantize_not_enough_unique_values() -> None:
    data = torch.zeros((32, 2), dtype=torch.float32, device="cuda")
    source_field = Field.from_tensor(data, field_name="attr")
    params = {"K": 4, "component_dim": 1}
    op = Operation({"attr": source_field}, {"codebook_quantize": params})

    with pytest.raises(ValueError) as excinfo:
        CodebookQuantize.apply(op.params["codebook_quantize"], op)

    assert "unique values" in str(excinfo.value)


@pytest.mark.gpu
def test_codebook_quantize_residual_cascade() -> None:
    data = torch.stack(
        [
            torch.linspace(-1.0, 1.0, steps=64, dtype=torch.float32),
            torch.linspace(0.5, 1.5, steps=64, dtype=torch.float32),
        ],
        dim=1,
    ).cuda()
    base_field = Field.from_tensor(data, field_name="means")

    stage0_params = {
        "K": 4,
        "component_dim": 1,
        "emit_residual": True,
        "residual_field": "means_residual",
        "accumulate_to_field": "means",
    }
    stage0_op = Operation({"means": base_field}, {"codebook_quantize": stage0_params})
    stage0_outputs, stage0_decode = CodebookQuantize.apply(stage0_op.params["codebook_quantize"], stage0_op)

    assert "means_residual" in stage0_outputs
    residual_field = stage0_outputs["means_residual"]
    assert residual_field.data.dtype == torch.float32
    assert stage0_decode and len(stage0_decode) == 2
    assert stage0_decode[0]["input_fields"] == ["means", "means_residual"]
    assert stage0_decode[0]["transforms"][0]["combine"]["method"] == "sum"

    stage1_params = {
        "K": 4,
        "component_dim": 1,
    }
    stage1_op = Operation({"means_residual": residual_field}, {"codebook_quantize": stage1_params})
    stage1_outputs, stage1_decode = CodebookQuantize.apply(stage1_op.params["codebook_quantize"], stage1_op)

    assert stage1_decode and stage1_decode[0]["input_fields"] == ["means_residual_labels", "means_residual_codebook"]

    coarse_lookup = Operation(
        {
            "means_labels": stage0_outputs["means_labels"],
            "means_codebook": stage0_outputs["means_codebook"],
        },
        {
            "lookup": {
                "labels": "means_labels",
                "table": "means_codebook",
                "to_field": "coarse",
                "component_dim": 1,
                "codebook_scope": "per_component",
            }
        },
    )
    coarse_fields, _ = Lookup.apply(coarse_lookup.params["lookup"], coarse_lookup)
    coarse = coarse_fields["coarse"].data

    residual_lookup = Operation(
        {
            "means_residual_labels": stage1_outputs["means_residual_labels"],
            "means_residual_codebook": stage1_outputs["means_residual_codebook"],
        },
        {
            "lookup": {
                "labels": "means_residual_labels",
                "table": "means_residual_codebook",
                "to_field": "delta",
                "component_dim": 1,
                "codebook_scope": "per_component",
            }
        },
    )
    residual_fields, _ = Lookup.apply(residual_lookup.params["lookup"], residual_lookup)
    delta = residual_fields["delta"].data

    combine_op = Operation(
        {
            "means": Field.from_tensor(coarse, field_name="means"),
            "means_residual": Field.from_tensor(delta, field_name="means_residual"),
        },
        {"combine": {"method": "sum", "to_field": "means"}},
    )
    combined_fields, _ = Combine.apply(combine_op.params["combine"], combine_op)
    restored = combined_fields["means"].data

    mse = torch.mean((restored - data) ** 2).item()
    assert mse < 0.05
