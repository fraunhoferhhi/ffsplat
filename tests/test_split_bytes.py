import copy
from typing import Any

import torch

from ffsplat.models.fields import Field
from ffsplat.models.operations import Operation
from ffsplat.models.transformations.tensor_ops import Combine, SplitBytes


def _single_field_operation(field: Field, params: dict[str, Any]) -> Operation:
    return Operation(input_fields={"payload": field}, params=params)


def test_split_bytes_to_fields_roundtrip() -> None:
    source = torch.arange(8, dtype=torch.int32)
    field = Field.from_tensor(source, field_name="payload")

    split_params = {"split_bytes": {"num_bytes": 4, "to_fields_with_prefix": "payload_bytes_"}}
    split_op = _single_field_operation(field, split_params)
    new_fields, decoding = SplitBytes.apply(split_params["split_bytes"], split_op)

    expected_names = [f"payload_bytes_{idx}" for idx in range(4)]
    assert set(new_fields.keys()) == set(expected_names)
    for idx in range(4):
        assert new_fields[f"payload_bytes_{idx}"].data.dtype == torch.uint8

    combine_params = {"combine": {"method": "bytes", "to_field": "decoded"}}
    combine_op = Operation({name: new_fields[name] for name in expected_names}, combine_params)
    combined_fields, _ = Combine.apply(combine_params["combine"], combine_op)

    decoded = combined_fields["decoded"].data
    assert torch.equal(decoded, source.to(torch.int32))

    # Ensure decoding metadata matches expected combine call
    assert decoding[0]["transforms"][0]["combine"]["method"] == "bytes"


def test_split_bytes_into_dim_roundtrip() -> None:
    source = torch.arange(16, dtype=torch.int32).reshape(4, 4)
    field = Field.from_tensor(source, field_name="payload")

    split_params = {"split_bytes": {"num_bytes": 4, "into_dim": 2}}
    split_op = _single_field_operation(field, split_params)
    new_fields, decoding = SplitBytes.apply(split_params["split_bytes"], split_op)

    stacked = new_fields["payload"].data
    assert stacked.dtype == torch.uint8
    assert stacked.shape == (4, 4, 4)

    combine_params = copy.deepcopy(decoding[0]["transforms"][0]["combine"])
    combine_op = Operation({"payload": new_fields["payload"]}, {"combine": combine_params})
    combined_fields, _ = Combine.apply(combine_params, combine_op)

    decoded = combined_fields["payload"].data
    assert torch.equal(decoded, source.to(torch.int32))
