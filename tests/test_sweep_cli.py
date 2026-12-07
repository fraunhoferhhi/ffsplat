from __future__ import annotations

from ffsplat.cli.sweep import _apply_sweep_override
from ffsplat.coding.scene_encoder import EncodingParams


def _make_params_with_write_file_candidates(method: int) -> EncodingParams:
    return EncodingParams(
        profile="test",
        profile_version="0",
        scene={},
        ops=[
            {
                "input_fields": ["f_dc"],
                "transforms": [
                    {
                        "write_file": {
                            "type": "image",
                            "base_path": None,
                            "candidates": [
                                {
                                    "image_codec": "webp",
                                    "coding_params": {"method": method},
                                }
                            ],
                        }
                    }
                ],
            }
        ],
    )


def test_sweep_override_supports_numeric_dotted_list_index() -> None:
    params = _make_params_with_write_file_candidates(method=0)
    _apply_sweep_override(
        params,
        transform="write_file",
        dotted_key="candidates.0.coding_params.method",
        input_fields=None,
        value=3,
    )
    write_file = params.ops[0]["transforms"][0]["write_file"]
    assert write_file["candidates"][0]["coding_params"]["method"] == 3


def test_sweep_override_supports_bracket_list_index() -> None:
    params = _make_params_with_write_file_candidates(method=0)
    _apply_sweep_override(
        params,
        transform="write_file",
        dotted_key="candidates[0].coding_params.method",
        input_fields=None,
        value=5,
    )
    write_file = params.ops[0]["transforms"][0]["write_file"]
    assert write_file["candidates"][0]["coding_params"]["method"] == 5
