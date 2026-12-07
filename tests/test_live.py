"""live's scene description: which transformations the user changed; the files of a re-encoded scene."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from conftest import random_scene

from ffsplat.cli.format_discovery import discover_output_formats
from ffsplat.cli.live import Runner, SceneData
from ffsplat.coding.scene_encoder import EncodingParams
from ffsplat.models.transformations import get_dynamic_params


def _as_convert_tab_builds_it(output_format: str) -> EncodingParams:
    """The parameters after the Convert tab built its options, which fills in each transformation's defaults."""
    params = EncodingParams.from_template_yaml(output_format)
    for op in params.ops:
        for transform in op["transforms"]:
            get_dynamic_params(transform, op["input_fields"])
    return params


@pytest.mark.parametrize("output_format", discover_output_formats())
def test_unchanged_format_lists_no_customized_transformations(output_format: str) -> None:
    description, _ = Runner._build_description(_as_convert_tab_builds_it(output_format), output_format)
    assert "Customized Transformations" not in description


def test_changed_parameter_is_listed() -> None:
    params = _as_convert_tab_builds_it("SOG-XT")
    cluster = next(t["cluster"] for op in params.ops for t in op["transforms"] if "cluster" in t)
    cluster["max_clusters"] = 1024
    description, _ = Runner._build_description(params, "SOG-XT")
    assert "Customized Transformations" in description
    assert "max_clusters: 1024" in description
    assert "covariance_symmetry_optimize" not in description


def test_reencode_holds_only_the_files_of_the_current_encode(device: torch.device, tmp_path: Path) -> None:
    """Live preview re-encodes into the same scene: after a codec change the file of the old codec is gone."""
    tool = MagicMock(input_gaussians=random_scene(64, sh_degree=0).to(device), verbose=False)
    tool.scenes = [SceneData(id=0, description="", input_format="smurfx")]
    tool._assign_scene_container.side_effect = lambda scene, container, **_: setattr(scene, "container", container)
    runner = Runner(tool)
    for write_file in (
        {"type": "image", "image_codec": "png", "coding_params": {"compression_level": 3}},
        {"type": "image", "image_codec": "jpeg", "coding_params": {"quality": 90}},
    ):
        params = EncodingParams(
            profile="test",
            profile_version="1.0",
            scene={"name": "toy"},
            ops=[{"input_fields": ["sh"], "transforms": [{"write_file": write_file}]}],
        )
        runner._convert(params, tmp_path, None, register_scene=False, existing_scene_id=0)
    container = tool.scenes[0].container
    assert container is not None
    assert container.list() == ["container_meta.yaml", "sh.jpeg"]
