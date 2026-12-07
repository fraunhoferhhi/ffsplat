"""The published Chair scene decodes to pinned values, on CPU and GPU, and the standalone reference decoder
(scripts/decode_sog_xt_reference.py) agrees with ffsplat's decode."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.testing import assert_close

from ffsplat.coding.scene_decoder import decode_gaussians

REFERENCE = Path(__file__).parents[1] / "scripts" / "decode_sog_xt_reference.py"
CHAIR_SOG_XT = Path(__file__).parent / "data" / "SyntheticNeRF-Chair-8k"


# Pinned from ffsplat's own decode; the fixture predates the quaternion code rule
# (codes 0..99, alpha plane 0), so this also pins the decoding of legacy containers. Statistics over all values.
PINNED_MIN_MAX_MEAN = {
    "means": (-0.99662781, 1.0440172, 0.042517865),
    "quaternions": (-0.51694506, 1.0, 0.2386041),
    "scales": (9.8675503e-07, 0.54500347, 0.011860844),
    "opacities": (0.0027069305, 0.99999893, 0.64835422),
    "sh": (-3.487679, 9.0755997, 0.02509773),
}
PINNED_ROW_4321 = {  # first six values of splat 4321 (for sh: DC and the first SH-rest coefficient)
    "means": [-0.01230646, 0.416347, -0.1332251],
    "quaternions": [1.0, -0.1231914, 0.01455435, 0.02801803],
    "scales": [0.05188731, 0.02088279, 0.0001251425],
    "opacities": [0.4047615],
    "sh": [-1.108758, -0.6253879, -1.181081, 0.1489369, 0.09933269, 0.1064565],
}


def test_published_scene_decodes_to_pinned_values() -> None:
    decoded = decode_gaussians(CHAIR_SOG_XT, "SOG-XT", verbose=False)
    assert decoded.num_gaussians == 8000
    for name, values in decoded.to_tensor_components().items():
        flat = values.cpu().double().reshape(8000, -1)
        stats = torch.stack([flat.min(), flat.max(), flat.mean()])
        assert_close(
            stats, torch.tensor(PINNED_MIN_MAX_MEAN[name], dtype=torch.float64), rtol=1e-5, atol=1e-8, msg=name
        )
        row = torch.tensor(PINNED_ROW_4321[name], dtype=torch.float64)
        assert_close(flat[4321, : len(row)], row, rtol=1e-5, atol=1e-7, msg=name)


def _reference_decoder():
    spec = importlib.util.spec_from_file_location("decode_sog_xt_reference", REFERENCE)
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference


def test_reference_decoder_matches_ffsplat_on_chair() -> None:
    reference = _reference_decoder()
    columns = dict(reference.decode_container_to_columns(CHAIR_SOG_XT))
    decoded = decode_gaussians(CHAIR_SOG_XT, "SOG-XT", verbose=False)

    def col(*names: str) -> torch.Tensor:
        return torch.from_numpy(np.stack([columns[name] for name in names], axis=1).astype(np.float32))

    count = len(columns["x"])
    f_rest = col(*[f"f_rest_{i}" for i in range(45)]).reshape(count, 3, 15).transpose(1, 2)
    expected = {  # the ply stores log scales and logit opacities; compare the activated values ffsplat holds
        "means": col("x", "y", "z"),
        "scales": col("scale_0", "scale_1", "scale_2").exp(),
        "opacities": torch.sigmoid(col("opacity")),
        "quaternions": col("rot_0", "rot_1", "rot_2", "rot_3"),
        "sh": torch.cat([col("f_dc_0", "f_dc_1", "f_dc_2")[:, None, :], f_rest], dim=1),
    }
    # Both decode the same integer codes with the same float32 formula; numpy and torch differ only in rounding
    # (operation order, exp/log and sigmoid/logit round trips of the ply representation): measured at most 1.2e-7,
    # one ULP of values near 1. 1e-6 leaves a margin of 8 ULPs and is far below one quantisation step (1/255 of a range).
    for name, values in expected.items():
        assert_close(values, getattr(decoded, name).data.cpu().float(), rtol=1e-6, atol=1e-6, msg=name)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [("version", 3, "SOG-XT file from before the release"), ("format", "sog", "format 'sog', version 1")],
)
def test_meta_json_of_another_format_or_version_is_rejected(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    """PlayCanvas SOG has its own version 3; SOG-XT readers accept only "format": "sog-xt" with "version": 1."""
    scene = tmp_path / "scene"
    shutil.copytree(CHAIR_SOG_XT, scene)
    meta = json.loads((scene / "meta.json").read_text())
    (scene / "meta.json").write_text(json.dumps({**meta, key: value}))

    with pytest.raises(ValueError, match=message):
        decode_gaussians(scene, "SOG-XT", verbose=False)
    with pytest.raises(ValueError, match=message):
        _reference_decoder().decode_container_to_columns(scene)
