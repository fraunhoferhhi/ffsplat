"""Every bundled format, as shipped, round-trips the Chair fixture within error bounds and a size budget.

The lossy formats sort the Gaussians, so decoded Gaussians are matched to the input by nearest mean. Quaternions and
scales are compared through the covariance they build (covariance symmetry permutes the axes). Bounds and budgets
are measured values with a margin, see LOSSY.
"""

import importlib.util
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image
from torch.testing import assert_close

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import encode_gaussians_to_path
from ffsplat.models.covariance import covariance_from_quat_scales_wxyz
from ffsplat.models.gaussians import Gaussians

EXACT = {"3DGS-INRIA.ply": 16, "3DGS-INRIA-nosh.ply": 1}  # SH coefficients kept; SOG-lossless: test_scene_encoder.py

# Bounds: about twice the measured errors (the fixture is itself a decoded SOG-XT scene, so means and SH DC re-encode
# almost exactly), 1.3 times for the SH rest error (half the SH labels decoded to a neighbouring centroid doubles it)
# and 1.1 times the measured size. Measured on Chair at the commit that added this test (RTX 4090):
# format                     N     bytes    max|Δmean| max|Δopac|  cov p99  max|ΔDC|  mean|ΔSH rest|
# SOG-XT                     8000  126,870  1.3e-5     7.2e-3      0.053    0        0.032
# SOG-XT-container-meta-yaml 8000  130,066  1.3e-5     7.2e-3      0.053    0        0.032
# SOG-XT-codebook-ablation   8000  135,110  1.3e-5     7.2e-3      0.051    0        0.032
# SOG-web-png                7921  150,480  0          7.8e-3      0.047    0        0.011
# SOG-codebook               7921  179,431  2.2e-5     7.8e-3      0.047    9.5e-7   0.0057
# SOG-codebook-align         7921  224,500  2.2e-5     7.8e-3      0.047    9.5e-7   0.0014
# SOG-codebook-hq            7921  293,005  1.2e-7     7.8e-3      0.006    9.5e-7   0.0014
# SOG-grid-png               8000  149,214  0          7.2e-3      0.051    0        0.0089
# SOG-grid-covsym (no AVIF)  8000  136,063  0          7.2e-3      0.051    0        0.0089
# format: Gaussians kept, max bytes, max |Δmean|, max |Δopacity|, covariance relative error p99, mean |ΔSH rest|
LOSSY = {
    "SOG-XT": (8000, 140_000, 3e-5, 0.015, 0.11, 0.041),
    "SOG-XT-container-meta-yaml": (8000, 143_000, 3e-5, 0.015, 0.11, 0.041),
    "SOG-XT-codebook-ablation": (8000, 149_000, 3e-5, 0.015, 0.11, 0.041),
    "SOG-web-png": (7921, 166_000, 1e-6, 0.016, 0.10, 0.015),
    "SOG-codebook": (7921, 198_000, 5e-5, 0.016, 0.10, 0.0074),
    "SOG-codebook-align": (7921, 247_000, 5e-5, 0.016, 0.10, 0.0019),
    "SOG-codebook-hq": (7921, 323_000, 3e-7, 0.016, 0.013, 0.0019),
    "SOG-grid-png": (8000, 165_000, 1e-6, 0.015, 0.11, 0.012),
    "SOG-grid-covsym": (8000, 150_000, 1e-6, 0.015, 0.11, 0.012),
}
SLOW = {"SOG-grid-png", "SOG-grid-covsym"}  # oxipng with zopfli in a process pool: 8 s and more each

HEIF = importlib.util.find_spec("pillow_heif") is not None


def _round_trip(scene: Gaussians, output_format: str, tmp_path: Path) -> tuple[Gaussians, Path]:
    out = tmp_path / "out"
    encode_gaussians_to_path(scene, destination=out, output_format=output_format, verbose=False)
    path = out / "point_cloud.ply" if output_format.endswith(".ply") else out
    return decode_gaussians(path), path


@pytest.mark.parametrize("output_format", list(EXACT))
def test_ply_formats_round_trip_in_order(chair: Gaussians, output_format: str, tmp_path: Path) -> None:
    decoded, _ = _round_trip(chair, output_format, tmp_path)
    expected = chair.to_tensor_components()
    expected["sh"] = expected["sh"][:, : EXACT[output_format]]
    for name, values in expected.items():
        # the ply stores logit opacities: the sigmoid round trip is exact up to one float32 rounding
        assert_close(decoded.to_tensor_components()[name].cpu(), values.cpu(), rtol=0, atol=1e-6, msg=name)


def _covariance(gaussians: Gaussians) -> torch.Tensor:
    return covariance_from_quat_scales_wxyz(gaussians.quaternions.data, gaussians.scales.data, apply_log=False)


@pytest.mark.gpu
@pytest.mark.parametrize("output_format", [pytest.param(f, marks=pytest.mark.slow) if f in SLOW else f for f in LOSSY])
def test_lossy_formats_round_trip_within_bounds(chair: Gaussians, output_format: str, tmp_path: Path) -> None:
    if output_format == "SOG-grid-covsym" and not HEIF:
        pytest.skip("SOG-grid-covsym writes AVIF candidates: needs the optional extra heif")
    count, max_bytes, max_mean_error, max_opacity_error, max_cov_p99, max_sh_rest_error = LOSSY[output_format]
    scene = chair.to("cuda")
    decoded, path = _round_trip(scene, output_format, tmp_path)
    decoded = decoded.to("cuda")

    assert decoded.num_gaussians == count
    size = path.stat().st_size if path.is_file() else sum(p.stat().st_size for p in path.iterdir())
    assert size <= max_bytes
    nearest = torch.cdist(decoded.means.data, scene.means.data).argmin(dim=1)
    assert nearest.unique().numel() == count  # matching by mean is unambiguous on this scene

    def error(name: str) -> torch.Tensor:
        return (getattr(decoded, name).data - getattr(scene, name).data[nearest]).abs()

    assert error("means").max() <= max_mean_error
    assert error("opacities").max() <= max_opacity_error
    cov_in, cov_out = _covariance(scene)[nearest], _covariance(decoded)
    relative = torch.linalg.matrix_norm(cov_out - cov_in) / torch.linalg.matrix_norm(cov_in)
    assert relative.quantile(0.99) <= max_cov_p99
    sh_error = error("sh")
    assert sh_error[:, 0].max() <= 1e-5
    assert sh_error[:, 1:].mean() <= max_sh_rest_error

    if output_format == "SOG-XT":  # WebKit zeroes RGB where alpha is 0: the RGBA quaternion plane uses codes 1..100
        with ZipFile(path) as members:
            codes = np.asarray(Image.open(io.BytesIO(members.read("quaternions.webp"))))
        assert codes.shape[-1] == 4
        assert (codes.min(), codes.max()) == (1, 100)
