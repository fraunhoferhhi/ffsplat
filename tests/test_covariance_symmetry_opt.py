import pytest
import torch

from ffsplat.models.covariance import covariance_from_quat_scales_wxyz
from ffsplat.models.covariance_symmetry_opt import (
    covariance_symmetry_basis,
    optimize_covariance_symmetry_grid,
    quat_mul_wxyz,
)
from ffsplat.models.fields import Field
from ffsplat.models.operations import Operation
from ffsplat.models.quaternions import normalize_quat_wxyz
from ffsplat.models.transformations import CovarianceSymmetryOptimize


def test_covsym_basis_preserves_covariance(device: torch.device) -> None:
    torch.manual_seed(0)
    N = 4096
    q = torch.randn(N, 4, device=device, dtype=torch.float32)
    q = normalize_quat_wxyz(q, dim=-1)
    s = torch.exp(torch.randn(N, 3, device=device, dtype=torch.float32))

    cov0 = covariance_from_quat_scales_wxyz(q, s, apply_log=False)

    basis = covariance_symmetry_basis(device=device, dtype=torch.float32)
    for k in range(basis.q_m.shape[0]):
        perm = basis.perm[k]
        qm = basis.q_m[k].view(1, 4).expand(N, 4)
        qk = normalize_quat_wxyz(quat_mul_wxyz(q, qm), dim=-1)
        sk = s.index_select(1, perm)
        covk = covariance_from_quat_scales_wxyz(qk, sk, apply_log=False)
        max_err = (covk - cov0).abs().max().item()
        assert max_err < 2e-3


@pytest.mark.parametrize("driver", ["local", "plas"])
@pytest.mark.parametrize("sign_mode", ["canonical_w", "optimize"])
def test_covsym_step_preserves_covariance(driver: str, sign_mode: str, device: torch.device) -> None:
    """The format step changes how each covariance is written (quaternion and scale order), never the covariance."""
    generator = torch.Generator().manual_seed(0)
    q = normalize_quat_wxyz(torch.randn(32, 32, 4, generator=generator), dim=-1).to(device)
    s = torch.exp(torch.randn(32, 32, 3, generator=generator)).to(device)
    active = torch.full((32, 32), 255, device=device, dtype=torch.uint8)
    fields = {
        name: Field.from_tensor(data, field_name=name)
        for name, data in [("quaternions", q), ("scales", s), ("active_mask", active)]
    }
    params = {"driver": driver, "sign_mode": sign_mode, "max_iters": 2, "round_to_int": False}
    out, _ = CovarianceSymmetryOptimize.apply(params, Operation(fields, {"covariance_symmetry_optimize": params}))

    assert out["covsym_flips_per_iter"].data.sum() > 0  # the step did reorder some Gaussians
    cov_in = covariance_from_quat_scales_wxyz(q, s, apply_log=False)
    cov_out = covariance_from_quat_scales_wxyz(out["quaternions"].data, out["scales"].data, apply_log=False)
    torch.testing.assert_close(cov_out, cov_in, rtol=1e-4, atol=1e-4)


def test_covsym_optimizer_does_not_mutate_inputs(device: torch.device) -> None:
    torch.manual_seed(123)
    H = 24
    W = 24
    q = torch.randn(H, W, 4, device=device, dtype=torch.float32)
    s = torch.exp(torch.randn(H, W, 3, device=device, dtype=torch.float32))
    active = torch.full((H, W), 255, device=device, dtype=torch.uint8)

    q_in = q.clone()
    s_in = s.clone()

    _q2, _s2, stats = optimize_covariance_symmetry_grid(
        q,
        s,
        active,
        max_iters=2,
        sign_mode="optimize",
        verbose=False,
    )
    assert stats.flips_per_iter and stats.flips_per_iter[0] > 0
    assert torch.allclose(q, q_in)
    assert torch.allclose(s, s_in)
