import math

import torch

from ffsplat.compaction.effective_rank import effective_rank, effective_rank_regularization


def test_effective_rank_of_sphere_disk_and_needle() -> None:
    scales = torch.tensor(
        [
            [0.5, 0.5, 0.5],  # sphere: q = (1/3, 1/3, 1/3), entropy log 3
            [0.5, 0.5, 1e-6],  # flat disk: q -> (1/2, 1/2, 0), entropy log 2
            [0.5, 1e-6, 1e-6],  # needle: q -> (1, 0, 0), entropy 0
        ],
        dtype=torch.float64,
    )
    erank = effective_rank(scales)
    assert torch.allclose(erank, torch.tensor([3.0, 2.0, 1.0], dtype=torch.float64), atol=1e-9)


def test_effective_rank_by_hand() -> None:
    # Eigenvalues s^2 = (4, 1, 1), so q = (2/3, 1/6, 1/6).
    q = [2 / 3, 1 / 6, 1 / 6]
    expected = math.exp(-sum(p * math.log(p) for p in q))
    erank = effective_rank(torch.tensor([[2.0, 1.0, 1.0]], dtype=torch.float64))
    assert math.isclose(erank.item(), expected, rel_tol=1e-12)


def test_regularization_penalises_needles_and_the_smallest_scale() -> None:
    sphere = torch.full((1, 3), 0.5, dtype=torch.float64)
    # erank 3: -log(2 + eps) < 0 is clipped, only the smallest scale remains.
    assert math.isclose(effective_rank_regularization(sphere).item(), 0.5)
    assert effective_rank_regularization(sphere, thinning_weight=0.0).item() == 0.0

    needle = torch.tensor([[0.5, 1e-6, 1e-6]], dtype=torch.float64)
    erank = effective_rank(needle).item()
    loss = effective_rank_regularization(needle, thinning_weight=0.0, effective_rank_weight=1.0)
    assert math.isclose(loss.item(), -math.log(erank - 1 + 1e-7), rel_tol=1e-9)
    assert loss.item() > 15  # erank - 1 is far below eps

    # Mean over the Gaussians, not the sum.
    both = torch.cat([sphere, needle])
    assert math.isclose(
        effective_rank_regularization(both).item(),
        (effective_rank_regularization(sphere).item() + effective_rank_regularization(needle).item()) / 2,
        rel_tol=1e-12,
    )
