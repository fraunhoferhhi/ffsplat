"""Deterministic k-means (ffsplat.models.kmeans) and byte-identical encodes."""

import pytest
import torch

from ffsplat.coding.scene_encoder import encode_gaussians_to_memory, process_operation
from ffsplat.models.gaussians import Gaussians

pytestmark = pytest.mark.gpu


def _tie_key(n: int) -> tuple[int, int, int]:
    """torchpq's winner among exact ties without its race: last block of 128 centroids, lowest group of 8, last one."""
    return n // 128, -((n % 128) // 8), n % 8


@pytest.mark.parametrize("distance", ["euclidean", "manhattan"])
def test_labels_match_torchpq_distances_argmax_and_tie_rule(distance: str) -> None:
    g = torch.Generator(device="cuda").manual_seed(0)
    data = torch.randn(45, 3000, device="cuda", generator=g)
    data[:, 2900:] = 0.0  # padding rows: they tie exactly among the zero centroids
    c = data[:, torch.randperm(2900, device="cuda", generator=g)[:400]].clone()
    c[:, [3, 131, 250, 385, 390, 399]] = 0.0  # ties across blocks of 128 and across groups of 8
    c[:, [10, 21, 140, 300]] = data[:, [7]]  # point 7 ties among four copies of itself
    from ffsplat.models.kmeans import KMeans  # torchpq needs a CUDA device at import

    km = KMeans(n_clusters=c.shape[1], distance=distance)
    # torchpq's kernel against one centroid at a time: a single block of centroids cannot race
    sims = torch.stack([km.max_sim_cuda(data, c[:, [j]].contiguous(), dim=1, mode="tn")[0] for j in range(c.shape[1])])

    vals, labels = km.get_labels(data, c)

    assert torch.equal(vals, sims.max(0).values)
    assert torch.equal(sims.gather(0, labels[None])[0], vals)
    tied = ((sims == vals).sum(0) > 1).nonzero().flatten().tolist()
    for i in tied:
        assert int(labels[i]) == max((sims[:, i] == vals[i]).nonzero().flatten().tolist(), key=_tie_key)
    assert {int(labels[i]) for i in tied} >= {390, 300}  # not the largest index (399) among the zero ties


@pytest.mark.slow  # 6 s
def test_repeated_sog_xt_encodes_are_byte_identical() -> None:
    torch.manual_seed(0)
    count = 128 * 128
    gaussians = Gaussians.from_tensor_components(
        means=torch.randn((count, 3), device="cuda"),
        quaternions=torch.nn.functional.normalize(torch.randn((count, 4), device="cuda"), dim=-1),
        scales=torch.exp(torch.randn((count, 3), device="cuda") - 4.0),
        opacities=torch.rand((count, 1), device="cuda"),
        sh=torch.randn((count, 16, 3), device="cuda") * 0.1,
    )
    encodes = []
    for _ in range(2):
        process_operation.cache_clear()  # the same scene and seed would hit the operation cache: encode for real
        container = encode_gaussians_to_memory(gaussians, output_format="SOG-XT", verbose=False).container
        encodes.append({name: container.get(name).cpu() for name in container.list()})
    process_operation.cache_clear()  # free the cached GPU tensors
    for other in encodes[1:]:
        assert other.keys() == encodes[0].keys()
        assert all(torch.equal(other[name], encodes[0][name]) for name in other)
