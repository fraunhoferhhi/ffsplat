import pytest
import torch

from ffsplat.coding.scene_encoder import (
    EncodingParams,
    encode_gaussians_to_memory,
    process_operation,
)
from ffsplat.models.gaussians import Gaussians


def _scene(seed: int) -> Gaussians:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    count = 32 * 32

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", generator=generator)

    return Gaussians.from_tensor_components(
        means=randn(count, 3),
        quaternions=torch.nn.functional.normalize(randn(count, 4), dim=-1),
        scales=torch.exp(randn(count, 3) - 4.0),
        opacities=torch.sigmoid(randn(count, 1)),
        sh=randn(count, 16, 3) * 0.1,
    )


def _planes(gaussians: Gaussians, seed: int = 0) -> dict[str, torch.Tensor]:
    container = encode_gaussians_to_memory(gaussians, output_format="SOG-XT", verbose=False, seed=seed).container
    return {name: container.get(name).cpu() for name in container.list() if name.endswith(".webp")}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


pytestmark = pytest.mark.gpu


def test_operation_cache_separates_in_memory_scenes_and_seeds() -> None:
    first, second = _scene(0), _scene(1)
    planes = _planes(first)
    assert not _same(_planes(second), planes)  # another in-memory scene: no cache entries shared
    assert not _same(_planes(first, seed=1), planes)  # another seed: no cache entries shared
    hits = process_operation.cache_info().hits
    assert _same(_planes(first), planes)  # same scene and seed: cached result
    assert process_operation.cache_info().hits > hits


def _up_to_first(output_format: str, transform: str) -> EncodingParams:
    """The operations of *output_format* up to and including the first one with a *transform*."""
    params = EncodingParams.from_template_yaml(output_format)
    end = next(i for i, op in enumerate(params.ops) if any(transform in step for step in op["transforms"])) + 1
    return EncodingParams(params.profile, params.profile_version, params.scene, params.ops[:end])


def test_cached_operation_does_not_shift_later_random_draws() -> None:
    """compare and live warm the cache with other formats: a stochastic operation must draw the same numbers whether
    the stochastic operations before it ran or came from the cache."""
    scene = _scene(0)
    process_operation.cache_clear()
    cold = _planes(scene)
    process_operation.cache_clear()
    encode_gaussians_to_memory(scene, encoding_params=_up_to_first("SOG-XT", "sort"), verbose=False)
    assert _same(_planes(scene), cold)  # the first PLAS sort is cached, k-means and the second sort run


@pytest.mark.parametrize(
    ("output_format", "encoded_before"),
    [
        ("SOG-XT", EncodingParams.from_template_yaml("SOG-XT-codebook-ablation")),  # shares the layout sort
        ("SOG-codebook-hq", _up_to_first("SOG-codebook-hq", "cluster")),  # layout sort, k-means of SH band 1
    ],
    ids=["SOG-XT-after-SOG-XT-codebook-ablation", "SOG-codebook-hq-after-its-first-k-means"],
)
def test_encode_does_not_depend_on_what_the_process_encoded_before(
    output_format: str, encoded_before: EncodingParams
) -> None:
    """Every stochastic step (PLAS sort, k-means) draws from the encode's seed alone: a format gives the same bytes in
    a fresh process and after an encode that shares some of its steps."""

    def files() -> dict[str, torch.Tensor]:
        container = encode_gaussians_to_memory(scene, output_format=output_format, verbose=False).container
        return {name: container.get(name).cpu() for name in container.list()}

    scene = _scene(0)
    process_operation.cache_clear()
    fresh = files()
    process_operation.cache_clear()
    encode_gaussians_to_memory(scene, encoding_params=encoded_before, verbose=False)
    assert _same(files(), fresh)


def test_operation_cache_separates_devices() -> None:
    scene = _scene(0)
    process_operation.cache_clear()
    cuda_planes = _planes(scene)
    process_operation.cache_clear()
    container = encode_gaussians_to_memory(
        scene.to("cpu"), output_format="SOG-XT", verbose=False
    ).container  # CPU k-means draws other clusters than CUDA
    cpu_planes = {name: container.get(name).cpu() for name in container.list() if name.endswith(".webp")}
    assert not _same(cpu_planes, cuda_planes)
    assert _same(_planes(scene), cuda_planes)  # a CUDA encode after the CPU one is not served the CPU result
