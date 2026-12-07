"""The fine-tuning codec (SOG-XT): what training decodes equals the container it writes."""

import importlib.util
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.finetuning.fine_tune import FinetuneConfig, SogXtFormatConfig
from ffsplat.finetuning.sogxt_finetune import SogXtFineTuneAdapter
from ffsplat.models.covariance import covariance_from_quat_scales_wxyz
from ffsplat.models.gaussians import Gaussians
from ffsplat.sogxt.container import SogXtContainerWriter
from ffsplat.sogxt.core import SogXtCore, SogXtImageCodec, SogXtTensorStorage
from ffsplat.storage import SceneContainer, write_container_to_path
from ffsplat.training.splats import TrainableSplats
from ffsplat.utils.seed import set_random_seed

AVIF = pytest.param(
    "avif",
    marks=pytest.mark.skipif(importlib.util.find_spec("pillow_heif") is None, reason="needs the optional extra heif"),
)

FAST_NUM_SH_REST_CLUSTERS = 256

pytestmark = pytest.mark.gpu  # fine-tuning codec (k-means)


@pytest.fixture
def sample_gaussians(chair: Gaussians) -> Gaussians:
    return chair.to("cuda")


def _core(range_mode: Literal["rgb", "coeff45"] = "coeff45") -> SogXtCore:
    """Not the paper's values: the widest quaternion codes (1..255), centroid codes 0..63, a 16-aligned grid."""
    return SogXtCore(
        SogXtFormatConfig(
            align_multiple=16,
            plas_min_block_size=16,
            quat_quant_max=254,
            f_rest_centroids_quant_max=63,
            f_rest_centroids_range_mode=range_mode,
        )
    )


def _encode(
    gaussians: Gaussians, codec: SogXtImageCodec, range_mode: Literal["rgb", "coeff45"] = "coeff45"
) -> tuple[SceneContainer, SogXtTensorStorage, SogXtContainerWriter]:
    """coeff45 is the SOG-XT setting fine-tuning uses (container described by meta.json); rgb stores a YAML."""
    core = _core(range_mode)
    state = core.structure_refresh(gaussians, seed=0, num_sh_rest_clusters=FAST_NUM_SH_REST_CLUSTERS)
    storage = core.encode_tensor_storage_from_state(gaussians, state)
    writer = SogXtContainerWriter(image_codec=codec, optimize_png=False, png_zopfli_iterations=0)
    container, *_ = writer.encode_image_container(storage, quat_jpeg_quality=None)
    return container, storage, writer


@pytest.mark.parametrize("codec", ["webp", AVIF])
def test_finetune_container_decodes_like_its_legacy_yaml(sample_gaussians, tmp_path, codec: SogXtImageCodec) -> None:
    """Fine-tuning's container (planes + meta.json) decodes bit-identically to the same planes described by the
    container_meta.yaml that fine-tuning wrote before."""
    container, storage, writer = _encode(sample_gaussians, codec)

    container_path = tmp_path / "sog-xt"
    write_container_to_path(container, container_path)
    assert "container_meta.yaml" not in container.list()
    legacy_path = tmp_path / "legacy"
    write_container_to_path(container, legacy_path)
    (legacy_path / "meta.json").unlink()
    yaml_text = writer.container_meta_yaml(images=storage.images, ranges=storage.ranges)
    (legacy_path / "container_meta.yaml").write_text(yaml_text)

    decoded = decode_gaussians(container_path, "SOG-XT", verbose=False)
    reference = decode_gaussians(legacy_path, "smurfx", verbose=False)
    for key, tensor in reference.to_tensor_components().items():
        assert torch.equal(decoded.to_tensor_components()[key].cpu(), tensor.cpu()), key
    assert decoded.means.data.shape[0] == sample_gaussians.means.data.shape[0]


def test_structure_refresh_draws_from_its_seed_alone(sample_gaussians) -> None:
    """Fine-tuning refreshes the structure between training steps: the layout sort, k-means and the codebook sort draw
    from the refresh's seed alone and leave the training's generators as they were."""
    core = _core()

    def refresh():
        return core.structure_refresh(sample_gaussians, seed=0, num_sh_rest_clusters=FAST_NUM_SH_REST_CLUSTERS)

    def draws() -> list[float]:
        return [*torch.rand(2).tolist(), *torch.rand(2, device="cuda").tolist(), *np.random.rand(2)]

    set_random_seed(1)
    expected = draws()
    set_random_seed(1)
    first = refresh()
    assert draws() == expected
    second = refresh()  # after other draws
    assert torch.equal(first.layout.sorted_indices, second.layout.sorted_indices)
    assert torch.equal(first.vq.labels, second.vq.labels)


def test_sogxt_decoder_does_not_precheck_packer(sample_gaussians, tmp_path):
    """Decoder should not pre-check metadata strings (e.g. packer); it should just try decoding."""
    import yaml

    container, *_ = _encode(sample_gaussians, codec="png", range_mode="rgb")

    # Corrupt only the packer string; decoding should still succeed.
    meta_bytes = container.get("container_meta.yaml", device="cpu").numpy().tobytes()
    meta = yaml.safe_load(meta_bytes.decode("utf-8"))
    meta["packer"] = "WRONG-PACKER"
    patched_bytes = yaml.dump(meta, sort_keys=False).encode("utf-8")
    container.set("container_meta.yaml", torch.frombuffer(bytearray(patched_bytes), dtype=torch.uint8))

    container_path = tmp_path / "wrong_packer_container"
    write_container_to_path(container, container_path)

    decoded = decode_gaussians(container_path, "SOG-XT", verbose=False)
    assert decoded.means.data.shape[0] == sample_gaussians.means.data.shape[0]


def _covariance(gaussians: Gaussians) -> torch.Tensor:
    return covariance_from_quat_scales_wxyz(gaussians.quaternions.data, gaussians.scales.data, apply_log=False)


def test_finetune_proxy_decode_equals_the_written_container(sample_gaussians, tmp_path) -> None:
    """Training renders the codec's tensor-storage decode (the proxy); the scene it writes must decode to exactly
    that, right after the structure refresh and after the parameters moved under frozen ranges. Right after the
    refresh the decode is also close to the input (a plane misaligned in proxy and container alike)."""
    adapter = SogXtFineTuneAdapter(cfg=FinetuneConfig(output=str(tmp_path)))
    splats = TrainableSplats.from_gaussians(sample_gaussians, device="cuda")
    adapter.refresh_if_due(step=0, splats=splats)  # layout, k-means, ranges, covariance symmetry (the paper setting)

    def proxy_and_written() -> tuple[Gaussians, Gaussians, Gaussians]:
        with torch.no_grad():
            scene = splats.as_gaussians()
            # one storage for both: building it twice can differ by one SH-centroid code (float scatter_add_)
            storage = adapter.encode_storage(scene)
            proxy = adapter.core.decode_from_tensor_storage(storage)  # what training renders
            root, *_ = adapter.write_final_container(storage, step=0)
        written = decode_gaussians(Path(root), "SOG-XT", verbose=False)
        for name, values in proxy.to_tensor_components().items():
            assert torch.equal(written.to_tensor_components()[name], values), name
        codes = storage.images.quaternions.round()  # WebKit zeroes RGB where alpha is 0: codes 1..100
        assert (codes.min().item(), codes.max().item()) == (1, 100)
        return scene, proxy, written

    scene, proxy, _ = proxy_and_written()
    assert proxy.num_gaussians == scene.num_gaussians == 8000
    nearest = torch.cdist(proxy.means.data, scene.means.data).argmin(dim=1)
    assert nearest.unique().numel() == 8000
    for name, bound in {"means": 3e-5, "opacities": 0.015}.items():
        assert (getattr(proxy, name).data - getattr(scene, name).data[nearest]).abs().max() <= bound, name
    sh_rest_error = (proxy.sh.data - scene.sh.data[nearest])[:, 1:].abs()
    assert sh_rest_error.mean() <= 0.065  # as SOG-XT in test_roundtrip_bounds.py
    relative = torch.linalg.matrix_norm(_covariance(proxy) - _covariance(scene)[nearest])
    assert (relative / torch.linalg.matrix_norm(_covariance(scene)[nearest])).quantile(0.99) <= 0.11

    with torch.no_grad():  # what training does between refreshes: the parameters move, the ranges stay
        for parameter in (splats.means, splats.scales, splats.opacities, splats.sh0, splats.shN):
            parameter.add_(1e-3 * torch.randn_like(parameter))
    proxy_and_written()


def test_quaternion_codes_above_254_are_refused() -> None:
    with pytest.raises(ValueError, match="254"):
        SogXtCore(SogXtFormatConfig(quat_quant_max=255))
