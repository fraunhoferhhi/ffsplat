"""The differentiable SOG-XT codec of fine-tuning on the CPU: the structure refresh (PLAS sort, k-means) needs CUDA,
so the test builds a grid layout and SH labels by hand and runs everything after it with the paper's settings."""

from pathlib import Path

import pytest
import torch
from conftest import CHAIR_SOG_XT
from test_decode_sog_xt_reference import _reference_decoder
from torch.testing import assert_close

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.finetuning.fine_tune import FinetuneConfig
from ffsplat.finetuning.sogxt_finetune import SogXtFineTuneAdapter
from ffsplat.sogxt.core import SogXtLayoutState, SogXtQuantizedImages, SogXtState, SogXtVqState
from ffsplat.training.splats import TrainableSplats


def test_finetune_codec_on_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # decode on the CPU too, as on a machine without GPU
    chair = decode_gaussians(CHAIR_SOG_XT, "SOG-XT", verbose=False)
    splats = TrainableSplats.from_gaussians(chair, device="cpu")
    adapter = SogXtFineTuneAdapter(cfg=FinetuneConfig(input="", dataset_path="", output=str(tmp_path), folder=True))
    side, gen = 96, torch.Generator().manual_seed(0)  # 96 x 96 grid for 8,000 Gaussians, 32 x 32 SH centroids
    active = torch.zeros(side * side, dtype=torch.uint8)
    active[: chair.num_gaussians] = 255
    grid = torch.randperm(side * side, generator=gen).view(side, side)
    labels = torch.randint(0, 1024, (side * side,), generator=gen)
    adapter.state = SogXtState(
        SogXtLayoutState(chair.num_gaussians, side * side, active, grid), SogXtVqState(1024, 32, labels)
    )
    adapter.state.ranges = adapter.core.refresh_ranges(chair, adapter.state)

    decoded, images = adapter.roundtrip_with_images(splats.as_gaussians())
    loss = decoded.sh.data.square().mean() + adapter.compute_aux_losses(images=images, step=4000, max_steps=4000).total
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in (splats.sh0, splats.shN))

    with torch.no_grad():
        root, *_ = adapter.write_final_container(adapter.encode_storage(splats.as_gaussians()), step=4000)
    proxy = {name: values.detach() for name, values in decoded.to_tensor_components().items()}
    written = decode_gaussians(Path(root), "SOG-XT", verbose=False).to_tensor_components()
    for name, values in proxy.items():
        assert torch.equal(written[name], values), name

    # the standalone reference decoder, via its 3DGS ply (log scales, logit opacities: equal up to float rounding)
    reference = _reference_decoder()
    reference.write_ply(tmp_path / "reference.ply", columns=reference.decode_container_to_columns(Path(root)))
    from_reference = decode_gaussians(tmp_path / "reference.ply", "3DGS-INRIA.ply", verbose=False)
    for name, values in from_reference.to_tensor_components().items():
        assert_close(values.cpu(), proxy[name], rtol=1e-6, atol=1e-6, msg=name)


@pytest.mark.parametrize("quat_jpeg_q", [None, 90])
def test_aux_loss_terms_and_weights(tmp_path: Path, quat_jpeg_q: int | None) -> None:
    """Which auxiliary losses are active, and their weights: lambda times the linear warm-up factor."""
    cfg = FinetuneConfig(input="", dataset_path="", output=str(tmp_path))
    train = cfg.sog_xt_train
    lambdas = {  # the paper's settings; f_rest_centroids_tv_lambda is 0, so that term is absent
        "quat_tvloss": 1e-2, "opacities_tvloss": 1e-4, "scales_tvloss": 1e-4, "means_bytes_0_tvloss": 1e-4,
        "means_bytes_1_tvloss": 1e-4, "f_dc_tvloss": 1e-4,
    }  # fmt: skip
    if quat_jpeg_q is not None:  # quat_residual_rate_lambda stays 0
        train.quat_jpeg_q, train.quat_residual_l1_lambda, train.quat_jpeg_rate_lambda = quat_jpeg_q, 1e-3, 2e-3
        lambdas |= {"quat_residual_l1": 1e-3, "quat_jpeg_rate_proxy": 2e-3}
    adapter = SogXtFineTuneAdapter(cfg=cfg)

    side, s, gen = 16, 4, torch.Generator().manual_seed(0)

    def plane(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=gen) * 255

    images = SogXtQuantizedImages(
        grid_side=side, f_rest_centroids_side=s, active_mask=torch.full((side, side), 255, dtype=torch.uint8),
        opacities=plane(side, side), scales=plane(side, side, 3), means_bytes_0=plane(side, side, 3),
        means_bytes_1=plane(side, side, 3), quaternions=plane(side, side, 4), f_dc=plane(side, side, 3),
        f_rest_labels=torch.zeros(side, side, 3, dtype=torch.uint8), f_rest_centroids=plane(3 * s, 5 * s, 3),
    )  # fmt: skip
    # warm-up from 35 % to 60 % of the steps: 0.5 at step 475 of 1000, full from step 600
    for step, factor in [(475, 0.5), (800, 1.0)]:
        aux = adapter.compute_aux_losses(images=images, step=step, max_steps=1000)
        assert {term.loss_name: term.weight for term in aux.terms} == pytest.approx({
            name: lam * factor for name, lam in lambdas.items()
        })
        assert all(term.loss > 0 for term in aux.terms)
        assert_close(aux.total, sum(lambdas[term.loss_name] * factor * term.loss for term in aux.terms))
