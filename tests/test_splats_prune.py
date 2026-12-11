"""Pruning keeps the selected splats and their rows of the Adam state; the compaction schedule reaches its budget, and
compact checks its options before it loads anything (CPU)."""

from pathlib import Path

import pytest
import torch

from ffsplat.training.splats import TrainableSplats, prune_trainable_splats_and_optimizers


def test_prune_keeps_rows_and_adam_state() -> None:
    n = 10
    g = torch.Generator().manual_seed(0)
    shapes = {
        "means": (n, 3),
        "scales": (n, 3),
        "quats": (n, 4),
        "opacities": (n,),
        "sh0": (n, 1, 3),
        "shN": (n, 15, 3),
    }
    splats = TrainableSplats(**{key: torch.randn(shape, generator=g) for key, shape in shapes.items()})
    optimizers: dict[str, torch.optim.Optimizer] = {
        key: torch.optim.Adam([getattr(splats, key)], lr=0.1) for key in splats.PARAM_KEYS
    }
    sum(getattr(splats, key).square().sum() for key in splats.PARAM_KEYS).backward()
    for optimizer in optimizers.values():
        optimizer.step()
    before = {key: getattr(splats, key).detach().clone() for key in splats.PARAM_KEYS}
    adam = {key: optimizers[key].state[getattr(splats, key)]["exp_avg_sq"].clone() for key in splats.PARAM_KEYS}

    score = torch.tensor([5.0, 0.1, 3.0, 0.2, 7.0, 0.3, 1.0, 9.0, 0.4, 2.0])
    prune_trainable_splats_and_optimizers(splats, optimizers, score, prune_ratio=0.4)

    kept = torch.tensor([0, 2, 4, 6, 7, 9])
    assert splats.num_splats == 6
    for key in splats.PARAM_KEYS:
        param = getattr(splats, key)
        assert isinstance(param, torch.nn.Parameter) and param.requires_grad
        assert optimizers[key].param_groups[0]["params"] == [param]
        assert torch.equal(param.detach(), before[key][kept])
        assert torch.equal(optimizers[key].state[param]["exp_avg_sq"], adam[key][kept])


def test_compaction_schedule_must_reach_the_budget() -> None:
    from ffsplat.compaction.compact import CompactConfig

    CompactConfig(budget=256_000, max_steps=10_000).resolve_pruning_ratios(1_280_000)
    CompactConfig(total_prune_ratio=0.0, max_steps=5_000).resolve_pruning_ratios(1_280_000)  # nothing to prune
    with pytest.raises(
        ValueError, match="--max-steps is 5000: 1280000 Gaussians would end at 512000 instead of 256000"
    ):
        CompactConfig(budget=256_000, max_steps=5_000).resolve_pruning_ratios(1_280_000)


def test_compact_checks_its_options_before_loading(tmp_path: Path) -> None:
    from ffsplat.compaction.compact import CompactConfig, CompactTrainer

    with pytest.raises(ValueError, match="Give one of --budget"):
        CompactTrainer(CompactConfig(input="in.ply", output=str(tmp_path), dataset_path="missing"))
    ply = str(tmp_path / "point_cloud.ply")  # the result would replace the input
    with pytest.raises(ValueError, match="is the file this run writes"):
        CompactTrainer(CompactConfig(input=ply, output=str(tmp_path), dataset_path="missing", budget=1))
