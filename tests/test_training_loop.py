"""The shared training loop end to end: `compact` to a budget, then `finetune` wins back quality (GPU, Blender layout)."""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("fused_ssim", reason="fused-ssim is a CUDA build that CI leaves out")

from ffsplat.compaction.compact import CompactConfig, CompactTrainer
from ffsplat.finetuning.fine_tune import FinetuneConfig, FinetuneTrainer

pytestmark = [pytest.mark.gpu, pytest.mark.slow]  # 15 s


def test_compact_then_finetune(tmp_path: Path, chair_ply: Path, chair_dataset: Path) -> None:
    data: dict[str, Any] = {"dataset_path": str(chair_dataset), "train_data_factor": 1, "eval_data_factor": 1}
    data["disable_progress"] = True
    cfg = CompactConfig(input=str(chair_ply), output=str(tmp_path / "cp"), max_steps=12, budget=4000, **data)
    cfg.spa_start_step, cfg.spa_stop_step, cfg.spa_interval, cfg.erank_stop_step = 2, 8, 2, 8
    compact = CompactTrainer(cfg)
    compact.train()
    assert compact.splats.num_splats == 4000

    ply = tmp_path / "cp" / "ply" / "point_cloud_12.ply"
    finetune = FinetuneTrainer(FinetuneConfig(input=str(ply), output=str(tmp_path / "ft"), max_steps=6, **data))
    finetune.train()
    before, after = (
        json.loads((tmp_path / "ft" / "stats" / f"val_step{step:06d}.json").read_text()) for step in (0, 6)
    )
    # pruning to half lost 3 dB; six steps win back 0.8 dB raw and 1.0 dB through the codec (measured)
    assert after["raw"]["psnr"] > before["raw"]["psnr"] + 0.3
    assert after["sog_xt"]["psnr"] > before["sog_xt"]["psnr"] + 0.3
    assert after["sog_xt"]["container_size_bytes"] > 0
    assert (tmp_path / "ft" / "scene.sog-xt").is_file()  # one ZIP by default

    cfg = FinetuneConfig(input=str(ply), output=str(tmp_path / "ft"), max_steps=2, folder=True, **data)
    FinetuneTrainer(cfg).train()  # a re-run with --folder replaces the ZIP by a folder of the same name
    assert (tmp_path / "ft" / "scene.sog-xt" / "meta.json").is_file()
    assert "Final: step 2 " in (tmp_path / "ft" / "finetune_summary.html").read_text()  # not the first run's step 6
