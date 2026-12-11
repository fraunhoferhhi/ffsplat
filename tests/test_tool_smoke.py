"""Smoke tests: each tool runs once on the Chair scene with the fewest options, so a change that breaks it shows."""

import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_live import _as_convert_tab_builds_it

from ffsplat.cli import ablate_codebook, ablate_format, analyze_field_swaps, view
from ffsplat.cli.live import InteractiveConversionTool, Runner
from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import encode_gaussians_to_path
from ffsplat.finetuning.fine_tune import FinetuneConfig
from ffsplat.finetuning.sogxt_finetune import SogXtFineTuneAdapter
from ffsplat.models.gaussians import Gaussians
from ffsplat.render.viewer import CameraState
from ffsplat.storage import write_container_to_path
from ffsplat.tools.ablation_latex import load_ablation_csv
from ffsplat.training.splats import TrainableSplats
from ffsplat.utils.tempfiles import shared_temp_store

pytestmark = pytest.mark.gpu


def test_ablate_format(tmp_path: Path, chair_ply: Path, chair_dataset: Path) -> None:
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("base_format: SOG-XT\nsteps: [{id: npy, template: raw_npy}, {id: full, template: sog_xt_full}]")
    args = ["--input", chair_ply, "--dataset-path", chair_dataset, "--output", tmp_path, "--manifest", manifest]
    ablate_format.main([*map(str, args), "--no-lpips"])
    (table,) = tmp_path.rglob("ablation.csv")
    assert [row["step_id"] for row in csv.DictReader(table.open())] == ["", "npy", "full"]  # baseline, two steps
    with pytest.raises(ValueError, match="--no-lpips"):  # the LaTeX table of scripts/loo_csv_to_tex.py needs LPIPS
        load_ablation_csv(table)


def test_ablate_codebook(tmp_path: Path, chair_ply: Path, chair_dataset: Path) -> None:
    args = ["--dataset-path", chair_dataset, "--input", chair_ply, "--output", tmp_path]
    options = ["--attributes", "opacities", "--k-values", "16", "--quantizers", "uniform", "--no-lpips"]
    ablate_codebook.main([*map(str, args), *options])
    runs = [json.loads(line) for line in (tmp_path / "SUMMARY.jsonl").read_text().splitlines()]
    assert [(run["attribute"], run["K"]) for run in runs] == [("baseline", None), ("opacities", 16)]


def test_analyze(
    tmp_path: Path,
    chair: Gaussians,
    chair_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    # SOG-codebook-align (the default) keeps a square number, 89 x 89 here: analyze measures every row on those
    n = 89 * 89 + 5
    scene = Gaussians.from_tensor_components(
        means=chair.means.data[:n], quaternions=chair.quaternions.data[:n], scales=chair.scales.data[:n],
        opacities=chair.opacities.data[:n], sh=chair.sh.data[:n],
    )  # fmt: skip
    encode_gaussians_to_path(scene, destination=tmp_path / "scene", output_format="3DGS-INRIA.ply", verbose=False)
    ply = tmp_path / "scene" / "point_cloud.ply"
    args = ["--dataset-path", chair_dataset, "--input", ply, "--output", tmp_path]
    monkeypatch.setattr(sys, "argv", ["ffsplat analyze", *map(str, args), "--no-lpips"])
    analyze_field_swaps.main()
    assert "use these 7921, 5 are left out" in capsys.readouterr().out
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 8  # clean, aligned, five swaps, all encoded


def test_analyze_padded_format(
    tmp_path: Path, chair_ply: Path, chair_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # SOG-lossless pads the 8,000 Gaussians to 96 x 96 and decodes them unchanged and in their order
    args = ["--dataset-path", chair_dataset, "--input", chair_ply, "--output", tmp_path]
    options = ["--output-format", "SOG-lossless", "--no-lpips"]
    monkeypatch.setattr(sys, "argv", ["ffsplat analyze", *map(str, args), *options])
    analyze_field_swaps.main()
    rows = {row["variant"]: row["metrics"] for row in map(json.loads, (tmp_path / "results.jsonl").open())}
    swaps = [f"swap_{field}" for field in analyze_field_swaps.FIELD_CHOICES]
    assert list(rows) == ["baseline_clean", "baseline_aligned", *swaps, "encoded_full"]
    # lossless and matched: each swap renders the same tensors as the aligned row, the encoded scene those of the input
    assert all(rows[swap] == rows["baseline_aligned"] for swap in swaps)
    assert rows["encoded_full"] == rows["baseline_clean"]


def test_finetune_quat_jpeg_container_decodes_to_the_proxy(tmp_path: Path, chair: Gaussians) -> None:
    cfg = FinetuneConfig(input="", dataset_path="", output=str(tmp_path))
    cfg.sog_xt_train.quat_jpeg_q = 90
    cfg.sog_xt_train.covsym_steps = []
    adapter = SogXtFineTuneAdapter(cfg=cfg)
    splats = TrainableSplats.from_gaussians(chair, device="cuda")
    adapter.refresh_if_due(step=0, splats=splats)
    _, images = adapter.roundtrip_with_images(splats.as_gaussians())
    adapter.compute_aux_losses(images=images, step=4000, max_steps=4000).total.backward()
    with torch.no_grad():
        storage = adapter.encode_storage(splats.as_gaussians())
        root, _, sizes, *_ = adapter.write_final_container(storage, step=4000)
        proxy = adapter.core.decode_from_tensor_storage(storage).to_tensor_components()
    assert "quaternions_tiled.jpeg" in sizes
    written = decode_gaussians(Path(root), "SOG-XT", verbose=False).to_tensor_components()
    for name, values in proxy.items():
        assert torch.equal(written[name], values), name


def test_live_convert_callback(tmp_path: Path, chair: Gaussians) -> None:
    """The Convert button's callback on a stand-in for the tool: everything but the viser GUI and the rendering."""

    def add_scene(**scene: object) -> int:
        tool.scenes.append(SimpleNamespace(**scene, report_button=None, report_status=None))
        return len(tool.scenes) - 1

    def nothing(*_: object) -> None:
        return None

    tool = SimpleNamespace(
        live_preview_active=False, report_generation_enabled=False, report_level="stats", verbose=False,
        encoding_params=_as_convert_tab_builds_it("SOG-XT"), input_gaussians=chair, scenes=[], add_scene=add_scene,
        temp_store=shared_temp_store(), viewer=SimpleNamespace(_output_dropdown=SimpleNamespace(value="SOG-XT")),
        disable_convert_ui=nothing, enable_convert_ui=nothing, load_scene=nothing, update_scene_report_ui=nothing,
        update_eval_table=nothing, _refresh_cache_controls=nothing,
    )  # fmt: skip
    tool.runner = Runner(tool)  # ty: ignore[invalid-argument-type]
    InteractiveConversionTool.convert_button_callback(tool, None)  # ty: ignore[invalid-argument-type]

    (scene,) = tool.scenes
    write_container_to_path(scene.container, tmp_path / "scene")
    assert decode_gaussians(tmp_path / "scene", "SOG-XT", verbose=False).num_gaussians == 8000


def test_view_until_the_server_starts(chair_ply: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`ffsplat view` with the viser server and viewer stubbed out; then one frame through its render function."""

    def ctrl_c(_: float) -> None:
        raise KeyboardInterrupt

    viewers = []
    monkeypatch.setattr(sys, "argv", ["ffsplat view", "--input", str(chair_ply)])
    monkeypatch.setattr(view.viser, "ViserServer", lambda **_: None)
    monkeypatch.setattr(view, "Viewer", lambda **kwargs: viewers.append(kwargs))
    monkeypatch.setattr(view, "time", SimpleNamespace(sleep=ctrl_c))  # the loop that waits for Ctrl+C
    view.main()

    c2w = np.eye(4, dtype=np.float32)
    c2w[2, 3] = -3.0  # 3 units in front of the scene, looking along +z
    image = viewers[0]["render_fn"](CameraState(fov=math.radians(50), aspect=1.0, c2w=c2w), (64, 64))
    assert image.shape == (64, 64, 3) and image.max() > 0
