"""The Python examples of the docs run as written on the Chair scene; only input paths and step counts are replaced."""

import re
from pathlib import Path
from typing import Any

import pytest
import torch
from conftest import CHAIR_SOG_XT

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.models.gaussians import Gaussians
from ffsplat.training.splats import TrainableSplats

DOCS = Path(__file__).parents[1] / "docs"


def _python_blocks(page: str) -> list[str]:
    return re.findall(r"```python\n(.*?)```", (DOCS / page).read_text(), flags=re.S)


def _run(page: str, index: int, replace: dict[str, str] | None = None, **names: Any) -> dict[str, Any]:
    """Runs the `index`-th Python block of `page` with `names` defined; each key of `replace` must occur in it."""
    code = _python_blocks(page)[index]
    for old, new in (replace or {}).items():
        assert old in code, f"{page} block {index} no longer contains {old!r}"
        code = code.replace(old, new)
    exec(compile(code, f"{page} block {index}", "exec"), names)  # noqa: S102  # our own docs
    return names


def test_every_python_block_is_tested() -> None:
    assert len(_python_blocks("integrating.md")) == 5  # decode, save_sog_xt, fine-tuning, compaction, scene I/O


def test_integrating_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    names = _run("integrating.md", 0, {'"tests/data/SyntheticNeRF-Chair-8k"': repr(str(CHAIR_SOG_XT))})
    assert names["g"].num_gaussians == 8000


@pytest.mark.gpu
def test_integrating_save_sog_xt(tmp_path: Path, chair: Gaussians) -> None:
    splats = TrainableSplats.from_gaussians(chair, device="cuda")
    with torch.no_grad():
        _run("integrating.md", 1)["save_sog_xt"]({k: getattr(splats, k) for k in splats.PARAM_KEYS}, tmp_path / "s")
    assert decode_gaussians(tmp_path / "s", "SOG-XT", verbose=False).num_gaussians == 8000


@pytest.mark.gpu
def test_integrating_fine_tuning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chair: Gaussians) -> None:
    monkeypatch.chdir(tmp_path)
    names = _run(
        "integrating.md", 2, {"max_steps=4000": "max_steps=4"},
        gaussians=chair, render=lambda g: g.sh.data, my_photometric_loss=lambda sh, step: sh.square().mean(),
    )  # fmt: skip
    assert names["path"] == "out/ft/scene.sog-xt"
    assert decode_gaussians(tmp_path / names["path"], "SOG-XT", verbose=False).num_gaussians == 8000


@pytest.mark.gpu
def test_integrating_compaction(chair: Gaussians) -> None:
    splats = TrainableSplats.from_gaussians(chair, device="cuda")
    view = torch.eye(4, device="cuda")
    view[2, 3] = 3.0  # the camera 3 units in front of the scene
    K = torch.tensor([[64.0, 0, 32], [0, 64, 32], [0, 0, 1]], device="cuda")
    names = _run(
        "integrating.md", 3, splats=splats, loss=torch.zeros((), device="cuda"), train_cameras=[(view, K)], W=64, H=64,
        optimizers={k: torch.optim.Adam([getattr(splats, k)]) for k in splats.PARAM_KEYS},
    )  # fmt: skip
    assert names["loss"].isfinite()
    assert splats.num_splats == 4000


@pytest.mark.gpu
def test_integrating_scene_io(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chair_ply: Path) -> None:
    monkeypatch.chdir(tmp_path)
    _run("integrating.md", 4, {'Path("point_cloud.ply")': f"Path({str(chair_ply)!r})"})
    assert decode_gaussians(tmp_path / "scene.sog-xt", "SOG-XT", verbose=False).num_gaussians == 8000
    assert any((tmp_path / "reports").iterdir())
