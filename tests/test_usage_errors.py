"""Errors the user fixes print `ffsplat <command>: error: <message>` and exit with 2, without a traceback (CPU)."""

import sys
from pathlib import Path

import pytest

from ffsplat.cli import __main__ as root_cli

CHAIR_SOG_XT = Path(__file__).parent / "data" / "SyntheticNeRF-Chair-8k"


def run(args: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> str:
    monkeypatch.setattr(sys, "argv", ["ffsplat", *args])
    with pytest.raises(SystemExit) as exit_info:
        root_cli.main()
    assert exit_info.value.code == 2
    return capsys.readouterr().err


def test_compact_without_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    args = ["compact", "--input", "scene.ply", "--dataset-path", str(tmp_path), "--output", str(tmp_path / "out")]
    assert run(args, monkeypatch, capsys) == (
        "ffsplat compact: error: Give one of --budget, --total-prune-ratio, or both --prune-ratio1 and --prune-ratio2.\n"
    )


def test_compact_without_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    (tmp_path / "sparse").mkdir()
    args = ["compact", "--input", "missing.ply", "--dataset-path", str(tmp_path), "--output", str(tmp_path / "out")]
    err = run([*args, "--budget", "1"], monkeypatch, capsys)
    assert err == "ffsplat compact: error: --input missing.ply does not exist\n"
    assert not (tmp_path / "out").exists()


def test_finetune_into_its_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    scene = tmp_path / "out" / "scene.sog-xt"
    args = ["finetune", "--input", str(scene), "--dataset-path", str(tmp_path), "--output", str(tmp_path / "out")]
    assert run(args, monkeypatch, capsys).startswith("ffsplat finetune: error: --input ")


def test_eval_and_compact_say_the_same_of_a_folder_that_is_no_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    common = ["--input", str(CHAIR_SOG_XT), "--dataset-path", str(tmp_path)]
    from_eval = run(["eval", *common], monkeypatch, capsys)
    from_compact = run(["compact", *common, "--output", str(tmp_path / "out"), "--budget", "1"], monkeypatch, capsys)
    message = "error: --dataset-path {} is not a dataset: found neither sparse/ (COLMAP) nor transforms_train.json"
    assert from_eval.startswith("ffsplat eval: " + message.format(tmp_path))
    assert from_compact.removeprefix("ffsplat compact: ") == from_eval.removeprefix("ffsplat eval: ")
