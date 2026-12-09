from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest
from plyfile import PlyData

import ffsplat
from ffsplat.cli import ablate_format as ablate_format_cli
from ffsplat.cli import analyze_field_swaps as analyze_cli
from ffsplat.cli import compare as compare_cli
from ffsplat.cli import convert as convert_cli
from ffsplat.cli import eval as eval_cli
from ffsplat.coding.scene_decoder import decode_gaussians

# ---------------------------------------------------------------------------
# Paths and fixtures.
# ---------------------------------------------------------------------------

CHAIR_SOG_XT = Path(__file__).parent / "data" / "SyntheticNeRF-Chair-8k"  # published scene, see data/README.md

EXPECTED_SOG_ARTIFACTS = {
    "container_meta.yaml",
    "means_bytes_0.png",
    "means_bytes_1.png",
    "f_dc.png",
    "f_rest_centroids.png",
    "f_rest_labels_bytes_0.png",
    "f_rest_labels_bytes_1.png",
    "opacities.png",
    "scales.png",
    "quaternions.png",
}


@pytest.fixture(autouse=True)
def _force_mkl_threading_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure MKL uses the GNU OpenMP runtime, avoiding symbol lookup errors."""

    monkeypatch.setenv("MKL_THREADING_LAYER", "GNU")


def _invoke_cli(main_fn: Callable[[], None], args: Sequence[str], monkeypatch: pytest.MonkeyPatch, prog: str) -> None:
    """Run a CLI ``main`` function with synthetic ``sys.argv`` and capture stdout."""

    argv = [prog, *list(args)]
    monkeypatch.setattr(sys, "argv", argv, raising=False)
    try:
        main_fn()
    except SystemExit as exc:  # pragma: no cover - defensive
        if exc.code not in (0, None):
            raise RuntimeError(f"{argv[1]} exited with status {exc.code}") from exc
    return None


def _load_vertices(ply_path: Path) -> dict[str, np.ndarray]:
    vertex = PlyData.read(ply_path)["vertex"]
    return {prop.name: vertex[prop.name] for prop in vertex.properties}


def test_cli_convert_roundtrip_ply(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chair_ply: Path) -> None:
    """CLI conversion PLY -> PLY keeps every property of every vertex."""

    converted_ply = tmp_path / "roundtrip.ply"

    _invoke_cli(
        convert_cli.main,
        [
            "--input",
            str(chair_ply),
            "--input-format",
            "3DGS-INRIA.ply",
            "--output",
            str(converted_ply),
            "--output-format",
            "3DGS-INRIA.ply",
            "--device",
            "cpu",
        ],
        monkeypatch,
        prog="ffsplat convert",
    )

    original, converted = _load_vertices(chair_ply), _load_vertices(converted_ply)
    assert sorted(converted) == sorted(original)
    for name in original:  # the logit opacity goes through a sigmoid and back: one float32 rounding
        np.testing.assert_allclose(converted[name], original[name], rtol=0, atol=1e-6, err_msg=name)


@pytest.mark.parametrize(("output_format", "sh_coefficients"), [("3DGS-INRIA.ply", 16), ("3DGS-INRIA-nosh.ply", 1)])
def test_cli_convert_sog_xt_folder_to_ply_writes_one_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, output_format: str, sh_coefficients: int
) -> None:
    """A SOG-XT folder converted to a ply format is one ply file at --output, without the input's files; the
    report counts that file only. Without --device this runs on the GPU if there is one, else on the CPU."""
    output = tmp_path / "out" / "chair.ply"
    report_json = tmp_path / "report.json"
    args = [
        "--input", str(CHAIR_SOG_XT), "--output", str(output), "--output-format", output_format,
        "--report-json", str(report_json), "--quiet",
    ]  # fmt: skip
    _invoke_cli(convert_cli.main, args, monkeypatch, prog="ffsplat convert")

    assert list(output.parent.iterdir()) == [output]
    decoded = decode_gaussians(output, output_format, verbose=False)
    assert decoded.num_gaussians == 8000
    assert decoded.sh.data.shape[1] == sh_coefficients
    report = json.loads(report_json.read_text())
    assert [a["path"] for a in report["artifacts"]] == ["point_cloud.ply"]
    assert report["size_by_field"]["total_bytes"] == output.stat().st_size


def test_cli_convert_takes_the_path_of_a_format_yaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """--output-format is a bundled format or the path to a format YAML file (a modified format), written as the
    format it describes; anything else fails at parsing."""
    copy = tmp_path / "my-format.yaml"
    copy.write_bytes((Path(ffsplat.__file__).parent / "conf" / "format" / "3DGS-INRIA-nosh.ply.yaml").read_bytes())
    for output_format, name in [("3DGS-INRIA-nosh.ply", "by_name.ply"), (str(copy), "by_path.ply")]:
        args = ["--input", str(CHAIR_SOG_XT), "--output", str(tmp_path / name), "--output-format", output_format]
        _invoke_cli(convert_cli.main, [*args, "--quiet"], monkeypatch, prog="ffsplat convert")
    assert (tmp_path / "by_path.ply").read_bytes() == (tmp_path / "by_name.ply").read_bytes()
    with pytest.raises(RuntimeError, match="status 2"):
        args = ["--input", str(CHAIR_SOG_XT), "--output", str(tmp_path / "x"), "--output-format", "3DGS-INRIA"]
        _invoke_cli(convert_cli.main, args, monkeypatch, prog="ffsplat convert")


def test_analyze_and_ablate_format_infer_the_input_format(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configs: list = []
    monkeypatch.setattr(ablate_format_cli, "run_format_ablation", configs.append)
    monkeypatch.setattr(analyze_cli, "run_field_swap_analysis", configs.append)
    args = ["--input", str(CHAIR_SOG_XT), "--dataset-path", str(tmp_path), "--output", str(tmp_path)]
    ablate_format_cli.main(args)
    _invoke_cli(analyze_cli.main, args, monkeypatch, prog="ffsplat analyze")
    assert [cfg.input_format for cfg in configs] == ["SOG-XT", "SOG-XT"]


@pytest.mark.gpu
def test_device_defaults_to_cuda_with_a_gpu() -> None:
    args = ["--input", str(CHAIR_SOG_XT), "--output", "chair.ply", "--output-format", "3DGS-INRIA.ply"]
    assert convert_cli._build_parser().parse_args(args).device == "cuda"
    assert decode_gaussians(CHAIR_SOG_XT, "SOG-XT", verbose=False).device.type == "cuda"


@pytest.mark.gpu
def test_cli_convert_sog_png_roundtrip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path, chair_ply: Path
) -> None:
    """CLI conversion to SOG-web-png as shipped (65,536 clusters, capped to 7,921 for 8,000 Gaussians) and back."""

    sog_dir = tmp_path / "sog_png"
    sog_dir.mkdir()
    _invoke_cli(
        convert_cli.main,
        [
            "--input",
            str(chair_ply),
            "--input-format",
            "3DGS-INRIA.ply",
            "--output",
            str(sog_dir),
            "--output-format",
            "SOG-web-png",
            "--device",
            "cpu",
        ],
        monkeypatch,
        prog="ffsplat convert",
    )

    # SOG-web-png keeps a square number of Gaussians and says so
    assert "Keeping 7921 of 8000 Gaussians to fit a 89x89 grid" in capsys.readouterr().out
    produced_artifacts = {path.name for path in sog_dir.iterdir()}
    assert EXPECTED_SOG_ARTIFACTS.issubset(produced_artifacts)

    recon_ply = tmp_path / "sog_recon.ply"
    _invoke_cli(
        convert_cli.main,
        [
            "--input",
            str(sog_dir),
            "--input-format",
            "smurfx",
            "--output",
            str(recon_ply),
            "--output-format",
            "3DGS-INRIA.ply",
            "--device",
            "cpu",
        ],
        monkeypatch,
        prog="ffsplat convert",
    )

    # the CLI path only; error bounds of the format: test_roundtrip_bounds.py
    recon = _load_vertices(recon_ply)
    assert len(recon["x"]) == 7921
    assert all(np.isfinite(values).all() for values in recon.values())


@pytest.mark.gpu
def test_cli_eval_and_compare_on_rendered_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, chair_ply: Path, chair_dataset: Path
) -> None:
    """`eval` scores the scene on views rendered from it; `compare` writes a row per format with size and metrics."""
    report_root = tmp_path / "eval_report"
    args = [
        "--dataset-path", str(chair_dataset), "--eval-data-factor", "1", "--input", str(chair_ply),
        "--report-html", str(report_root), "--no-lpips",
    ]  # fmt: skip
    _invoke_cli(eval_cli.main, args, monkeypatch, prog="ffsplat eval")
    (metrics_json,) = report_root.glob("eval_*/eval_metrics.json")
    (row,) = json.loads(metrics_json.read_text(encoding="utf-8"))["rows"]
    psnr = row["metrics"]["psnr"]
    assert row["num_gaussians"] == 8000
    assert 25 < psnr < 40  # 33.1 dB measured: the renders are 8-bit and composited, the scene is not exact

    args = [
        "--input", str(chair_ply), "--output", str(tmp_path / "compare"), "--no-run-dir",
        "--output-format", "3DGS-INRIA.ply", "--output-format", "SOG-XT", "--dataset-path", str(chair_dataset), "--eval-data-factor", "1",
        "--no-lpips", "--quiet",
    ]  # fmt: skip
    _invoke_cli(compare_cli.main, args, monkeypatch, prog="ffsplat compare")
    payload = json.loads((tmp_path / "compare" / "compare_metrics.json").read_text(encoding="utf-8"))
    rows = {row["format"]: row for row in payload["rows"]}
    assert all(row["success"] for row in rows.values())
    assert rows["3DGS-INRIA.ply"]["metrics"]["psnr"] == pytest.approx(psnr, abs=1e-4)
    assert rows["SOG-XT"]["metrics"]["psnr"] > psnr - 1.5
    assert payload["baseline"]["size_bytes"] / rows["SOG-XT"]["size_bytes"] > 10


def test_eval_labels_inputs_with_the_same_file_name_by_their_paths() -> None:
    paths = [Path("scene.sog-xt"), Path("ft/scene.sog-xt")]  # convert and finetune outputs, as in the README
    labels = eval_cli._resolve_labels(input_paths=paths, labels=None, parser=argparse.ArgumentParser())
    assert labels == ["scene.sog-xt", "ft/scene.sog-xt"]


def test_finetune_rejects_its_own_output_as_input(tmp_path: Path) -> None:
    """Fine-tuning OUT/scene.sog-xt into OUT would replace its input before the comparison reads it."""
    from ffsplat.finetuning.fine_tune import FinetuneConfig, FinetuneTrainer

    cfg = FinetuneConfig(
        input=str(tmp_path / "ft" / "scene.sog-xt"), output=str(tmp_path / "ft"), dataset_path=str(tmp_path)
    )
    with pytest.raises(ValueError, match="is the scene this run writes"):
        FinetuneTrainer(cfg)
