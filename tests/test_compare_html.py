from pathlib import Path
from zipfile import ZipFile

import pytest
import torch

from ffsplat.cli.benchmark import container_path, encode_and_evaluate
from ffsplat.cli.compare import (
    BaselineMetrics,
    CompareConfig,
    FormatResult,
    _build_summary_context,
)
from ffsplat.coding.scene_encoder import EncodingParams
from ffsplat.models.gaussians import Gaussians
from ffsplat.reports.context import ReportContext


def _compare_config(tmp_path: Path) -> CompareConfig:
    return CompareConfig(
        input=tmp_path / "input.ply",
        input_format="3DGS-INRIA.ply",
        output_root=tmp_path / "output",
        output_formats=["SOG-test"],
        reference_format=None,
        no_run_dir=False,
        export_3dgszip_csv=None,
        submethod=None,
        dataset_path=tmp_path / "dataset",
        report_html=tmp_path / "reports",
        no_lpips=False,
        no_dreamsim=False,
        quiet=True,
        keep_going=False,
        device="cpu",
        verbose=False,
    )


def _baseline_metrics() -> BaselineMetrics:
    return BaselineMetrics(
        size_bytes=1000,
        metrics={"psnr": 30.0, "ssim": 0.95, "lpips": 0.02, "dreamsim": 1.0},
    )


def test_summary_context_links_to_per_config(tmp_path: Path) -> None:
    cfg = _compare_config(tmp_path)
    baseline = _baseline_metrics()
    result = FormatResult(
        format_name="SOG-test",
        output_dir=tmp_path / "output" / "SOG-test",
        size_bytes=2048,
        metrics=baseline.metrics,
        success=True,
        report_relpath="formats/SOG-test/2025-11-08_SOG-test.html",
    )

    summary = _build_summary_context(cfg, baseline, [result], run_name="run-abc", metrics=_ALL_METRICS)
    assert summary["run_name"] == "run-abc"
    rows = summary["table_rows"]
    assert any(
        row["report_link"] == "formats/SOG-test/2025-11-08_SOG-test.html" for row in rows if row.get("report_link")
    )


def test_summary_context_failure_section(tmp_path: Path) -> None:
    cfg = _compare_config(tmp_path)
    baseline = _baseline_metrics()
    failed = FormatResult(
        format_name="SOG-bad",
        output_dir=tmp_path / "output" / "SOG-bad",
        size_bytes=None,
        metrics=None,
        success=False,
        errors=["Explosion"],
        report_relpath="formats/SOG-bad/2025-11-08_SOG-bad.html",
    )

    summary = _build_summary_context(cfg, baseline, [failed], run_name="run-failure", metrics=_ALL_METRICS)
    failures = summary["failure_summary"]
    assert failures
    assert failures[0]["format_name"] == "SOG-bad"
    assert "Explosion" in failures[0]["details"]
    assert failures[0]["report_link"] == "formats/SOG-bad/2025-11-08_SOG-bad.html"


def test_summary_context_groups_timing_labels(tmp_path: Path) -> None:
    cfg = _compare_config(tmp_path)
    baseline = _baseline_metrics()
    report = ReportContext(
        profile="SOG-web",
        profile_version="1.0",
        output_path=str(tmp_path / "output" / "SOG-test"),
        level="stats",
    )
    start_perf = report._start_perf
    report.add_op_event(
        op_type="sort",
        params={"method": "plas"},
        start_perf=start_perf,
        end_perf=start_perf + 0.4,
        input_fields=["means"],
        output_fields=["sorted_indices"],
        timing_label="Global PLAS sort",
    )
    report.add_op_event(
        op_type="sort",
        params={"method": "plas"},
        start_perf=start_perf + 0.4,
        end_perf=start_perf + 0.6,
        input_fields=["f_rest_centroids", "f_rest_labels"],
        output_fields=["f_rest_centroids_indices"],
        timing_label="SH codebook PLAS sort",
    )
    result = FormatResult(
        format_name="SOG-test",
        output_dir=tmp_path / "output" / "SOG-test",
        size_bytes=2048,
        metrics=baseline.metrics,
        success=True,
        report_ctx=report,
    )

    summary = _build_summary_context(cfg, baseline, [result], run_name="run-timing", metrics=_ALL_METRICS)

    assert summary["timing_formats"] == ["SOG-test"]
    labels = [row["timing_label"] for row in summary["timing_rows"]]
    assert labels == ["Global PLAS sort", "SH codebook PLAS sort"]
    assert summary["timing_rows"][0]["cells"][0]["value"] == "400.000000"


@pytest.mark.gpu
def test_compare_writes_the_sog_xt_archive_inside_the_format_directory(tmp_path: Path) -> None:
    torch.manual_seed(7)
    count = 64
    gaussians = Gaussians.from_tensor_components(
        means=torch.randn((count, 3)),
        quaternions=torch.nn.functional.normalize(torch.randn((count, 4)), dim=-1),
        scales=torch.exp(torch.randn((count, 3))),
        opacities=torch.rand((count, 1)),
        sh=torch.randn((count, 16, 3)),
    )
    format_dir = tmp_path / "output" / "SOG-XT"
    result = encode_and_evaluate(
        cfg=_compare_config(tmp_path),
        gaussians=gaussians,
        dataset=None,
        label="SOG-XT",
        output_dir=format_dir,
        encoding="SOG-XT",
    )

    assert result.success, result.errors
    archive = format_dir / "scene.sog-xt"
    assert archive.is_file()
    assert result.size_bytes
    with ZipFile(archive) as zip_file:
        assert "meta.json" in zip_file.namelist()
    # sweep derives the path from the profile of the format's encoding parameters
    assert container_path(format_dir, EncodingParams.from_template_yaml("SOG-XT").profile) == archive


_ALL_METRICS = ["psnr", "ssim", "lpips", "dreamsim"]
