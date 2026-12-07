import json
import re
from pathlib import Path

import pytest
import torch

from ffsplat.cli import convert as convert_cli
from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import encode_gaussians_to_memory
from ffsplat.models.gaussians import Gaussians
from ffsplat.reports import TimingRecorder, build_timing_groups, render_html_report, write_html_report
from ffsplat.reports.attribute_stats import compute_attribute_stats
from ffsplat.reports.context import ReportContext
from ffsplat.reports.evaluation import EvaluationRun, ViewSample
from ffsplat.reports.timings import build_timing_rows, write_timing_csv
from ffsplat.storage import SceneContainer, TensorByteStorage

TEST_DATA_DIR = Path(__file__).parent / "data"
SAMPLE_INPUT = TEST_DATA_DIR / "SyntheticNeRF-Chair-8k"  # only shown as the report's input


@pytest.mark.gpu
def test_report_without_dataset_has_no_views(tmp_path: Path, chair_ply: Path) -> None:
    gaussians = decode_gaussians(
        path=chair_ply,
        input_format="3DGS-INRIA.ply",
        verbose=False,
    ).to("cpu")

    output_path = tmp_path / "sog_output"
    encoded = encode_gaussians_to_memory(
        gaussians=gaussians,
        output_format="SOG-web-png",
        verbose=False,
        report_output_path=output_path,
        report="stats",
    )
    report = encoded.report

    assert report is not None
    assert report.views == []
    assert report.metric_summary == {}


@pytest.fixture(scope="module")
def sog_xt_report(tmp_path_factory: pytest.TempPathFactory, chair_ply: Path) -> Path:
    """convert to a SOG-XT archive (the default output, one file) with an HTML and a JSON report (GPU)."""
    root = tmp_path_factory.mktemp("sog_xt_report")
    args = [
        "--input", str(chair_ply), "--input-format", "3DGS-INRIA.ply",
        "--output", str(root / "scene.sog-xt"), "--output-format", "SOG-XT",
        "--report-html", str(root / "report"), "--report-json", str(root / "report.json"), "--report-level", "stats",
        "--quiet",
    ]  # fmt: skip
    convert_cli._run(convert_cli._build_parser().parse_args(args))
    return root


@pytest.mark.gpu
def test_archive_report_shows_the_output_images(sog_xt_report: Path) -> None:
    report_dir = sog_xt_report / "report"
    html = next(report_dir.glob("*.html")).read_text(encoding="utf-8")
    shown = re.findall(r'<img src="([^"]+)"', html)
    assert sorted(Path(path).name for path in shown) == [
        "active_mask.webp",
        "f_dc.webp",
        "f_rest_centroids.webp",
        "f_rest_labels.webp",
        "means_bytes_0.webp",
        "means_bytes_1.webp",
        "opacities.webp",
        "quaternions.webp",
        "scales.webp",
    ]
    assert all((report_dir / path).is_file() for path in shown)


@pytest.mark.gpu
def test_sog_xt_planes_count_to_their_fields(sog_xt_report: Path) -> None:
    fields = json.loads((sog_xt_report / "report.json").read_text(encoding="utf-8"))["size_by_field"]["fields"]
    assert {field["name"]: sorted(entry["path"] for entry in field["files"]) for field in fields} == {
        "means": ["means_bytes_0.webp", "means_bytes_1.webp"],
        "opacities": ["opacities.webp"],
        "sh": ["f_dc.webp", "f_rest_centroids.webp", "f_rest_labels.webp"],
        "covariances": ["quaternions.webp", "scales.webp"],
        "misc": ["active_mask.webp", "meta.json"],
    }
    size = {entry["path"]: entry["bytes"] for field in fields for entry in field["files"]}
    assert {field["name"]: field["sub_buckets"] for field in fields if "sub_buckets" in field} == {
        "sh": [
            {
                "mode": "dc_rest",
                "values": {"dc": size["f_dc.webp"], "rest": size["f_rest_centroids.webp"] + size["f_rest_labels.webp"]},
            }
        ],
        "covariances": [
            {"mode": "quat_scale", "values": {"quaternions": size["quaternions.webp"], "scales": size["scales.webp"]}}
        ],
    }


def test_compute_attribute_stats_round_trip() -> None:
    input_gaussians = Gaussians.from_tensor_components(
        means=torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
        quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.9239, 0.3827, 0.0, 0.0]]),
        scales=torch.tensor([[1.0, 1.5, 2.0], [2.5, 3.0, 3.5]]),
        opacities=torch.tensor([[0.1], [0.2]]),
        sh=(torch.arange(96, dtype=torch.float32).reshape(2, 16, 3) / 100.0),
    )

    output_gaussians = Gaussians.from_tensor_components(
        means=torch.tensor([[0.0, 1.05, 2.1], [3.05, 4.0, 4.95]]),
        quaternions=torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.9, 0.4, 0.0, 0.0]]),
        scales=torch.tensor([[1.0, 1.4, 1.9], [2.4, 3.0, 3.6]]),
        opacities=torch.tensor([[0.1], [0.18]]),
        sh=(torch.arange(96, dtype=torch.float32).reshape(2, 16, 3) / 100.0) + 0.01,
    )

    rows = compute_attribute_stats(input_gaussians, output_gaussians)

    means_row = next(row for row in rows if row["label"] == "means")
    assert means_row["depth"] == 0
    assert means_row["input"]["unique_count"] == 2
    assert means_row["output"]["unique_count"] == 2
    assert means_row["input"]["unique_ratio"] == pytest.approx(1.0)
    assert means_row["output"]["max"] == pytest.approx(4.95)

    means_x = next(row for row in rows if row["label"] == "means x")
    assert means_x["depth"] == 1
    assert means_x["input"]["min"] == pytest.approx(0.0)
    assert means_x["output"]["max"] == pytest.approx(3.05)

    # Opacities should not duplicate a component row
    assert all(row["label"] != "opacities alpha" for row in rows)

    sh_band_labels = {row["label"] for row in rows if row["depth"] == 0 and row["label"].startswith("sh_")}
    assert sh_band_labels == {"sh_0", "sh_1", "sh_2", "sh_3"}

    sh0_row = next(row for row in rows if row["label"] == "sh_0")
    assert sh0_row["input"]["unique_count"] == 2
    assert sh0_row["output"]["unique_ratio"] == pytest.approx(1.0)

    sh1_r = next(row for row in rows if row["label"] == "sh_1 r")
    assert sh1_r["depth"] == 1
    assert sh1_r["input"]["unique_count"] == 2


def test_timing_groups_sum_explicit_labels_and_generate_fallbacks(tmp_path: Path) -> None:
    report = ReportContext(
        profile="test",
        profile_version="1.0",
        output_path=str(tmp_path),
        level="stats",
    )
    start_perf = report._start_perf
    report.add_op_event(
        op_type="sort",
        params={"method": "plas", "to_field": "sorted_indices"},
        start_perf=start_perf,
        end_perf=start_perf + 0.1,
        input_fields=["means", "active_mask"],
        output_fields=["sorted_indices"],
        config_op_index=3,
        config_transform_index=0,
        timing_label="Global PLAS sort",
    )
    report.add_op_event(
        op_type="sort",
        params={"method": "plas", "to_field": "sorted_indices"},
        start_perf=start_perf + 0.1,
        end_perf=start_perf + 0.3,
        input_fields=["means", "active_mask"],
        output_fields=["sorted_indices"],
        config_op_index=3,
        config_transform_index=1,
        timing_label="Global PLAS sort",
    )
    report.add_op_event(
        op_type="reindex",
        params={"src_field": "means", "index_field": "sorted_indices"},
        start_perf=start_perf + 0.3,
        end_perf=start_perf + 0.35,
        input_fields=["means", "sorted_indices"],
        output_fields=["means"],
    )

    groups = build_timing_groups(report)

    explicit = next(group for group in groups if group["timing_label"] == "Global PLAS sort")
    fallback = next(group for group in groups if group["timing_label"] == "reindex: means, sorted_indices")
    assert explicit["elapsed_ms"] == pytest.approx(300.0)
    assert explicit["event_count"] == 2
    assert explicit["event_indices"] == [0, 1]
    assert fallback["timing_label_source"] == "generated"
    serialized = report.to_dict()
    assert serialized["ops"][0]["timing_label"] == "Global PLAS sort"
    assert serialized["ops"][0]["config_op_index"] == 3
    assert serialized["timing_groups"][0]["timing_label"] == "Global PLAS sort"


def test_timing_recorder_adds_groupable_metadata_and_csv_columns(tmp_path: Path) -> None:
    report = ReportContext(
        profile="test",
        profile_version="1.0",
        output_path=str(tmp_path),
        level="stats",
    )
    recorder = TimingRecorder(report)
    with recorder.scope(step=12, stage="val", source="fine_tune"):
        recorder.add_duration(
            "Image encoding",
            op_type="sogxt_image_encoding",
            elapsed_seconds=0.125,
            params={"phase": "proxy"},
            category="io",
        )
        recorder.add_duration(
            "Image encoding",
            op_type="sogxt_image_encoding",
            elapsed_seconds=0.075,
            params={"phase": "final"},
            category="io",
        )

    groups = build_timing_groups(report)
    image_group = next(group for group in groups if group["timing_label"] == "Image encoding")
    assert image_group["elapsed_ms"] == pytest.approx(200.0)
    assert image_group["event_count"] == 2

    row = build_timing_rows(report, format_name="fine_tune")[0]
    assert row["step"] == 12
    assert row["stage"] == "val"
    assert row["phase"] == "proxy"
    assert row["source"] == "fine_tune"

    csv_path = write_timing_csv(report=report, destination=tmp_path / "timings.csv", format_name="fine_tune")
    timing_csv = csv_path.read_text(encoding="utf-8")
    assert "cuda_elapsed_ms" in timing_csv
    assert "step,stage,phase,source" in timing_csv
    assert "Image encoding" in timing_csv


def test_render_html_report(tmp_path: Path) -> None:
    output_dir = tmp_path / "sog_output"
    assets_root = tmp_path / "assets"
    report = ReportContext(
        profile="SOG-web-png",
        profile_version="1.0",
        output_path=str(output_dir),
        level="stats",
    )

    start_perf = report._start_perf
    report.add_op_event(
        op_type="cluster",
        params={"num_clusters": 128},
        start_perf=start_perf,
        end_perf=start_perf + 0.2,
        stats={
            "num_clusters": 128,
            "empty_clusters": 4,
            "cluster_histogram": {
                "edges": [0, 64, 128],
                "counts": [80, 48],
            },
        },
        category="compute",
        cache_hit=False,
        input_fields=["means"],
        output_fields=["means_clusters"],
    )
    report.add_op_event(
        op_type="simple_quantize",
        params={"dtype": "uint8"},
        start_perf=start_perf + 0.2,
        end_perf=start_perf + 0.25,
        stats={"dtype": "uint8", "min": -0.2, "max": 1.0},
        category="io",
        cache_hit=True,
        input_fields=["sh"],
        output_fields=["sh_bytes"],
    )
    report.add_op_event(
        op_type="codebook_quantize",
        params={"K": 256},
        start_perf=start_perf + 0.25,
        end_perf=start_perf + 0.35,
        stats={
            "field": "opacities",
            "labels_field": "opacities_labels",
            "codebook_field": "opacities_codebook",
            "k": 256,
            "scope": "per_component",
            "components": 4,
            "dead_codes": 4,
            "utilization": 0.984,
            "mean_mse": 1.5e-4,
            "mean_psnr": 38.1234,
            "max_abs_error": 0.0123,
            "labels_dtype": "uint8",
            "codebook_dtype": "float32",
            "labels_bytes": 12,
            "codebook_bytes": 48,
            "component_names": ["w", "x", "y", "z"],
            "histogram": {
                "kind": "per_component",
                "components": [
                    {"name": "w", "index": 0, "edges": [0, 1, 2], "counts": [6, 6]},
                    {"name": "x", "index": 1, "edges": [0, 1, 2], "counts": [4, 8]},
                    {"name": "y", "index": 2, "edges": [0, 1, 2], "counts": [5, 7]},
                    {"name": "z", "index": 3, "edges": [0, 1, 2], "counts": [3, 9]},
                ],
            },
            "component_spread": {
                "mse": {
                    "mean": 1.5e-4,
                    "range": [1.0e-4, 2.1e-4],
                    "mad": 1.0e-5,
                    "outliers": [{"component": "z", "value": 2.1e-4, "deviation": 6.0e-5}],
                },
                "psnr": {
                    "mean": 38.1234,
                    "range": [37.5, 38.9],
                    "mad": 0.15,
                    "outliers": [{"component": "z", "value": 37.5, "deviation": 0.6234}],
                },
                "utilization": {
                    "mean": 0.984,
                    "range": [0.94, 1.0],
                    "mad": 0.01,
                    "outliers": [],
                },
            },
            "codebook_values": [
                [-4.0, -0.18, -0.02, 0.03],
                [-3.6, -0.12, -0.01, 0.04],
                [-4.2, -0.08, -0.00, 0.05],
                [-3.9, -0.10, 0.01, 0.06],
                [-4.1, -0.11, 0.00, 0.07],
                [-3.8, -0.09, 0.02, 0.08],
            ],
            "component_mse_values": [1.1e-4, 1.6e-4, 1.8e-4, 2.1e-4],
            "component_psnr_values": [38.6, 38.2, 37.9, 37.5],
            "component_utilization_values": [0.98, 0.99, 0.97, 0.96],
            "component_dead_code_counts": [0, 0, 0, 1],
            "outlier_components": ["z"],
            "rd_reference": "source",
        },
        category="compute",
        cache_hit=False,
        input_fields=["opacities"],
        output_fields=["opacities_labels"],
    )
    report.finish(final_perf=start_perf + 0.4)

    report.add_artifact(path=output_dir / "means.png", bytes_size=1_000_000, field="positions")
    report.add_artifact(path=output_dir / "opacities.png", bytes_size=200_000, field="opacities")
    report.add_artifact(
        path=output_dir / "opacities_labels.png",
        bytes_size=1_024,
        field="opacities_labels",
    )
    report.add_artifact(
        path=output_dir / "opacities_codebook.png",
        bytes_size=512,
        field="opacities_codebook",
    )

    report.set_assets_root(assets_root)
    (assets_root / "compressed").mkdir(parents=True, exist_ok=True)
    (assets_root / "uncompressed").mkdir(parents=True, exist_ok=True)
    (assets_root / "diff").mkdir(parents=True, exist_ok=True)
    (assets_root / "ground_truth").mkdir(parents=True, exist_ok=True)
    compressed = assets_root / "compressed" / "view_0000.png"
    uncompressed = assets_root / "uncompressed" / "view_0000.png"
    diff = assets_root / "diff" / "view_0000.png"
    ground_truth = assets_root / "ground_truth" / "view_0000.png"
    compressed.write_bytes(b"compressed")
    uncompressed.write_bytes(b"uncompressed")
    diff.write_bytes(b"diff")
    ground_truth.write_bytes(b"ground_truth")
    report.add_view_comparison(
        index=0,
        name="0000",
        dataset_path=None,
        images={
            "compressed": compressed,
            "uncompressed": uncompressed,
            "diff": diff,
            "ground_truth": ground_truth,
        },
        metrics={
            "compressed": {"psnr": 28.1234},
            "uncompressed": {"psnr": 29.4321},
        },
        elapsed={"compressed": 0.02, "uncompressed": 0.03},
    )
    report.update_metric_summary("uncompressed", {"psnr": 29.4321})
    report.update_metric_summary("compressed", {"psnr": 28.1234})
    metrics_csv = assets_root / "view_metrics.csv"
    metrics_csv.write_text("variant,psnr\n", encoding="utf-8")
    report.set_view_metrics_csv(metrics_csv)
    report.add_warning("Example warning")

    html = render_html_report(
        report,
        input_path=SAMPLE_INPUT,
        output_path=output_dir,
        asset_prefix="assets",
    )

    assert "<h1>ffsplat report — SOG-web-png</h1>" in html
    assert "Performance Timeline" in html
    assert "Size Breakdown" in html
    assert "Transform Diagnostics" in html
    assert "codebook_quantize:" in html
    assert "opacities → opacities_labels" in html
    assert "Code usage histogram" in html
    assert "Codebook values" in html
    assert "Per-component stats" in html
    assert 'class="component-chip"' in html
    assert "--chip-color: #ff5a5f" in html
    assert "View Comparisons" in html
    assert "Example warning" in html
    assert "assets/compressed/view_0000.png" in html
    assert 'class="plotly-chart"' in html
    assert 'class="plotly-scale-toggle"' in html
    assert "Plotly.newPlot" in html
    assert 'data-scale="log"' in html
    assert 'data-scale="symlog"' in html
    assert "opacities_labels.png" in html
    assert "Total clusters" in html
    assert 'class="size-table timeline-table"' in html
    assert "progress-fill category-compute" in html
    assert "progress-fill category-io" in html
    assert "cluster: means → means_clusters" in html
    assert "simple_quantize:" in html
    assert "uncompressed (baseline)" in html
    assert 'class="metric-delta direction-down">-1.3087' in html
    assert 'class="view-stage"' in html
    assert 'data-hover-sequence="uncompressed,diff,ground_truth"' in html
    assert 'data-hover-variant="uncompressed"' in html
    assert 'data-variant="ground_truth"' in html
    assert 'label">Ground Truth<' in html
    assert "Hover to compare against the uncompressed render." in html

    destination = tmp_path / "html_report"
    html_path = write_html_report(
        report=report,
        destination=destination,
        input_path=SAMPLE_INPUT,
        output_path=output_dir,
        description="convert-SOG-web-png",
    )
    assert html_path is not None
    assert html_path.parent == destination
    saved = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in saved
    assert "Grouped Timings" in saved
    assert "Timing CSV" in saved
    timing_csvs = list(destination.glob("*-timings.csv"))
    assert len(timing_csvs) == 1
    timing_csv = timing_csvs[0].read_text(encoding="utf-8")
    assert "timing_label" in timing_csv
    assert "cluster: means" in timing_csv
    # Assets folder now uses timestamped name to avoid conflicts
    assets_dirs = list(destination.glob("assets-*"))
    assert len(assets_dirs) == 1
    assets_dir = assets_dirs[0]
    assert assets_dir.exists()
    assert (assets_dir / "compressed" / "view_0000.png").exists()

    destination_default = tmp_path / "html_report_default"
    html_path_default = write_html_report(
        report=report,
        destination=destination_default,
        input_path=SAMPLE_INPUT,
        output_path=output_dir,
    )
    assert html_path_default is not None
    assert html_path_default.parent == destination_default
    assert html_path_default.name.endswith("-SOG-web-png.html")


def test_render_html_report_uses_container_sizes(tmp_path: Path) -> None:
    report_root = tmp_path / "report_root"
    report = ReportContext(
        profile="test-profile",
        profile_version="1.0",
        output_path=str(report_root),
        level="stats",
    )

    report.add_artifact(path=Path("means.png"), bytes_size=1, field="positions", kind="image/png")
    report.add_artifact(path=Path("meta.json"), bytes_size=2, field=None, kind="meta")

    storage = TensorByteStorage()
    container = SceneContainer(storage)
    container.set("means.png", torch.ones(2000, dtype=torch.uint8))
    container.set("meta.json", torch.ones(1000, dtype=torch.uint8))

    html = render_html_report(
        report,
        input_path=None,
        output_path=None,
        container=container,
    )

    assert "Size Breakdown" in html
    assert "2.0 KB" in html
    assert "1.0 KB" in html
    assert "66.7%" in html


def test_reuse_dataset_evaluation_stats_mode_keeps_metrics(tmp_path: Path) -> None:
    """Stats-mode reports reuse the metrics of a finished evaluation and copy no render assets."""
    report = ReportContext(
        profile="Test",
        profile_version="1.0",
        output_path=str(tmp_path / "reports"),
        level="stats",
    )

    baseline_sample = ViewSample(
        index=0,
        name="view_0000",
        dataset_path=None,
        metrics={"psnr": 1.0},
        render_path=None,
        elapsed_seconds=0.1,
    )
    compressed_sample = ViewSample(
        index=0,
        name="view_0000",
        dataset_path=None,
        metrics={"psnr": 0.9},
        render_path=None,
        elapsed_seconds=0.1,
    )
    baseline_run = EvaluationRun(
        variant="uncompressed",
        per_view=[baseline_sample],
        mean_metrics={"psnr": 1.0},
        mean_elapsed_seconds=0.1,
        assets_dir=None,
    )
    compressed_run = EvaluationRun(
        variant="compressed",
        per_view=[compressed_sample],
        mean_metrics={"psnr": 0.9},
        mean_elapsed_seconds=0.1,
        assets_dir=None,
    )

    precomputed_root = tmp_path / "pre_assets"
    precomputed_root.mkdir()
    precomputed_csv = precomputed_root / "view_metrics.csv"
    precomputed_csv.write_text("variant,index,psnr\nuncompressed,0,1.0\n", encoding="utf-8")

    payload = convert_cli.EvaluationPayload(
        runs=[baseline_run, compressed_run],
        assets_root=precomputed_root,
        metrics_csv=precomputed_csv,
    )

    target_root = tmp_path / "target_assets"

    result = convert_cli._reuse_dataset_evaluation(
        payload=payload,
        report=report,
        target_assets_root=target_root,
        input_path=tmp_path / "input.ply",
        output_path=tmp_path / "output_dir",
        baseline_container=None,
        output_container=None,
    )

    assert "uncompressed" in report.metric_summary
    assert "compressed" in report.metric_summary
    assert report.assets_root == str(target_root)
    assert result.metrics_csv is not None and result.metrics_csv.exists()
    assert result.metrics_csv.parent == target_root
    assert not any((target_root / subdir).exists() for subdir in ("compressed", "uncompressed", "diff", "ground_truth"))
    assert all(sample.render_path is None for run in result.runs for sample in run.per_view)
