"""HTML summary page of a fine-tuning run (`ffsplat finetune`)."""

from __future__ import annotations

import json
from pathlib import Path

from ..storage import ingest_container, tensor_to_bytes
from .context import ReportContext
from .evaluation import save_diff_image
from .html import generate_html_report
from .timings import write_timing_csv


def write_finetune_summary_html(
    *, output_dir: Path, input_path: Path, stats_dir: Path, timing_report: ReportContext | None
) -> None:
    """HTML summary of a fine-tuning run: the container at step 0 vs the final one, with the timing table.

    Reads the `val_step*.json` and `val_sog_xt_run_step*.json` files the trainer wrote to `stats_dir`;
    `input_path` is the .ply file or container directory the run started from.
    """
    input_files = [p for p in input_path.rglob("*") if p.is_file()] if input_path.is_dir() else [input_path]
    input_size_bytes = sum(p.stat().st_size for p in input_files)

    step_stats: list[tuple[int, dict]] = []
    for path in sorted(stats_dir.glob("val_step*.json")):
        step = int(path.stem.removeprefix("val_step"))
        with open(path) as f:
            payload = json.load(f)
        step_stats.append((step, payload))
    step_stats.sort(key=lambda item: item[0])

    step0_stats = next((payload for step, payload in step_stats if step == 0), None)
    if step0_stats is None:
        raise ValueError("--summary-html needs the evaluation at step 0, but no stats file was found for step 0.")

    final_step, final_stats = max(step_stats, key=lambda item: item[0])
    container_path = str(final_stats["sog_xt_path"])
    container_root = Path(container_path)
    container_file_sizes = dict(final_stats["sog_xt_file_sizes"])

    step0_sogxt_run_path = stats_dir / f"val_sog_xt_run_step{0:06d}.json"
    final_sogxt_run_path = stats_dir / f"val_sog_xt_run_step{final_step:06d}.json"
    if not step0_sogxt_run_path.exists():
        raise ValueError("--summary-html needs the SOG-XT per-view outputs at step 0.")
    if not final_sogxt_run_path.exists():
        raise ValueError("--summary-html needs the SOG-XT per-view outputs at the final evaluation step.")

    with open(step0_sogxt_run_path) as f:
        step0_run = json.load(f)
    with open(final_sogxt_run_path) as f:
        final_run = json.load(f)

    def _format_bytes(value: int) -> str:
        units = ["B", "KB", "MB", "GB", "TB"]
        size = float(value)
        unit = units[0]
        for next_unit in units[1:]:
            if size < 1000.0:
                break
            size /= 1000.0
            unit = next_unit
        return f"{size:.1f} {unit}"

    def _mb(value: int) -> float:
        return float(value) / 1_000_000.0

    assets_dir = output_dir / "finetune_summary_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    container = ingest_container(container_root)  # a ZIP or a folder
    displayable_exts = {".png": "PNG", ".webp": "WEBP", ".avif": "AVIF", ".jpeg": "JPEG", ".jpg": "JPEG"}
    for key, size in container_file_sizes.items():
        if not isinstance(key, str) or not isinstance(size, int | float):
            continue
        if Path(key).suffix.lower() not in displayable_exts:
            continue
        dst = assets_dir / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(tensor_to_bytes(container.get(key, device="cpu")))

    report = timing_report or ReportContext(
        profile="fine_tune",
        profile_version="1",
        output_path=str(container_root),
        level="full",
    )
    report.output_path = str(container_root)
    report._output_root = container_root
    report.set_assets_root(assets_dir)

    def sogxt_field_for_key(key: str) -> str | None:
        stem = Path(key).stem
        if stem in {"active_mask", "container_meta", "meta"}:
            return None
        if stem in {"quaternions_tiled", "quaternions_residual"}:
            return "quaternions"
        return stem

    for key, size in container_file_sizes.items():
        if not isinstance(key, str) or not isinstance(size, int | float):
            continue
        ext = Path(key).suffix.lower()
        match ext:
            case ".png":
                kind = "image/png"
            case ".webp":
                kind = "image/webp"
            case ".avif":
                kind = "image/avif"
            case ".jpeg" | ".jpg":
                kind = "image/jpeg"
            case _:
                kind = "meta"
        report.add_artifact(path=Path(key), bytes_size=int(size), field=sogxt_field_for_key(key), kind=kind)

    def _coerce_views(run: dict) -> dict[int, dict]:
        per_view = run.get("per_view") or []
        views: dict[int, dict] = {}
        for sample in per_view:
            index = int(sample["index"])
            views[index] = sample
        return views

    base_views = _coerce_views(step0_run)
    comp_views = _coerce_views(final_run)

    before_variant = "before_compressed"
    after_variant = "after_saved"
    diff_dir = assets_dir / "diff"
    gt_dir = assets_dir / "ground_truth"
    before_dir = assets_dir / before_variant
    after_dir = assets_dir / after_variant
    diff_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    before_dir.mkdir(parents=True, exist_ok=True)
    after_dir.mkdir(parents=True, exist_ok=True)

    for index, base in base_views.items():
        comp = comp_views.get(index)
        if comp is None:
            continue
        base_src = Path(str(base["render_path"]))
        comp_src = Path(str(comp["render_path"]))
        base_dst = before_dir / f"{index:04d}_{base_src.name}"
        comp_dst = after_dir / f"{index:04d}_{comp_src.name}"
        base_dst.write_bytes(base_src.read_bytes())
        comp_dst.write_bytes(comp_src.read_bytes())

        diff_path = diff_dir / f"diff_{index:04d}.png"
        save_diff_image(base_dst, comp_dst, diff_path)

        gt_path: Path | None = None
        dataset_path = base.get("dataset_path") or comp.get("dataset_path")
        if dataset_path:
            src = Path(str(dataset_path))
            dst = gt_dir / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
            gt_path = dst

        report.add_view_comparison(
            index=index,
            name=str(base.get("name") or comp.get("name") or f"view_{index:04d}"),
            dataset_path=Path(str(dataset_path)) if dataset_path else None,
            images={
                before_variant: base_dst,
                after_variant: comp_dst,
                "diff": diff_path,
                "ground_truth": gt_path,
            },
            metrics={
                before_variant: dict(base.get("metrics") or {}),
                after_variant: dict(comp.get("metrics") or {}),
            },
            elapsed={
                before_variant: float(base.get("elapsed_seconds") or 0.0),
                after_variant: float(comp.get("elapsed_seconds") or 0.0),
            },
        )

    step0_sogxt = dict(step0_stats["sog_xt"])
    final_sogxt = dict(final_stats["sog_xt"])
    report.update_metric_summary(
        before_variant,
        {
            "psnr": float(step0_sogxt.get("psnr", float("nan"))),
            "ssim": float(step0_sogxt.get("ssim", float("nan"))),
            "lpips": float(step0_sogxt.get("lpips", float("nan"))),
            "size_bytes": int(step0_sogxt.get("container_size_bytes", 0) or 0),
        },
    )
    report.update_metric_summary(
        after_variant,
        {
            "psnr": float(final_sogxt.get("psnr", float("nan"))),
            "ssim": float(final_sogxt.get("ssim", float("nan"))),
            "lpips": float(final_sogxt.get("lpips", float("nan"))),
            "size_bytes": int(final_sogxt.get("container_size_bytes", 0) or 0),
        },
    )
    report.finish()

    eval_rows: list[dict[str, object]] = []
    base_row: dict[str, object] | None = None
    for step, payload in step_stats:
        sogxt = payload.get("sog_xt")
        if sogxt is None:
            continue
        sogxt_dict = dict(sogxt)
        size_bytes = int(sogxt_dict.get("container_size_bytes", 0) or 0)
        ratio = float(input_size_bytes) / float(size_bytes) if size_bytes > 0 else float("nan")
        size_mb = _mb(size_bytes)
        size_display = f"{size_mb:.3f} MB ({size_bytes:,} bytes)"
        psnr, ssim, lpips = (float(sogxt_dict[key]) for key in ("psnr", "ssim", "lpips"))
        row: dict[str, object] = {
            "step": int(step),
            "is_baseline": step == 0,
            "size_bytes": size_bytes,
            "size_display": size_display,
            "psnr": f"{psnr:.4f}",
            "psnr_sort": psnr,
            "ssim": f"{ssim:.4f}",
            "ssim_sort": ssim,
            "lpips": f"{lpips:.4f}",
            "lpips_sort": lpips,
            "input_ratio": f"{ratio:.2f}:1" if ratio == ratio else "—",
            "input_ratio_sort": ratio if ratio == ratio else None,
            "size_mb_sort": size_mb if size_mb == size_mb else None,
        }
        if step == 0:
            base_row = row
        eval_rows.append(row)

    def _delta(
        *,
        baseline: float | None,
        current: float | None,
        precision: int,
        higher_is_better: bool,
        abs_tol: float = 5e-4,
    ) -> tuple[bool, str | None, str]:
        if baseline is None or current is None:
            return (False, None, "flat")
        delta_value = float(current) - float(baseline)
        if abs(delta_value) <= abs_tol:
            direction = "flat"
        else:
            improved = (delta_value > 0 and higher_is_better) or (delta_value < 0 and not higher_is_better)
            direction = "up" if improved else "down"
        return (True, f"{delta_value:+.{precision}f}", direction)

    def _sort_float(row: dict[str, object], key: str) -> float | None:
        value = row.get(key)
        return float(value) if isinstance(value, int | float) else None

    if base_row is not None:
        base_psnr_f = _sort_float(base_row, "psnr_sort")
        base_ssim_f = _sort_float(base_row, "ssim_sort")
        base_lpips_f = _sort_float(base_row, "lpips_sort")
        base_ratio_f = _sort_float(base_row, "input_ratio_sort")
        base_size_f = _sort_float(base_row, "size_mb_sort")

        for row in eval_rows:
            if row.get("is_baseline"):
                row.update({
                    "size_show_delta": False,
                    "psnr_show_delta": False,
                    "ssim_show_delta": False,
                    "lpips_show_delta": False,
                    "input_ratio_show_delta": False,
                })
                continue

            size_ok, size_delta, size_dir = _delta(
                baseline=base_size_f,
                current=_sort_float(row, "size_mb_sort"),
                precision=3,
                higher_is_better=False,
            )
            psnr_ok, psnr_delta, psnr_dir = _delta(
                baseline=base_psnr_f,
                current=_sort_float(row, "psnr_sort"),
                precision=4,
                higher_is_better=True,
            )
            ssim_ok, ssim_delta, ssim_dir = _delta(
                baseline=base_ssim_f,
                current=_sort_float(row, "ssim_sort"),
                precision=4,
                higher_is_better=True,
            )
            lpips_ok, lpips_delta, lpips_dir = _delta(
                baseline=base_lpips_f,
                current=_sort_float(row, "lpips_sort"),
                precision=4,
                higher_is_better=False,
            )
            ratio_ok, ratio_delta, ratio_dir = _delta(
                baseline=base_ratio_f,
                current=_sort_float(row, "input_ratio_sort"),
                precision=2,
                higher_is_better=True,
                abs_tol=5e-3,
            )
            row.update({
                "size_show_delta": size_ok,
                "size_delta": size_delta,
                "size_delta_direction": size_dir,
                "psnr_show_delta": psnr_ok,
                "psnr_delta": psnr_delta,
                "psnr_delta_direction": psnr_dir,
                "ssim_show_delta": ssim_ok,
                "ssim_delta": ssim_delta,
                "ssim_delta_direction": ssim_dir,
                "lpips_show_delta": lpips_ok,
                "lpips_delta": lpips_delta,
                "lpips_delta_direction": lpips_dir,
                "input_ratio_show_delta": ratio_ok,
                "input_ratio_delta": ratio_delta,
                "input_ratio_delta_direction": ratio_dir,
            })

    note = (
        f"Baseline: step 0 · Final: step {final_step:,} · "
        f"Input: {_format_bytes(input_size_bytes)} ({input_size_bytes:,} bytes)"
    )
    out_html = output_dir / "finetune_summary.html"
    timing_csv = write_timing_csv(
        report=report,
        destination=output_dir / "finetune_summary-timings.csv",
        format_name="fine_tune",
    )

    image_entries: list[tuple[str, int]] = [
        (key, int(size))
        for key, size in container_file_sizes.items()
        if isinstance(key, str) and isinstance(size, int | float) and Path(key).suffix.lower() in displayable_exts
    ]
    image_entries.sort(key=lambda item: item[1], reverse=True)
    output_groups: list[dict[str, object]] = []
    for key, size in image_entries:
        ext = Path(key).suffix.lower()
        label = Path(key).stem
        output_groups.append({
            "label": label,
            "anchor": label,
            "images": [
                {
                    "path": f"{assets_dir.name}/{key}",
                    "size": f"{_mb(size):.3f} MB ({size:,} bytes)",
                    "alt": label,
                    "format": displayable_exts.get(ext, ext.lstrip(".").upper()),
                }
            ],
            "total_size": _format_bytes(size),
            "count": 1,
        })

    generate_html_report(
        report,
        out_html,
        input_path=input_path,
        output_path=container_root,
        assets_dir=assets_dir,
        extra_context={
            "finetune_eval_rows": eval_rows,
            "finetune_eval_note": note,
            "output_images": output_groups,
            "output_images_full_width": True,
            "timings_csv_href": timing_csv.name,
        },
    )
    print(f"Wrote HTML summary: {out_html}")
