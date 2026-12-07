from __future__ import annotations

import csv
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class AblationRow:
    variant: str
    variant_label: str
    ablation_kind: str
    step_id: str
    size_bytes: int
    psnr: float
    ssim: float
    lpips: float


def _parse_int(text: str) -> int:
    return int(float(text))


def _parse_float(text: str) -> float:
    return float(text)


def load_ablation_csv(path: Path) -> list[AblationRow]:
    rows: list[AblationRow] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            if not raw.get("lpips"):
                raise ValueError(
                    f"{path} has no LPIPS values (ablate-format ran with --no-lpips); the table needs them"
                )
            rows.append(
                AblationRow(
                    variant=str(raw["variant"]),
                    variant_label=str(raw["variant_label"]),
                    ablation_kind=str(raw.get("ablation_kind", "")),
                    step_id=str(raw.get("step_id", "")),
                    size_bytes=_parse_int(str(raw["size_bytes"])),
                    psnr=_parse_float(str(raw["psnr"])),
                    ssim=_parse_float(str(raw["ssim"])),
                    lpips=_parse_float(str(raw["lpips"])),
                )
            )
    return rows


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _fmt_psnr(value: float) -> str:
    return f"{value:.4f}"


def _fmt_prob(value: float) -> str:
    return f"{value:.5f}"


def _fmt_psnr_diff(diff: float) -> str:
    return f"{diff:+.4f}"


def _fmt_prob_diff(diff: float) -> str:
    return f"{diff:+.5f}"


def _diff_color(*, diff: float, higher_is_better: bool) -> str:
    if abs(diff) < 1e-12:
        return "DiffGray"
    improved = diff > 0 if higher_is_better else diff < 0
    return "DiffGreen" if improved else "DiffRed"


def _colorize(color: str, value: str) -> str:
    return rf"\textcolor{{{color}}}{{{value}}}"


def _resolve_reference_row(rows: list[AblationRow]) -> AblationRow:
    candidates = [row for row in rows if row.step_id.startswith("SOG-XT") and row.ablation_kind in {"ladder", "loo"}]
    ladder_candidates = [row for row in candidates if row.ablation_kind == "ladder"]
    if ladder_candidates:
        candidates = ladder_candidates

    if not candidates:
        raise ValueError("Expected a SOG-XT reference row in the ablation CSV.")

    fullish = [row for row in candidates if "full" in row.variant_label.lower()]
    if fullish:
        return fullish[-1]
    return candidates[-1]


def build_loo_latex_table(
    *,
    rows: list[AblationRow],
    label_width_cm: float = 5.5,
    rename_reference: str = "SOG-XT (Full Pipeline)",
) -> str:
    reference = _resolve_reference_row(rows)
    loo_rows = [row for row in rows if row.ablation_kind == "loo"]
    loo_rows = sorted(loo_rows, key=lambda row: row.size_bytes, reverse=True)
    ordered = [reference, *loo_rows]

    def display_label(row: AblationRow) -> str:
        if row is reference:
            return rename_reference
        label = row.variant_label
        if label.startswith("LOO: "):
            label = label[len("LOO: ") :]
        lowered = label.lower()
        if lowered.startswith("disable "):
            label = label[len("disable ") :]
        if label.startswith("w/o "):
            return label
        return f"w/o {label}"

    lines: list[str] = []

    ref_mb = reference.size_bytes / 1_000_000.0
    lines.extend([
        r"\documentclass{article}",
        r"\usepackage[margin=1in]{geometry}",
        r"\usepackage{booktabs}",
        r"\usepackage[table]{xcolor}",
        r"\usepackage{array}",
        r"\usepackage{adjustbox}",
        r"\usepackage{makecell}",
        r"\definecolor{DiffGreen}{HTML}{16A34A}",
        r"\definecolor{DiffRed}{HTML}{DC2626}",
        r"\definecolor{DiffGray}{HTML}{6B7280}",
        r"\begin{document}",
        r"\thispagestyle{empty}",
        r"\begin{table*}[!htb]",
        r"\begin{adjustbox}{width=10.5cm,center}",
        r"% Start the alternating color logic at index 1",
        r"\rowcolors{1}{gray!25}{white}",
        "",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        rf"\begin{{tabular}}{{p{{{label_width_cm:.1f}cm}} r r r r r}}",
        r"\hiderowcolors % Turn colors OFF for the headers and baseline row",
        r"\toprule",
        r"& & \multicolumn{4}{c}{\textbf{Effect of Leaving Feature Out}} \\",
        r"\cmidrule(lr){3-6}",
        r"& Size [MB] & \makecell[r]{$\Delta$ Size [Bytes] $\downarrow$} & \makecell[r]{$\Delta$ PSNR $\uparrow$} & \makecell[r]{$\Delta$ SSIM $\uparrow$} & \makecell[r]{$\Delta$ LPIPS $\downarrow$} \\",
        r"\cmidrule(lr){2-6}",
        rf"\textbf{{{_latex_escape(display_label(reference))}}} & {ref_mb:.3f} & ({reference.size_bytes:,d}) & ({_fmt_psnr(reference.psnr)}) & ({_fmt_prob(reference.ssim)}) & ({_fmt_prob(reference.lpips)}) \\",
        r"\midrule",
        r"\showrowcolors % Turn colors back ON",
        r"\noalign{\global\rownum=1} % Hard-reset the counter so THIS row is strictly row 1 (gray)",
    ])

    for row in ordered:
        if row is reference:
            continue

        size_diff = row.size_bytes - reference.size_bytes
        psnr_diff = row.psnr - reference.psnr
        ssim_diff = row.ssim - reference.ssim
        lpips_diff = row.lpips - reference.lpips

        label = _latex_escape(display_label(row))
        size_mb = row.size_bytes / 1_000_000.0
        size_color = _diff_color(diff=float(size_diff), higher_is_better=False)
        psnr_color = _diff_color(diff=psnr_diff, higher_is_better=True)
        ssim_color = _diff_color(diff=ssim_diff, higher_is_better=True)
        lpips_color = _diff_color(diff=lpips_diff, higher_is_better=False)

        size_delta = _colorize(size_color, f"{size_diff:+,d}")
        psnr_delta = _colorize(psnr_color, _fmt_psnr_diff(psnr_diff))
        ssim_delta = _colorize(ssim_color, _fmt_prob_diff(ssim_diff))
        lpips_delta = _colorize(lpips_color, _fmt_prob_diff(lpips_diff))

        lines.append(rf"{label} & {size_mb:.3f} & {size_delta} & {psnr_delta} & {ssim_delta} & {lpips_delta} \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{adjustbox}",
        r"\end{table*}",
        r"\end{document}",
    ])
    return "\n".join(lines) + "\n"


def write_loo_latex_table(
    *,
    csv_path: Path,
    tex_path: Path,
    label_width_cm: float = 5.5,
) -> None:
    rows = load_ablation_csv(csv_path)
    tex = build_loo_latex_table(rows=rows, label_width_cm=label_width_cm)
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text(tex, encoding="utf-8")


def render_pdf_if_available(*, tex_path: Path) -> Path | None:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        return None
    subprocess.run(  # noqa: S603
        [
            pdflatex,
            "-interaction=nonstopmode",
            "-halt-on-error",
            "-output-directory",
            str(tex_path.parent),
            str(tex_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tex_path.with_suffix(".pdf")
