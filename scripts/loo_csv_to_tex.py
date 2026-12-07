from __future__ import annotations

import argparse
from pathlib import Path

from ffsplat.tools.ablation_latex import render_pdf_if_available, write_loo_latex_table


def _newest_run_csv(output_root: Path) -> Path:
    candidates = sorted(output_root.glob("run_*/ablation.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No run_*/ablation.csv found under: {output_root}")
    return candidates[0]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a LOO ablation CSV into a LaTeX table (and PDF if possible). "
        "The SOG-XT (full pipeline) reference row is auto-detected (step id starting with SOG-XT)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--csv", type=Path, help="Path to an ablation.csv produced by `ffsplat ablate-format`.")
    group.add_argument(
        "--ablation-output",
        type=Path,
        help="Ablation output root containing run_*/ablation.csv (uses newest run).",
    )
    parser.add_argument(
        "--tex-path",
        type=Path,
        default=None,
        help="Where to write the LaTeX file (default: <csv>.tex).",
    )
    parser.add_argument("--no-pdf", action="store_true", help="Do not attempt to compile a PDF.")
    parser.add_argument("--label-width-cm", type=float, default=5.5, help="Width of the variant label column.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    csv_path = args.csv if args.csv is not None else _newest_run_csv(args.ablation_output)

    tex_path = args.tex_path or csv_path.with_suffix(".tex")
    write_loo_latex_table(csv_path=csv_path, tex_path=tex_path, label_width_cm=float(args.label_width_cm))

    if not bool(args.no_pdf):
        render_pdf_if_available(tex_path=tex_path)


if __name__ == "__main__":
    main()
