"""Run a format ablation ladder / leave-one-out study."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..experiments.format_ablation import AblationConfig, run_format_ablation
from ..utils.device import default_device
from .input_format_infer import resolve_input_format


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an ablation ladder for a format configuration.")
    parser.add_argument("--input", type=Path, required=True, help="Input scene file (e.g. 3DGS-INRIA .ply).")
    parser.add_argument("--input-format", type=str, default=None, help="Input format (default: inferred from --input).")
    parser.add_argument(
        "--dataset-path", type=Path, required=True, help="Dataset directory used for evaluation metrics."
    )
    parser.add_argument("--output", type=Path, required=True, help="Root output directory for ablation artifacts.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Ablation manifest YAML. Defaults to the bundled SOG-XT ladder, which builds the format up step by step; "
            "the paper's leave-one-out table is src/ffsplat/conf/ablation/SOG-XT-loo.yaml."
        ),
    )
    parser.add_argument(
        "--eval-data-factor",
        type=int,
        default=-1,
        help="COLMAP downsample factor. -1 enables auto-resize to max side=1600px (default: -1).",
    )
    parser.add_argument(
        "--test-every",
        type=int,
        default=8,
        help=(
            "Every N images there is a test image, as in compact/finetune (default: 8). "
            "COLMAP only: Blender datasets have their own test split."
        ),
    )
    parser.add_argument(
        "--device",
        type=str,
        default=default_device(),
        help="Device for encoding and evaluation (default: cuda if torch finds a GPU, else cpu); rendering needs cuda",
    )
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS metric during evaluation.")
    parser.add_argument("--dreamsim", action="store_true", help="Also compute DreamSim (slow, downloads weights).")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Where to write the summary CSV (default: <output>/ablation.csv).",
    )
    parser.add_argument("--quiet", action="store_true", help="Reduce dataset loading noise.")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="Logging verbosity.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)
    input_format = resolve_input_format(input_path=args.input, input_format=args.input_format, verbose=False)
    if input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    cfg = AblationConfig(
        input_path=args.input,
        input_format=input_format,
        dataset_path=args.dataset_path,
        output_root=args.output,
        manifest_path=args.manifest,
        eval_data_factor=int(args.eval_data_factor),
        test_every=args.test_every,
        device=args.device,
        compute_lpips=not bool(args.no_lpips),
        compute_dreamsim=bool(args.dreamsim),
        csv_path=args.csv_path,
        quiet=bool(args.quiet),
    )
    run_format_ablation(cfg)


if __name__ == "__main__":
    main()
