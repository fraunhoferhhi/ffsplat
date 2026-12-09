"""Command-line interface for the codebook ablation runner."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..experiments.codebook_ablation import (
    ATTRIBUTE_CHOICES,
    DEFAULT_BASE_FORMAT,
    DEFAULT_K_VALUES,
    PROFILE_CHOICES,
    AblationConfig,
    get_profile_descriptor,
    run_codebook_ablation,
)
from .dataset_args import add_dataset_args
from .format_discovery import INPUT_FORMAT_HELP
from .input_format_infer import resolve_input_format


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run codebook quantization ablations using ffsplat")
    parser.add_argument("--input", type=Path, required=True, help="Input scene file or directory")
    parser.add_argument("--input-format", type=str, default=None, help=INPUT_FORMAT_HELP)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for sweep artifacts")
    add_dataset_args(parser)
    parser.add_argument(
        "--attributes",
        nargs="+",
        choices=ATTRIBUTE_CHOICES,
        default=None,
        help="Attributes to sweep (defaults to the full set for the selected base format)",
    )
    parser.add_argument(
        "--base-format",
        choices=PROFILE_CHOICES,
        default=DEFAULT_BASE_FORMAT,
        help="Base encoding format (controls the template YAML and attribute set)",
    )
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=list(DEFAULT_K_VALUES),
        help="Candidate K values for 1D codebooks (descending order recommended)",
    )
    parser.add_argument(
        "--quantizers",
        nargs="+",
        choices=("uniform", "lloyd"),
        default=["uniform", "lloyd"],
        help="Quantizer modes to evaluate",
    )
    parser.add_argument(
        "--inits",
        nargs="+",
        default=["random", "kmeans++"],
        help="Initialisation modes for Lloyd quantization",
    )
    parser.add_argument("--no-lpips", action="store_true", help="Skip LPIPS metric during evaluation.")
    parser.add_argument("--dreamsim", action="store_true", help="Also compute DreamSim (slow, downloads weights).")
    parser.add_argument(
        "--early-stop-drop",
        type=float,
        default=2.0,
        help="PSNR drop (in dB) that triggers pruning of smaller K values",
    )
    parser.add_argument(
        "--baseline-dirname",
        default="baseline",
        help="Folder name for baseline metrics",
    )
    parser.add_argument(
        "--summary-name",
        default="SUMMARY.jsonl",
        help="Summary file name",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Hide the progress log and the messages of the dataset reader and the decoder (results are still written).",
    )
    parser.add_argument("--verbose", action="store_true", help="Also log the K values skipped after pruning.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO)
    if args.verbose:
        logging.getLogger("ffsplat").setLevel(logging.DEBUG)

    input_format = resolve_input_format(input_path=args.input, input_format=args.input_format, verbose=False)
    if input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")
    profile_descriptor = get_profile_descriptor(args.base_format)
    if args.attributes is None:
        attributes = list(profile_descriptor.attribute_choices)
    else:
        invalid = sorted(set(args.attributes) - set(profile_descriptor.attribute_choices))
        if invalid:
            parser.error(f"Attributes {invalid} are not available for base format {args.base_format}")
        attributes = args.attributes

    cfg = AblationConfig(
        dataset_path=args.dataset_path,
        model_path=args.input,
        input_format=input_format,
        eval_data_factor=args.eval_data_factor,
        test_every=args.test_every,
        output_dir=args.output,
        attributes=attributes,
        k_values=args.k_values,
        quantizers=args.quantizers,
        init_modes=args.inits,
        base_format=args.base_format,
        measure_lpips=not args.no_lpips,
        measure_dreamsim=args.dreamsim,
        quiet=args.quiet,
        early_stop_drop=args.early_stop_drop,
        baseline_dirname=args.baseline_dirname,
        summary_name=args.summary_name,
    )
    run_codebook_ablation(cfg)


if __name__ == "__main__":
    main()
