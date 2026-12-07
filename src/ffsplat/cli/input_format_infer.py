from __future__ import annotations

from pathlib import Path

from ..coding.scene_decoder import infer_input_format


def resolve_input_format(
    *,
    input_path: Path,
    input_format: str | None,
    verbose: bool,
    quiet: bool = False,
) -> str | None:
    if input_format is not None:
        return input_format

    inferred = infer_input_format(input_path)
    if inferred is not None and verbose and not quiet:
        print(f"Assumed --input-format {inferred} for {input_path}.")
    return inferred
