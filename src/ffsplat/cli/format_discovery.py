"""The names of the bundled formats, the check of --output-format and the help of --input-format."""

from __future__ import annotations

import importlib.resources
from argparse import ArgumentParser
from pathlib import Path


def discover_output_formats() -> list[str]:
    """Return the format names from ``ffsplat.conf.format/*.yaml``: SOG-XT first, then by name."""
    files = importlib.resources.files("ffsplat.conf.format").iterdir()
    names = [entry.name.removesuffix(".yaml") for entry in files if entry.name.endswith(".yaml")]
    return sorted(names, key=lambda name: (name != "SOG-XT", name.lower()))


def check_output_format(parser: ArgumentParser, value: str) -> None:
    """Fail the parse unless *value* names a bundled format or an existing format YAML file (a modified format)."""
    formats = discover_output_formats()
    if value not in formats and not (value.endswith(".yaml") and Path(value).is_file()):
        parser.error(f"--output-format {value}: neither a bundled format ({', '.join(formats)}) nor a YAML file")


INPUT_FORMAT_HELP = (
    "Format of --input: 3DGS-INRIA.ply (a ply without higher SH bands is read as 3DGS-INRIA-nosh.ply), "
    "SOG-XT (a .sog-xt file or a folder with meta.json) or smurfx (a folder with container_meta.yaml, as the other "
    "ffsplat formats write). Inferred from --input when omitted."
)
OUTPUT_FORMAT_HELP = f"a bundled format ({', '.join(discover_output_formats())}) or the path to a format YAML file"
