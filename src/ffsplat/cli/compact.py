"""Compact an existing scene against a dataset."""

from __future__ import annotations

from ..compaction.compact import run_cli


def main() -> None:
    run_cli()


if __name__ == "__main__":
    main()
