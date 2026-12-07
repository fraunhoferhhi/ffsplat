"""Pipeline pseudocode summarizer for HTML/markdown reports."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .context import ReportContext


@dataclass(slots=True)
class PseudocodeArtifact:
    """Container for the rendered pseudocode outputs."""

    code_block: str
    markdown: str


def _format_timestamp(value: datetime | None) -> str:
    if value is None:
        return "n/a"
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def build_pipeline_pseudocode(report: ReportContext, rows: list[dict[str, Any]]) -> PseudocodeArtifact | None:
    """Render the pipeline operations as a markdown + Python block."""

    pseudo_rows = [row for row in rows if str(row.get("pseudocode") or "").strip()]
    if not pseudo_rows:
        return None

    header_lines = [
        f"# Pipeline Pseudocode — {report.profile}",
        "",
        f"- Profile version: {report.profile_version}",
        f"- Report level: {report.level}",
        f"- Started: {_format_timestamp(report.started_at)}",
        f"- Finished: {_format_timestamp(report.finished_at)}",
        f"- Ops with pseudo-code: {len(pseudo_rows)}",
        "",
        "```python",
    ]
    code_lines: list[str] = []

    for row in pseudo_rows:
        idx = int(row.get("index", 0))
        op_type = str(row.get("op_type") or "unknown")
        elapsed = row.get("elapsed_display") or "? ms"
        description = row.get("description")
        code_lines.append(f"# [{idx:02d}] {op_type} ({elapsed})")
        if description:
            code_lines.append(f"# {description}")
        pseudo = str(row.get("pseudocode") or "").rstrip()
        code_lines.extend(pseudo.splitlines())
        code_lines.append("")

    if code_lines:
        while code_lines and not code_lines[-1].strip():
            code_lines.pop()
        code_lines.append("")

    markdown_lines = header_lines + code_lines + ["```", ""]
    code_block = "\n".join(line.rstrip() for line in code_lines if line is not None).strip()
    return PseudocodeArtifact(code_block=code_block, markdown="\n".join(markdown_lines))
