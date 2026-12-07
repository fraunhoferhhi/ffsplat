from __future__ import annotations

"""Jinja2 environment helpers for ffsplat reporting."""

from functools import lru_cache
from typing import Any

from jinja2 import Environment, PackageLoader, select_autoescape


@lru_cache(maxsize=1)
def _environment() -> Environment:
    env = Environment(
        loader=PackageLoader("ffsplat.reports", "templates"),
        autoescape=select_autoescape(enabled_extensions=("html", "j2"), default=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env


def build_html_document(context: dict[str, Any]) -> str:
    """Render the complete HTML report using the Jinja2 templates."""

    template = _environment().get_template("report.html.j2")
    return template.render(**context)


# ---------------------------------------------------------------------------
def build_compare_document(context: dict[str, Any]) -> str:
    template = _environment().get_template("compare_summary.html.j2")
    return template.render(**context)


def build_visual_parity_document(context: dict[str, Any]) -> str:
    template = _environment().get_template("visual_parity.html.j2")
    return template.render(**context)
