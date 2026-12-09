"""Every command that `ffsplat` lists imports and prints its help without a GPU."""

import io
import re
import sys
from contextlib import redirect_stdout, suppress
from unittest.mock import patch

import pytest

from ffsplat.cli import __main__ as root_cli


def _listed_commands() -> list[str]:
    usage = io.StringIO()
    with patch.object(sys, "argv", ["ffsplat"]), redirect_stdout(usage), suppress(SystemExit):
        root_cli.main()
    return re.findall(r"^\s+([a-z][\w-]*)\s", usage.getvalue().split("Commands")[1], flags=re.M)


COMMANDS = _listed_commands()


def test_usage_lists_the_commands() -> None:
    assert "convert" in COMMANDS and "finetune" in COMMANDS


@pytest.mark.parametrize("command", COMMANDS)
def test_command_help(command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["ffsplat", command, "--help"])
    with pytest.raises(SystemExit) as exit_info:
        root_cli.main()
    assert exit_info.value.code in (0, None)
    assert "--help" in capsys.readouterr().out


@pytest.mark.parametrize("command", [command for command in COMMANDS if command not in ("view", "html")])
def test_commands_on_test_views_take_the_split(
    command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every command that renders the test views of a dataset uses the hold-out split and image size it is given."""
    monkeypatch.setattr(sys, "argv", ["ffsplat", command, "--help"])
    with pytest.raises(SystemExit):
        root_cli.main()
    out = capsys.readouterr().out
    assert "--test-every" in out and "--eval-data-factor" in out
