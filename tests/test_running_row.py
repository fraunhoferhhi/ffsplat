"""The progress row that `compare` and `sweep` draw on a terminal while a variant is encoded and evaluated."""

import io
import threading
from typing import Any

import pytest

from ffsplat.cli import benchmark


def _run_in_thread(monkeypatch: pytest.MonkeyPatch, fake_encode: Any) -> dict[str, Any]:
    """Call the waiting function in a thread with a timeout, so a test that would hang fails instead."""
    monkeypatch.setattr(benchmark, "encode_and_evaluate", fake_encode)
    progress = benchmark._ProgressTable(formats=["SOG-XT"], metrics=[], total=1, color=False)
    outcome: dict[str, Any] = {}

    def call() -> None:
        try:
            outcome["result"] = benchmark.encode_and_evaluate_with_running_row(
                progress=progress, index="1/1", out=io.StringIO(), table_width=None, label="SOG-XT"
            )
        except Exception as error:
            outcome["error"] = error

    caller = threading.Thread(target=call, daemon=True)
    caller.start()
    caller.join(timeout=10)
    assert not caller.is_alive(), "the progress row kept waiting after the worker had ended"
    return outcome


def test_running_row_returns_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = _run_in_thread(monkeypatch, lambda **kwargs: kwargs["label"])
    assert outcome == {"result": "SOG-XT"}


def test_running_row_raises_the_worker_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(**_: Any) -> None:
        raise FileExistsError("variant directory exists")

    outcome = _run_in_thread(monkeypatch, fail)
    assert isinstance(outcome.get("error"), FileExistsError)
