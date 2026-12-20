from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import pytest


def _run_emit(hook_module: Any, fake_langfuse: Any, transcript: Path) -> int:
    config = hook_module.LangfuseConfig("public", "secret", "https://example.test", "user-1")
    return hook_module.emit_new_turns_from_transcript(
        fake_langfuse,
        config,
        "session-flush",
        transcript,
        flush_deferred_agent_turns=True,
    )


def _saved_state(isolated_hook_state: Path) -> dict:
    path = isolated_hook_state / "langfuse_state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _turn_roots(fake_langfuse: Any) -> int:
    return sum(1 for o in fake_langfuse.observations if o.name == "Conversational Turn")


def test_confirmed_flush_saves_progress(
    hook_module: Any,
    fixture_transcript_path: Any,
    fake_langfuse: Any,
    isolated_hook_state: Path,
) -> None:
    transcript = fixture_transcript_path("simple_turn")

    assert _run_emit(hook_module, fake_langfuse, transcript) == 1
    assert next(iter(_saved_state(isolated_hook_state).values()))["turn_count"] == 1


@pytest.mark.parametrize("failure", ["raises", "exporter_warning", "timeout"])
def test_unconfirmed_flush_keeps_progress_for_retry(
    hook_module: Any,
    fixture_transcript_path: Any,
    fake_langfuse: Any,
    isolated_hook_state: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """A flush the SDK cannot confirm must not mark the turn as sent.

    The old code saved progress before flushing, so a dropped flush lost the
    turn for good. Now the next firing sends it again.
    """
    transcript = fixture_transcript_path("simple_turn")
    release = threading.Event()

    def failing_flush() -> None:
        if failure == "raises":
            raise ConnectionError("langfuse unreachable")
        if failure == "exporter_warning":
            logging.getLogger("opentelemetry.sdk.trace.export").warning("Exception while exporting Span.")
        if failure == "timeout":
            release.wait(5)

    monkeypatch.setattr(hook_module, "FLUSH_TIMEOUT_S", 0.1)
    monkeypatch.setattr(fake_langfuse, "flush", failing_flush)
    try:
        assert _run_emit(hook_module, fake_langfuse, transcript) == 0
    finally:
        release.set()
    assert _saved_state(isolated_hook_state) == {}
    assert _turn_roots(fake_langfuse) == 1

    # Delivery works again: the same turn is sent and progress is saved.
    monkeypatch.setattr(fake_langfuse, "flush", lambda: None)
    assert _run_emit(hook_module, fake_langfuse, transcript) == 1
    assert _turn_roots(fake_langfuse) == 2
    assert next(iter(_saved_state(isolated_hook_state).values()))["turn_count"] == 1

    # Nothing new: the saved progress stops a third send.
    assert _run_emit(hook_module, fake_langfuse, transcript) == 0
    assert _turn_roots(fake_langfuse) == 2


def test_unrelated_warnings_do_not_block_saving(
    hook_module: Any,
    fixture_transcript_path: Any,
    fake_langfuse: Any,
    isolated_hook_state: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the OpenTelemetry logger tree counts as an export failure."""
    transcript = fixture_transcript_path("simple_turn")
    monkeypatch.setattr(fake_langfuse, "flush", lambda: logging.getLogger("langfuse").warning("unrelated"))

    assert _run_emit(hook_module, fake_langfuse, transcript) == 1
    assert next(iter(_saved_state(isolated_hook_state).values()))["turn_count"] == 1
