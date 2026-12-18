"""The note an OpenClaw session's next turn gets after Pathlayer stopped its run.

The recorder answers the ``agent_end`` of a run it stopped (enforcement on) with
``{"next_turn_note": ...}``; the reference plugin hands it to OpenClaw. These
tests pin when that answer exists, what it may contain, and that giving it
changes nothing that is recorded.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from pathlayer.adapters import openclaw_recorder
from pathlayer.adapters.openclaw_recorder import NEXT_TURN_NOTE_TTL_MS, OpenClawRunRecorder
from pathlayer.adapters.openclaw_resume import MAX_NOTE_CHARS, next_turn_note
from pathlayer.adapters.openclaw_run_store import RunStore

SECRET = "sk-" + "A1b2C3d4" * 4
ARG = f"/work/{SECRET}/TOP-SECRET-ARG.py"


def _ctx(run_id: str) -> dict[str, Any]:
    return {"runId": run_id, "sessionKey": "agent:main:s1", "agentId": "main"}


def _start(run_id: str) -> dict[str, Any]:
    return {"hook": "before_agent_run", "event": {"prompt": "fix"}, "ctx": _ctx(run_id)}


def _read(run_id: str, index: int) -> dict[str, Any]:
    return {
        "hook": "after_tool_call",
        "event": {
            "toolName": "read",
            "params": {"path": ARG},
            "result": "ok",
            "toolCallId": f"call-{index}",
            "runId": run_id,
        },
        "ctx": _ctx(run_id),
    }


def _end(run_id: str, **event: Any) -> dict[str, Any]:
    return {"hook": "agent_end", "event": {"success": True, **event}, "ctx": _ctx(run_id)}


def _ask(run_id: str, index: int) -> dict[str, Any]:
    return {
        "hook": "before_tool_call",
        "event": {"toolName": "read", "toolCallId": f"call-{index}", "runId": run_id},
        "ctx": _ctx(run_id),
    }


def _loop(recorder: OpenClawRunRecorder, run_id: str, *, blocked: int = 3) -> None:
    """A looping run: 8 identical reads reach the STOP, then ``blocked`` calls are asked about."""
    recorder.process_payload(_start(run_id))
    for index in range(8):
        recorder.process_payload(_read(run_id, index))
    for index in range(100, 100 + blocked):
        answer = recorder.decision(_ask(run_id, index))
        assert answer is None or answer["block"] is True  # a passive recorder never blocks


def _snapshot(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text(encoding="utf-8", errors="replace")
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix not in {".db", ".db-wal", ".db-shm"} and p.name != "gate.jsonl"
    }


def _note(answer: dict[str, Any] | None) -> dict[str, Any]:
    assert answer is not None
    note: dict[str, Any] = answer["next_turn_note"]
    return note


def test_a_stopped_enforced_run_answers_its_end_with_a_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-a")
    end = _end("run-a")
    recorder.process_payload(end)

    note = _note(recorder.decision(end))

    assert note["idempotencyKey"] == "pathlayer:run-a"
    assert note["ttlMs"] == NEXT_TURN_NOTE_TTL_MS
    text = note["text"]
    assert text.startswith("Pathlayer stopped your previous run: ")
    assert "Do not repeat the same tool call unchanged" in text
    assert "report" in text.lower() or "tell the user" in text.lower()
    assert len(text) <= MAX_NOTE_CHARS < 1024
    assert "blocked tool calls after the stop" in text
    assert "tool call(s)" not in text  # no count: it is not final at the first block
    assert "proven" not in text and "unproven" not in text


def test_the_note_carries_no_raw_argument_and_no_secret(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-a")
    end = _end("run-a")
    recorder.process_payload(end)

    text = _note(recorder.decision(end))["text"]

    for leaked in (SECRET, "TOP-SECRET-ARG", "/work/"):
        assert leaked not in text


def test_a_passive_recorder_gives_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=False)
    _loop(recorder, "run-a")
    end = _end("run-a")
    recorder.process_payload(end)
    assert recorder.decision(end) is None


def test_a_healthy_run_gives_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.process_payload(_start("run-h"))
    recorder.process_payload(_read("run-h", 0))
    end = _end("run-h")
    recorder.process_payload(end)
    assert recorder.decision(end) is None


def test_an_error_that_pathlayer_did_not_cause_gives_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.process_payload(_start("run-e"))
    recorder.process_payload(_read("run-e", 0))
    end = _end("run-e", success=False, error="Context overflow")
    recorder.process_payload(end)
    recorder.process_payload(_start("run-next"))  # supersedes: the error is the run's end
    assert recorder.decision(end) is None


def test_a_stop_that_blocked_no_call_gives_no_note(tmp_path: Path) -> None:
    """Pathlayer decided to stop but never blocked anything: nothing blocked the model."""
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-n", blocked=0)
    end = _end("run-n")
    recorder.process_payload(end)
    manifest = RunStore(recorder.runs_root).resolve_run("run-n")
    assert manifest is not None and manifest.read_manifest()["outcome"] == "stopped"
    assert recorder.decision(end) is None


@pytest.mark.parametrize(
    "event",
    [
        {"success": False},
        {"success": False, "error": "rate limited"},
        {"messages": [{"role": "assistant", "stopReason": "error", "errorMessage": "overloaded"}]},
    ],
    ids=["success-false", "error", "stop-reason-error"],
)
def test_a_stopped_run_whose_end_failed_gets_the_note_without_changing_its_state(
    tmp_path: Path, event: dict[str, Any]
) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-r")
    end = _end("run-r", **event)
    recorder.process_payload(end)
    run = RunStore(recorder.runs_root).resolve_run("run-r")
    assert run is not None and run.read_manifest()["status"] == "awaiting_retry"
    before = _snapshot(tmp_path)

    note = _note(recorder.decision(end))

    assert note["idempotencyKey"] == "pathlayer:run-r"
    assert note["text"].startswith("Pathlayer stopped your previous run: ")
    assert "blocked tool calls after the stop" in note["text"]
    assert SECRET not in note["text"] and "TOP-SECRET-ARG" not in note["text"]
    assert _snapshot(tmp_path) == before
    assert run.read_manifest()["status"] == "awaiting_retry"
    # The run's later end carries the same key: OpenClaw dedups it while pending.
    recorder.process_payload(_end("run-r"))
    assert _note(recorder.decision(_end("run-r")))["idempotencyKey"] == "pathlayer:run-r"


def test_a_failed_end_without_a_blocked_call_gives_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-r", blocked=0)
    end = _end("run-r", success=False, error="rate limited")
    recorder.process_payload(end)
    assert recorder.decision(end) is None


def test_a_failed_end_of_a_run_pathlayer_did_not_stop_gives_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.process_payload(_start("run-q"))
    recorder.process_payload(_read("run-q", 0))
    end = _end("run-q", success=False, error="rate limited")
    recorder.process_payload(end)
    assert recorder.decision(end) is None


def test_unknown_runs_and_other_hooks_give_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    assert recorder.decision(_end("never-seen")) is None
    assert recorder.next_turn_note_for("not a payload") is None
    assert recorder.next_turn_note_for(_read("run-a", 0)) is None
    no_run = {"hook": "agent_end", "event": {"success": True}, "ctx": {}}
    assert recorder.decision(no_run) is None


def test_answering_changes_nothing_that_is_recorded(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-a")
    end = _end("run-a")
    recorder.process_payload(end)
    before = _snapshot(tmp_path)
    assert recorder.decision(end) is not None
    assert recorder.decision(end) == recorder.decision(end)  # idempotent
    assert _snapshot(tmp_path) == before


def test_enforcement_does_not_change_the_recording_the_note_is_built_from(tmp_path: Path) -> None:
    runs = {}
    for name, enforce in (("on", True), ("off", False)):
        recorder = OpenClawRunRecorder(tmp_path / name, enforce=enforce)
        _loop(recorder, "run-a")
        recorder.process_payload(_end("run-a"))
        run = RunStore(recorder.runs_root).resolve_run("run-a")
        assert run is not None
        runs[name] = run.raw_events_path.read_text().count("\n")
    assert runs["on"] == runs["off"]


def test_next_turn_note_ignores_every_cause_but_a_pathlayer_stop() -> None:
    assert next_turn_note({"why_stopped": {"cause": "openclaw_error", "detail": "x"}}) is None
    assert next_turn_note({}) is None
    text = next_turn_note(
        {"why_stopped": {"cause": "pathlayer_stop", "detail": "d" * 5000, "stop_blocks": 2}}
    )
    assert text is not None and len(text) <= MAX_NOTE_CHARS
    decided_only = {"cause": "pathlayer_stop", "detail": "d", "stop_blocks": 0}
    assert next_turn_note({"why_stopped": decided_only}) is None
    assert next_turn_note({"why_stopped": {"cause": "pathlayer_stop", "detail": "d"}}) is None


def test_the_listener_answers_the_http_end_with_the_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    adapter = recorder.attach_http()

    def post(payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"http://127.0.0.1:{adapter.port}/ingest",
            data=json.dumps({"source": "openclaw", "payload": payload}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body: dict[str, Any] = json.loads(response.read())
            return body

    try:
        post(_start("run-a"))
        for index in range(8):
            post(_read("run-a", index))
        assert post(_ask("run-a", 100))["decision"]["block"] is True
        answer = post(_end("run-a"))
        assert answer["decision"]["next_turn_note"]["idempotencyKey"] == "pathlayer:run-a"
        assert "decision" not in post(_start("run-b"))
        assert SECRET not in json.dumps(answer)
    finally:
        adapter.detach()


def _gate_answer(recorder: OpenClawRunRecorder, run_id: str, index: int) -> dict[str, Any]:
    answer = recorder.decision(_ask(run_id, index))
    assert answer is not None
    return answer


def test_the_first_blocked_call_carries_the_note_with_the_end_notes_key_and_text(
    tmp_path: Path,
) -> None:
    """OpenClaw awaits the gate, not agent_end: the note must already ride on the block."""
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.process_payload(_start("run-a"))
    for index in range(8):
        recorder.process_payload(_read("run-a", index))

    gate_note = _gate_answer(recorder, "run-a", 100)["next_turn_note"]
    assert _gate_answer(recorder, "run-a", 101)["next_turn_note"] == gate_note

    end = _end("run-a")
    recorder.process_payload(end)
    assert _note(recorder.decision(end)) == gate_note  # same key, same text
    assert gate_note["idempotencyKey"] == "pathlayer:run-a"
    assert gate_note["ttlMs"] == NEXT_TURN_NOTE_TTL_MS
    assert len(gate_note["text"]) <= MAX_NOTE_CHARS
    for leaked in (SECRET, "TOP-SECRET-ARG", "/work/", "call-100"):
        assert leaked not in gate_note["text"]


def test_a_block_that_is_not_a_stop_carries_no_note(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, max_identical_in_flight=1)
    recorder.process_payload(_start("run-c"))
    for index in range(2):
        ask = _ask("run-c", index)
        ask["event"]["paramsDigest"] = "same"
        answer = recorder.decision(ask)
    assert answer is not None and answer["block"] is True
    assert "next_turn_note" not in answer


def test_a_passive_recorder_blocks_nothing_and_notes_nothing(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=False)
    recorder.process_payload(_start("run-p"))
    for index in range(8):
        recorder.process_payload(_read("run-p", index))
    assert recorder.decision(_ask("run-p", 100)) is None


def _post(port: int, payload: dict[str, Any], timeout: float = 10) -> dict[str, Any]:
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/ingest",
        data=json.dumps({"source": "openclaw", "payload": payload}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body: dict[str, Any] = json.loads(response.read())
        return body


def _stopped_run_over_http(port: int, run_id: str) -> None:
    _post(port, _start(run_id))
    for index in range(8):
        _post(port, _read(run_id, index))
    assert _post(port, _ask(run_id, 100))["decision"]["block"] is True


def test_the_dossier_is_not_built_under_the_ingest_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    adapter = recorder.attach_http()
    held_during_build: list[bool] = []
    real_build = openclaw_recorder.build_resume_dossier

    def build(run: Any) -> Any:
        held_during_build.append(adapter._lock.locked())
        return real_build(run)

    monkeypatch.setattr(openclaw_recorder, "build_resume_dossier", build)
    try:
        _stopped_run_over_http(adapter.port, "run-a")
        answer = _post(adapter.port, _end("run-a"))
    finally:
        adapter.detach()

    assert answer["decision"]["next_turn_note"]["idempotencyKey"] == "pathlayer:run-a"
    assert held_during_build == [False]


def test_a_gate_request_is_not_held_up_by_a_note_being_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note build stalled on purpose must not stall another run's gate query.

    The build parks on an event, so the outcome does not depend on how long a
    15k-event journal takes to rebuild: with the lock held during the build the
    gate request below could only return after the release (and times out here).
    """
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    adapter = recorder.attach_http()
    building = threading.Event()
    release = threading.Event()
    real_build = openclaw_recorder.build_resume_dossier

    def slow_build(run: Any) -> Any:
        building.set()
        assert release.wait(30)
        return real_build(run)

    monkeypatch.setattr(openclaw_recorder, "build_resume_dossier", slow_build)
    ended: list[dict[str, Any]] = []
    try:
        _stopped_run_over_http(adapter.port, "run-a")
        _post(adapter.port, _start("run-b"))
        ender = threading.Thread(target=lambda: ended.append(_post(adapter.port, _end("run-a"))))
        ender.start()
        assert building.wait(10), "the note build never started"

        # Another run's gate query, while run-a's note is still being built.
        answer = _post(adapter.port, _ask("run-b", 1), timeout=5)
        assert "decision" not in answer  # healthy run: allowed, and answered
        assert not release.is_set() and ended == []  # the build was still parked

        release.set()
        ender.join(10)
    finally:
        release.set()
        adapter.detach()
    assert ended[0]["decision"]["next_turn_note"]["idempotencyKey"] == "pathlayer:run-a"
