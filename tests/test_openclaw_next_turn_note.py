"""The note an OpenClaw session's next turn gets after Pathlayer stopped its run.

The recorder answers the ``agent_end`` of a run it stopped (enforcement on) with
``{"next_turn_note": ...}``; the reference plugin hands it to OpenClaw. These
tests pin when that answer exists, what it may contain, and that giving it
changes nothing that is recorded.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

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


def _loop(recorder: OpenClawRunRecorder, run_id: str) -> None:
    recorder.process_payload(_start(run_id))
    for index in range(8):
        recorder.process_payload(_read(run_id, index))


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


def test_a_stopped_run_waiting_for_a_retry_gives_no_note_yet(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    _loop(recorder, "run-r")
    end = _end("run-r", success=False, error="rate limited")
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
    text = next_turn_note({"why_stopped": {"cause": "pathlayer_stop", "detail": "d" * 5000}})
    assert text is not None and len(text) <= MAX_NOTE_CHARS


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
        answer = post(_end("run-a"))
        assert answer["decision"]["next_turn_note"]["idempotencyKey"] == "pathlayer:run-a"
        assert "decision" not in post(_start("run-b"))
        assert SECRET not in json.dumps(answer)
    finally:
        adapter.detach()
