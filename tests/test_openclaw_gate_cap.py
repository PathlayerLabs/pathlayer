"""The gate's cap on identical tool calls in flight (OpenClaw).

OpenClaw runs the tool calls of one assistant message in parallel and decides
every ``before_tool_call`` query of the batch before any call runs (2026.7.1:
all hooks start together; 2026.10.10 and later: the batch is prepared, then
launched). A STOP that needs observed failures therefore cannot stop such a
batch: in the 2026-11-18 retest, 20 identical calls ran although Pathlayer
stopped the run at the third failure. The cap blocks a call when the run already
has ``max_identical_in_flight`` identical calls (same tool, same arguments, as
fingerprinted by the plugin) running.

The labeled scenarios in ``tests/fixtures/openclaw_gate/`` are the evidence for
the default threshold: the cap must never fire on a ``healthy`` one, and must
fire on every ``loop`` one. Only the cap's own blocks are counted here: a STOP
selected by a detector also blocks, and is tested elsewhere.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from pathlayer.adapters import openclaw_cli
from pathlayer.adapters.openclaw_facts import FactKind, extract_facts
from pathlayer.adapters.openclaw_recorder import (
    DEFAULT_MAX_IDENTICAL_IN_FLIGHT,
    OpenClawRunRecorder,
)
from pathlayer.adapters.openclaw_report import build_run_report
from pathlayer.adapters.openclaw_resume import build_resume_dossier, render_resume_markdown
from pathlayer.adapters.openclaw_run_store import RunDirectory, RunStore
from pathlayer.events import EventKind
from pathlayer.validation.replay import replay_trace
from pathlayer.validation.traces import load_trace

_SCENARIOS = sorted((Path(__file__).parent / "fixtures" / "openclaw_gate").glob("*.json"))
# Scenarios that send the gate's refusals back, as OpenClaw does. Their label is
# about the run, not the cap: ``healthy`` must never be stopped, ``loop`` must
# be, on the agent's own failures. The cap may refuse calls in either.
_REFUSAL_SCENARIOS = sorted(
    (Path(__file__).parent / "fixtures" / "openclaw_gate_refusals").glob("*.json")
)
_RUN = "run-a"
_CTX = {"runId": _RUN, "sessionKey": "sess-1", "agentId": "agent-1"}


def _digest(tool: str, params: dict[str, Any]) -> str:
    # Any injective encoding will do here: the recorder only compares digests.
    # The plugin's own (a keyed HMAC of its canonical JSON) is tested in JS.
    identity = json.dumps({"tool": tool, "params": params}, sort_keys=True)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _refusal(step: dict[str, Any], reason: str) -> dict[str, Any]:
    """The ``after_tool_call`` OpenClaw sends for a call a plugin refused.

    Shape copied from a real OpenClaw 2026.7.1 run (Kropemann's 2026-11-03 retry
    loop, the call blocked after the STOP): the reason in ``error``, in the text
    content and in ``details``.
    """
    return {
        "hook": "after_tool_call",
        "event": {
            "toolName": step["tool"],
            "toolCallId": step["refusal"],
            "params": step["params"],
            "runId": _RUN,
            "error": reason,
            "result": {
                "content": [{"type": "text", "text": reason}],
                "details": {
                    "status": "blocked",
                    "deniedReason": "plugin-before-tool-call",
                    "reason": reason,
                },
            },
        },
        "ctx": _CTX,
    }


def _play(recorder: OpenClawRunRecorder, steps: list[Any]) -> list[dict[str, Any] | None]:
    """Feed one scenario; return the gate's answer to each query, in order.

    A ``refusal`` step sends back, as OpenClaw does, the refusal the gate
    returned for that call.
    """
    answers: list[dict[str, Any] | None] = []
    by_call: dict[str, dict[str, Any] | None] = {}
    for step in steps:
        if step == "start":
            recorder.process_payload({"hook": "before_agent_run", "event": {}, "ctx": _CTX})
        elif "end" in step:
            recorder.process_payload(
                {"hook": "agent_end", "event": {"success": step["end"]}, "ctx": _CTX}
            )
        elif "query" in step:
            event = {
                "toolName": step["tool"],
                "toolCallId": step["query"],
                "runId": _RUN,
                "paramsDigest": _digest(step["tool"], step["params"]),
            }
            answer = recorder.tool_call_decision(
                {"hook": "before_tool_call", "event": event, "ctx": _CTX}
            )
            answers.append(answer)
            by_call[step["query"]] = answer
        elif "refusal" in step:
            answer = by_call[step["refusal"]]
            assert answer is not None, f"{step['refusal']} was not refused"
            recorder.process_payload(_refusal(step, answer["blockReason"]))
        else:
            event = {
                "toolName": step["tool"],
                "toolCallId": step["result"],
                "params": step["params"],
                # Shaped like OpenClaw's exec result, so the proof ledger
                # reads a real outcome from it.
                "result": {
                    "content": [{"type": "text", "text": "output"}],
                    "details": {
                        "status": "failed" if "error" in step else "completed",
                        "exitCode": 1 if "error" in step else 0,
                        "cwd": "/work",
                    },
                },
                "runId": _RUN,
            }
            if "error" in step:
                event["error"] = step["error"]
            recorder.process_payload({"hook": "after_tool_call", "event": event, "ctx": _CTX})
    return answers


def _cap_blocks(answers: list[dict[str, Any] | None]) -> int:
    return sum(
        1
        for answer in answers
        if answer is not None and "identical calls in flight" in answer["blockReason"]
    )


def _run(root: Path) -> RunDirectory:
    run = RunStore(root).resolve_run(_RUN)
    assert run is not None
    return run


def _gate(run: RunDirectory) -> list[dict[str, Any]]:
    return [json.loads(line) for line in run.gate_path.read_text(encoding="utf-8").splitlines()]


def test_the_scenarios_cover_both_labels() -> None:
    labels = [json.loads(path.read_text(encoding="utf-8"))["label"] for path in _SCENARIOS]
    assert labels.count("healthy") >= 5
    assert labels.count("loop") >= 2
    assert set(labels) == {"healthy", "loop"}


@pytest.mark.parametrize("path", _SCENARIOS, ids=lambda path: path.stem)
def test_the_cap_fires_on_loops_only(tmp_path: Path, path: Path) -> None:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    answers = _play(recorder, scenario["steps"])

    if scenario["label"] == "healthy":
        assert _cap_blocks(answers) == 0
    else:
        assert _cap_blocks(answers) > 0


def test_a_burst_runs_only_the_cap(tmp_path: Path) -> None:
    scenario = json.loads(
        (
            Path(__file__).parent
            / "fixtures"
            / "openclaw_gate"
            / "loop_burst_of_20_identical_failing_calls.json"
        ).read_text(encoding="utf-8")
    )
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    answers = _play(recorder, scenario["steps"])

    assert answers[:DEFAULT_MAX_IDENTICAL_IN_FLIGHT] == [None] * DEFAULT_MAX_IDENTICAL_IN_FLIGHT
    assert _cap_blocks(answers) == 20 - DEFAULT_MAX_IDENTICAL_IN_FLIGHT
    assert DEFAULT_MAX_IDENTICAL_IN_FLIGHT == 4
    blocked = answers[DEFAULT_MAX_IDENTICAL_IN_FLIGHT]
    assert blocked is not None
    assert blocked["blockReason"].startswith(
        "Pathlayer blocked this call (identical calls in flight: 4 exec call(s)"
    )
    gate = _gate(_run(tmp_path))
    assert [line["cap_exceeded"] for line in gate] == [False] * 4 + [True] * 16
    assert all(line["params_digest"] == gate[0]["params_digest"] for line in gate)
    report = build_run_report(_run(tmp_path))
    assert report.tool_call_gate is not None
    assert len(report.tool_call_gate.blocked) == 16


def test_a_finished_call_frees_its_slot(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    query = {"query": "c0", "tool": "exec", "params": {"command": "make"}}
    result = {"result": "c0", "tool": "exec", "params": {"command": "make"}}
    steps: list[Any] = ["start"]
    for index in range(4):
        steps.append({**query, "query": f"c{index}"})
    steps.append({**result, "result": "c0"})
    steps.append({**query, "query": "c4"})
    steps.append({**query, "query": "c5"})

    answers = _play(recorder, steps)

    # c4 takes the slot c0 freed; c5 is the fifth identical call in flight.
    assert answers[:5] == [None] * 5
    assert _cap_blocks(answers[5:]) == 1


def test_a_passive_recording_logs_the_cap_without_blocking(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path)
    recorder.startup()
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(6)],
    ]

    answers = _play(recorder, steps)

    assert answers == [None] * 6
    gate = _gate(_run(tmp_path))
    assert [line["cap_exceeded"] for line in gate] == [False] * 4 + [True] * 2
    assert all(line["decision"] == "allow" for line in gate)
    report = build_run_report(_run(tmp_path))
    assert report.tool_call_gate is not None
    assert report.tool_call_gate.would_have_blocked == 2


@pytest.mark.parametrize("digest", [None, "", 42])
def test_a_query_without_a_fingerprint_is_never_capped(tmp_path: Path, digest: Any) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    recorder.process_payload({"hook": "before_agent_run", "event": {}, "ctx": _CTX})
    for index in range(6):
        event = {"toolName": "exec", "toolCallId": f"c{index}", "paramsDigest": digest}
        assert (
            recorder.tool_call_decision({"hook": "before_tool_call", "event": event, "ctx": _CTX})
            is None
        )


def test_a_zero_cap_disables_it(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, max_identical_in_flight=0)
    recorder.startup()
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(10)],
    ]
    assert _play(recorder, steps) == [None] * 10


@pytest.mark.parametrize("value", [-1, True])
def test_an_invalid_cap_is_refused(tmp_path: Path, value: Any) -> None:
    with pytest.raises(ValueError, match="max_identical_in_flight"):
        OpenClawRunRecorder(tmp_path, max_identical_in_flight=value)


def test_the_cli_sets_the_cap(tmp_path: Path) -> None:
    parser = openclaw_cli.build_parser()
    args = parser.parse_args(
        ["record", "--runs-root", str(tmp_path), "--enforce", "--max-identical-in-flight", "0"]
    )
    assert args.max_identical_in_flight == 0
    default = parser.parse_args(["record", "--runs-root", str(tmp_path)])
    assert default.max_identical_in_flight == DEFAULT_MAX_IDENTICAL_IN_FLIGHT
    with pytest.raises(SystemExit):
        parser.parse_args(["record", "--max-identical-in-flight", "-2"])


def test_the_cap_adds_no_stop_to_a_run_that_would_not_stop_without_it(tmp_path: Path) -> None:
    """Every healthy scenario ends unstopped with and without the cap, the same way."""
    for path in _SCENARIOS:
        scenario = json.loads(path.read_text(encoding="utf-8"))
        if scenario["label"] != "healthy":
            continue
        outcomes = []
        for cap in (DEFAULT_MAX_IDENTICAL_IN_FLIGHT, 0):
            root = tmp_path / f"{path.stem}-{cap}"
            recorder = OpenClawRunRecorder(root, enforce=True, max_identical_in_flight=cap)
            recorder.startup()
            _play(recorder, scenario["steps"])
            outcomes.append(_run(root).read_manifest()["stopped"])
        assert outcomes[0] == outcomes[1], path.stem


def test_a_batch_the_cap_blocks_is_one_the_loop_detector_stops_anyway(tmp_path: Path) -> None:
    """Without the cap, the identical calls of a capped batch are a loop STOP."""
    calls = DEFAULT_MAX_IDENTICAL_IN_FLIGHT + 1
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(calls)],
        *[{"result": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(calls)],
        {"end": True},
    ]
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, max_identical_in_flight=0)
    recorder.startup()
    _play(recorder, steps)
    assert _run(tmp_path).read_manifest()["stopped"] is True


def test_the_refusal_scenarios_cover_both_labels() -> None:
    labels = [json.loads(path.read_text(encoding="utf-8"))["label"] for path in _REFUSAL_SCENARIOS]
    assert labels.count("healthy") >= 3
    assert labels.count("loop") >= 1
    assert set(labels) == {"healthy", "loop"}


@pytest.mark.parametrize("path", _REFUSAL_SCENARIOS, ids=lambda path: path.stem)
def test_refusals_never_stop_a_run_on_their_own(tmp_path: Path, path: Path) -> None:
    # The 2026-12-01 retest: the 16 refusals of a capped burst came back as 16
    # identical failures and the retry detector stopped the run on them, even
    # when every call that ran succeeded.
    scenario = json.loads(path.read_text(encoding="utf-8"))
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    answers = _play(recorder, scenario["steps"])

    assert _cap_blocks(answers) > 0
    manifest = _run(tmp_path).read_manifest()
    reason = manifest["health_reason"] or ""
    assert "Pathlayer blocked" not in reason
    if scenario["label"] == "healthy":
        assert manifest["stopped"] is False, reason
    else:
        assert manifest["stopped"] is True
        assert reason.startswith("pathlayer stopped: retry:")
        assert "No such file or directory" in reason


def test_refusals_stay_recorded_as_gate_refusals(tmp_path: Path) -> None:
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    _play(recorder, json.loads(path.read_text(encoding="utf-8"))["steps"])

    run = _run(tmp_path)
    assert run.read_manifest()["gate_refusal_kind"] is True
    kinds = [event.kind for event in load_trace(run.trace_path).events]
    assert kinds == [EventKind.GATE_REFUSAL] * 16 + [EventKind.TOOL_CALL] * 4
    report = build_run_report(run)
    assert report.tool_call_gate is not None
    assert len(report.tool_call_gate.blocked) == 16
    facts = extract_facts(
        (json.loads(line) for line in run.raw_events_path.read_text(encoding="utf-8").splitlines()),
        classify_refusals=True,
    )
    blocked = [fact for fact in facts if fact.kind is FactKind.CALL_BLOCKED]
    assert len(blocked) == 16
    assert all(fact.detail["by_pathlayer"] is True for fact in blocked)


def test_an_offline_replay_does_not_stop_a_capped_healthy_burst(tmp_path: Path) -> None:
    # trace.json carries each event's kind, so pathlayer-replay ignores the
    # refusals too. (Its default detectors are not the recorder's: it only
    # checks here that the refusals add no STOP of their own.)
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    _play(recorder, json.loads(path.read_text(encoding="utf-8"))["steps"])

    result = replay_trace(load_trace(_run(tmp_path).trace_path))
    assert result.intervened is False
    assert result.events_processed == 20


def test_a_resumed_run_rebuilds_its_refusals_identically(tmp_path: Path) -> None:
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    steps = json.loads(path.read_text(encoding="utf-8"))["steps"]
    end = steps.index({"end": True})
    first = OpenClawRunRecorder(tmp_path, enforce=True)
    first.startup()
    # Every query and refusal, then the listener restarts (no startup sweep)
    # before the four successes and the end arrive.
    _play(first, steps[: end - 4])

    resumed = OpenClawRunRecorder(tmp_path, enforce=True)
    _play(resumed, steps[end - 4 :])

    manifest = _run(tmp_path).read_manifest()
    assert manifest["status"] == "completed"
    assert manifest["stopped"] is False


def test_a_run_recorded_before_the_rule_keeps_its_refusals_as_tool_calls(
    tmp_path: Path,
) -> None:
    # A run started by Pathlayer 0.1.2: no gate_refusal_kind in its manifest,
    # and its refusals were analyzed as failed tool calls. A listener that
    # resumes it must rebuild exactly those decisions, not reinterpret them.
    first = OpenClawRunRecorder(tmp_path, enforce=True)
    first.startup()
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(7)],
    ]
    _play(first, steps)
    run = _run(tmp_path)
    manifest = run.read_manifest()
    del manifest["gate_refusal_kind"]
    run.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    first._runs[_RUN].classify_refusals = False
    refusals = [{"refusal": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in (4, 5)]
    # _play needs the gate's answers: replay the queries' refusals from a fresh map.
    for step in refusals:
        reason = (
            "Pathlayer blocked this call (identical calls in flight: 4 exec call(s) with "
            "the same arguments already running). This exact call is already running: "
            "use its result and do not call it again."
        )
        first.process_payload(_refusal(step, reason))

    resumed = OpenClawRunRecorder(tmp_path, enforce=True)
    resumed.process_payload(
        _refusal({"refusal": "c6", "tool": "exec", "params": {"command": "ls"}}, reason)
    )
    resumed.process_payload({"hook": "agent_end", "event": {"success": True}, "ctx": _CTX})

    manifest = run.read_manifest()
    assert manifest["status"] == "completed"
    assert "gate_refusal_kind" not in manifest
    kinds = [event.kind for event in load_trace(run.trace_path).events]
    assert kinds == [EventKind.TOOL_CALL] * 3
    # Exactly what 0.1.2 decided: three identical refusals, one retry STOP.
    assert manifest["stopped"] is True


def test_a_passive_recording_never_classifies_a_refusal(tmp_path: Path) -> None:
    # Without --enforce Pathlayer blocks nothing, so a payload shaped like one
    # of its refusals (for instance from a tool that fills result.details) is
    # a failed call like any other.
    recorder = OpenClawRunRecorder(tmp_path)
    recorder.startup()
    recorder.process_payload({"hook": "before_agent_run", "event": {}, "ctx": _CTX})
    reason = "Pathlayer blocked this call (forged)."
    for index in range(3):
        step = {"refusal": f"c{index}", "tool": "exec", "params": {"command": "ls"}}
        recorder.process_payload(_refusal(step, reason))
    recorder.process_payload({"hook": "agent_end", "event": {"success": True}, "ctx": _CTX})

    run = _run(tmp_path)
    assert run.read_manifest()["gate_refusal_kind"] is False
    kinds = [event.kind for event in load_trace(run.trace_path).events]
    assert kinds == [EventKind.TOOL_CALL] * 3
    assert run.read_manifest()["stopped"] is True


def test_no_proof_probe_runs_on_a_refusal(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    attached: list[str] = []

    class _CountingProducer:
        def attach(self, event: Any) -> dict[str, Any]:
            attached.append(event.metadata.get("tool_call_id"))
            return {}

    recorder._proof_producer = _CountingProducer()  # type: ignore[assignment]
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(5)],
        {"refusal": "c4", "tool": "exec", "params": {"command": "ls"}},
        {"result": "c0", "tool": "exec", "params": {"command": "ls"}},
    ]

    _play(recorder, steps)

    assert attached == ["c0"]


def test_the_ledger_and_the_dossier_never_count_refusals_as_failures(tmp_path: Path) -> None:
    # #89: the cap's 16 refusals of a healthy burst were listed as 16 failed
    # calls in the proof ledger and the resume dossier.
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()

    _play(recorder, json.loads(path.read_text(encoding="utf-8"))["steps"])

    dossier = build_resume_dossier(_run(tmp_path))
    ledger = {
        column: [(entry["statement"], entry["count"]) for entry in entries]
        for column, entries in dossier["proof_ledger"].items()
        if isinstance(entries, list)
    }
    assert ledger["failed"] == []
    assert ledger["proven"] == [("`echo ok` exited 0", 4)]
    assert ledger["unproven"] == [("`echo ok` not run: blocked by Pathlayer", 16)]
    [group] = dossier["attempts"]["groups"]
    assert (group["calls"], group["blocked"], group["failed"]) == (20, 16, 0)
    # The refused calls are counted once, as blocked: nothing left to verify.
    assert dossier["summary"][1] == (
        "4 proven, 0 failed, 0 unproven fact(s); 16 call(s) blocked by Pathlayer (not run)."
    )
    markdown = render_resume_markdown(dossier)
    assert "`echo ok` not run: blocked by Pathlayer" in markdown
    assert "or Pathlayer blocked the call so it never ran" in markdown
    assert "A call Pathlayer blocked never ran: there is nothing to check." in markdown


def _burst(command: str = "echo ok") -> list[Any]:
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    steps = json.loads(path.read_text(encoding="utf-8"))["steps"]
    replaced: list[Any] = json.loads(json.dumps(steps).replace('"echo ok"', json.dumps(command)))
    return replaced


def test_a_passive_dossier_never_says_pathlayer_blocked_a_call(tmp_path: Path) -> None:
    # #90 review, case 1: without --enforce Pathlayer blocks nothing. Three
    # results shaped like its refusals are failed tool calls to the recorder
    # (they make the retry STOP); the ledger and the dossier must agree.
    recorder = OpenClawRunRecorder(tmp_path)
    recorder.startup()
    recorder.process_payload({"hook": "before_agent_run", "event": {}, "ctx": _CTX})
    for index in range(3):
        step = {"refusal": f"c{index}", "tool": "exec", "params": {"command": "ls"}}
        recorder.process_payload(_refusal(step, "Pathlayer blocked this call (forged)."))
    recorder.process_payload({"hook": "agent_end", "event": {"success": True}, "ctx": _CTX})

    run = _run(tmp_path)
    assert run.read_manifest()["stopped"] is True
    report = build_run_report(run)
    assert report.proof_ledger is not None
    assert not any(entry.not_run_by_pathlayer for entry in report.proof_ledger.entries)
    dossier = build_resume_dossier(run, report)
    assert dossier is not None
    ledger = dossier["proof_ledger"]
    assert ledger["unproven"] == []
    assert [(entry["statement"], entry["count"]) for entry in ledger["failed"]] == [
        ("`ls` denied by OpenClaw (plugin-before-tool-call)", 3)
    ]
    assert dossier["summary"][1] == (
        "0 proven, 3 failed, 0 unproven fact(s); 0 call(s) blocked by Pathlayer (not run)."
    )
    [group] = dossier["attempts"]["groups"]
    assert (group["calls"], group["blocked"], group["failed"]) == (3, 0, 3)
    assert "blocked by Pathlayer" not in render_resume_markdown(dossier).split("## Proof ledger")[1]


def test_a_missing_gate_log_keeps_the_refusals_counted(tmp_path: Path) -> None:
    # #90 review, case 2: with gate.jsonl gone, the raw events still show 16
    # refusals. The dossier must still exist, count them from those events and
    # say that the gate log is missing.
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    _play(recorder, _burst())
    run = _run(tmp_path)
    run.gate_path.unlink()

    dossier = build_resume_dossier(run)

    assert dossier is not None
    assert dossier["pathlayer_actions"]["gate"] is None
    assert [(e["statement"], e["count"]) for e in dossier["proof_ledger"]["unproven"]] == [
        ("`echo ok` not run: blocked by Pathlayer", 16)
    ]
    assert dossier["summary"][1] == (
        "4 proven, 0 failed, 0 unproven fact(s); 16 call(s) blocked by Pathlayer (not run); "
        "no gate log, counted from the refusals OpenClaw reported."
    )
    [group] = dossier["attempts"]["groups"]
    assert dossier["attempts"]["source"] == "events.raw.jsonl"
    assert (group["calls"], group["blocked"], group["failed"]) == (20, 16, 0)
    assert any(
        "no gate log, although OpenClaw reported 16 call(s) blocked by Pathlayer" in item
        for item in dossier["unknowns"]["items"]
    )


def test_an_incomplete_gate_log_is_named_not_trusted_blindly(tmp_path: Path) -> None:
    # The gate log and the raw events disagree (here the log lost its last 6
    # blocks): the summary counts the refusals OpenClaw reported and names the
    # gate's own figure, instead of silently picking one.
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    _play(recorder, _burst())
    run = _run(tmp_path)
    kept = run.gate_path.read_text(encoding="utf-8").splitlines()[:14]
    run.gate_path.write_text("\n".join(kept) + "\n", encoding="utf-8")

    dossier = build_resume_dossier(run)

    assert dossier is not None
    assert dossier["pathlayer_actions"]["gate"]["blocked"] == 10
    assert dossier["summary"][1] == (
        "4 proven, 0 failed, 0 unproven fact(s); 16 call(s) blocked by Pathlayer (not run); "
        "the gate log records 10 block(s)."
    )


def test_a_long_command_keeps_its_refusals_counted_once(tmp_path: Path) -> None:
    # #90 review, case 3: a command long enough for the dossier's clip cut the
    # "not run: blocked by Pathlayer" ending, and the summary counted the same
    # 16 refusals as unproven and as blocked.
    command = "echo " + "x" * 400
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    _play(recorder, _burst(command))

    dossier = build_resume_dossier(_run(tmp_path))

    assert dossier is not None
    [refused] = dossier["proof_ledger"]["unproven"]
    assert refused["not_run_by_pathlayer"] is True
    assert refused["count"] == 16
    assert refused["statement"].endswith("... not run: blocked by Pathlayer")
    assert len(refused["statement"]) <= 200
    assert dossier["summary"][1] == (
        "4 proven, 0 failed, 0 unproven fact(s); 16 call(s) blocked by Pathlayer (not run)."
    )


# --- Runs recorded by 0.1.2 (no gate_refusal_kind): who refused, from the gate log ---

_CAP_REASON = (
    "Pathlayer blocked this call (identical calls in flight: 4 exec call(s) with "
    "the same arguments already running). This exact call is already running: "
    "use its result and do not call it again."
)


def _legacy_run(root: Path) -> RunDirectory:
    """A run as 0.1.2 recorded it: three cap refusals, analyzed as failed tool calls."""
    recorder = OpenClawRunRecorder(root, enforce=True)
    recorder.startup()
    steps: list[Any] = [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": {"command": "ls"}} for i in range(7)],
    ]
    _play(recorder, steps)
    run = _run(root)
    manifest = run.read_manifest()
    del manifest["gate_refusal_kind"]
    run.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    recorder._runs[_RUN].classify_refusals = False
    for i in (4, 5, 6):
        step = {"refusal": f"c{i}", "tool": "exec", "params": {"command": "ls"}}
        recorder.process_payload(_refusal(step, _CAP_REASON))
    recorder.process_payload({"hook": "agent_end", "event": {"success": True}, "ctx": _CTX})
    return run


def _legacy_ledger(run: RunDirectory) -> dict[str, list[tuple[str, int]]]:
    dossier = build_resume_dossier(run)
    assert dossier is not None
    return {
        column: [(entry["statement"], entry["count"]) for entry in entries]
        for column, entries in dossier["proof_ledger"].items()
        if isinstance(entries, list)
    }


def test_a_legacy_run_attributes_its_refusals_from_the_gate_log(tmp_path: Path) -> None:
    # #90 review (2026-12-08): the gate log of a 0.1.2 run records the blocks,
    # so the ledger says Pathlayer blocked them although its events never did.
    run = _legacy_run(tmp_path)
    assert {record["tool_call_id"] for record in _gate(run) if record["decision"] == "block"} == {
        "c4",
        "c5",
        "c6",
    }

    ledger = _legacy_ledger(run)

    assert ledger["failed"] == []
    assert ledger["unproven"] == [("`ls` not run: blocked by Pathlayer", 3)]
    report = build_run_report(run)
    assert report.proof_ledger is not None
    assert all(entry.not_run_by_pathlayer for entry in report.proof_ledger.entries)


def test_a_legacy_run_without_a_gate_log_says_it_cannot_tell(tmp_path: Path) -> None:
    run = _legacy_run(tmp_path)
    run.gate_path.unlink()

    ledger = _legacy_ledger(run)

    assert ledger["unproven"] == []
    assert ledger["failed"] == [
        ("`ls` denied before running; gate log missing, cannot tell if Pathlayer blocked it", 3)
    ]


def test_a_legacy_refusal_the_gate_log_does_not_name_stays_unattributed(tmp_path: Path) -> None:
    run = _legacy_run(tmp_path)
    records = _gate(run)
    for record in records:
        if record["tool_call_id"] == "c6":
            record["tool_call_id"] = "other"
    run.gate_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    ledger = _legacy_ledger(run)

    assert ledger["unproven"] == [("`ls` not run: blocked by Pathlayer", 2)]
    unnamed = (
        "`ls` denied before running; no matching gate log record, "
        "cannot tell if Pathlayer blocked it"
    )
    assert ledger["failed"] == [(unnamed, 1)]


def test_a_legacy_refusal_with_conflicting_gate_records_is_not_attributed(tmp_path: Path) -> None:
    run = _legacy_run(tmp_path)
    records = _gate(run)
    allowed = {**next(r for r in records if r["tool_call_id"] == "c4"), "decision": "allow"}
    run.gate_path.write_text(
        "".join(json.dumps(r) + "\n" for r in [*records, allowed]), encoding="utf-8"
    )

    ledger = _legacy_ledger(run)

    assert ledger["unproven"] == [("`ls` not run: blocked by Pathlayer", 2)]
    [(statement, count)] = ledger["failed"]
    assert statement == (
        "`ls` denied before running; gate log and result disagree, cannot tell if Pathlayer "
        "blocked it"
    )
    assert count == 1


def test_a_legacy_refusal_the_gate_allowed_was_another_plugins(tmp_path: Path) -> None:
    run = _legacy_run(tmp_path)
    records = [{**r, "decision": "allow"} for r in _gate(run)]
    run.gate_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")

    assert _legacy_ledger(run)["failed"] == [
        ("`ls` denied by OpenClaw (plugin-before-tool-call)", 3)
    ]


def test_the_gate_log_never_changes_what_a_legacy_run_decided(tmp_path: Path) -> None:
    # The attribution is presentation only: the same raw events give the same
    # trace, the same decisions and the same replay with or without gate.jsonl.
    run = _legacy_run(tmp_path)

    def decided() -> tuple[Any, ...]:
        report = build_run_report(run)
        replay = replay_trace(load_trace(run.trace_path))
        return (
            report.outcome,
            report.events_analyzed,
            report.actions,
            report.detectors,
            report.findings,
            report.stop_reason,
            replay,
            run.trace_path.read_bytes(),
            run.read_manifest()["stopped"],
        )

    with_log = decided()
    kinds = [event.kind for event in load_trace(run.trace_path).events]
    run.gate_path.unlink()
    without_log = decided()

    assert with_log == without_log
    assert kinds == [EventKind.TOOL_CALL] * 3


def test_a_run_with_the_pin_is_unchanged_by_the_legacy_rule(tmp_path: Path) -> None:
    # A 0.1.3 run classifies its refusals itself: a missing gate log does not
    # turn them into "cannot tell".
    path = (
        Path(__file__).parent
        / "fixtures"
        / "openclaw_gate_refusals"
        / "healthy_burst_of_20_identical_succeeding_calls.json"
    )
    recorder = OpenClawRunRecorder(tmp_path, enforce=True)
    recorder.startup()
    _play(recorder, json.loads(path.read_text(encoding="utf-8"))["steps"])
    run = _run(tmp_path)
    run.gate_path.unlink()

    report = build_run_report(run)

    assert report.proof_ledger is not None
    assert [e.statement for e in report.proof_ledger.entries if e.not_run_by_pathlayer] == [
        "`echo ok` not run: blocked by Pathlayer"
    ]
    assert not any("denied before running" in e.statement for e in report.proof_ledger.entries)
