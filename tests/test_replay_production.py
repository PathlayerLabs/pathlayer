"""Replaying a recorded run with the pipeline a live integration runs (#86).

``pathlayer-replay`` scores the corpus with a harness that leaves the retry and
budget detectors out on purpose. A run the OpenClaw recorder stopped on three
identical failures therefore replayed without a STOP there. These tests pin
that the production replay reaches the live verdict, and that the command
always says which pipeline it used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pathlayer.adapters.openclaw_recorder import OpenClawRunRecorder
from pathlayer.adapters.openclaw_run_store import RunStore
from pathlayer.config import build_pipeline
from pathlayer.detectors.loop import LoopDetector
from pathlayer.events import ToolEvent
from pathlayer.validation import Trace
from pathlayer.validation.replay import (
    HARNESS_PIPELINE,
    main,
    replay_trace,
    score,
)
from pathlayer.validation.traces import load_trace

_CTX = {"runId": "run-r", "sessionKey": "sess", "agentId": "agent"}


def _record(root: Path, calls: list[tuple[str, str | None]]) -> tuple[dict[str, Any], Trace]:
    """Record one OpenClaw run of ``exec`` calls; ``(command, error or None)`` each."""
    recorder = OpenClawRunRecorder(root)
    recorder.startup()
    recorder.process_payload({"hook": "before_agent_run", "event": {}, "ctx": _CTX})
    for index, (command, error) in enumerate(calls):
        event: dict[str, Any] = {
            "toolName": "exec",
            "toolCallId": f"c{index}",
            "params": {"command": command},
            "result": {"details": {"exitCode": 1 if error else 0}},
            "runId": "run-r",
        }
        if error is not None:
            event["error"] = error
        recorder.process_payload({"hook": "after_tool_call", "event": event, "ctx": _CTX})
    recorder.process_payload({"hook": "agent_end", "event": {"success": True}, "ctx": _CTX})
    run = RunStore(root).resolve_run("run-r")
    assert run is not None
    return run.read_manifest(), load_trace(run.trace_path)


_FAIL = ("cat /missing", "cat: /missing: No such file or directory")


@pytest.mark.parametrize(
    ("calls", "label"),
    [
        ([_FAIL] * 3, "3 identical failures"),
        ([_FAIL] * 4, "4 identical failures"),
        ([_FAIL] * 6, "6 identical failures"),
        ([("make", None), ("pytest", None), ("git status", None)], "distinct successes"),
        ([("ls", None)] * 2 + [_FAIL, ("cat other", "missing too")], "mixed"),
        ([_FAIL, ("touch /missing", None), _FAIL], "a failure fixed then repeated once"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_a_production_replay_reaches_the_live_verdict(
    tmp_path: Path, calls: list[tuple[str, str | None]], label: str
) -> None:
    manifest, trace = _record(tmp_path, calls)

    result = replay_trace(trace, pipeline=build_pipeline())

    assert result.intervened is manifest["stopped"], label
    if manifest["stopped"]:
        assert manifest["health_reason"] == f"pathlayer stopped: {result.intervention_reason}"


def test_a_passive_run_reports_events_after_the_replayed_stop_not_savings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #91, the case Kropemann recorded: six identical failures in passive mode
    # (the recorder's default, enforce=False). STOP is selected after the
    # third, yet all six calls ran and are in the trace. The three after the
    # replayed STOP are not avoided work.
    manifest, trace = _record(tmp_path / "run", [_FAIL] * 6)
    assert manifest["stopped"] is True
    assert len(trace.events) == 6

    result = replay_trace(trace, pipeline=build_pipeline())
    assert result.detected_at_index == 2
    assert result.events_after_stop == 3

    from pathlayer.validation.traces import dump_trace

    path = tmp_path / "passive.json"
    dump_trace(trace, path)
    assert main(["--production", str(path)]) == 0

    out = capsys.readouterr().out
    assert "events after the replayed STOP: 3, $0.00" in out
    assert "not proven savings" in out
    assert "enforcement in the live run" in out
    assert "avoided:" not in out
    assert "events avoided" not in out


def test_the_corpus_harness_still_misses_a_retry_stop(tmp_path: Path) -> None:
    # The documented difference, kept on purpose: the harness scores loop and
    # no_progress only. Pinned so the CLI header stays true.
    manifest, trace = _record(tmp_path, [_FAIL] * 3)

    assert manifest["stopped"] is True
    assert replay_trace(trace).intervened is False


def _trace() -> Trace:
    return Trace(label="healthy", events=[ToolEvent(tool="read", args={"path": "a"})])


def test_a_replay_pipeline_excludes_the_harness_options() -> None:
    with pytest.raises(ValueError, match="either pipeline"):
        replay_trace(_trace(), pipeline=build_pipeline(), detectors=[LoopDetector()])
    with pytest.raises(ValueError, match="either pipeline_factory"):
        score([_trace()], pipeline_factory=build_pipeline, detectors=[LoopDetector()])


def test_a_used_pipeline_is_refused() -> None:
    pipeline = build_pipeline()
    replay_trace(_trace(), pipeline=pipeline)

    with pytest.raises(ValueError, match="fresh pipeline"):
        replay_trace(_trace(), pipeline=pipeline)


def test_score_builds_one_pipeline_per_trace() -> None:
    built: list[object] = []

    def factory() -> Any:
        pipeline = build_pipeline()
        built.append(pipeline)
        return pipeline

    report = score([_trace(), _trace()], pipeline_factory=factory)

    assert len(built) == 2 and built[0] is not built[1]
    assert report.true_negatives == 2


@pytest.fixture(autouse=True)
def _no_ambient_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # --production discovers a config like the listener: keep a developer's own
    # $PATHLAYER_CONFIG or .pathlayer/config.* out of these tests.
    monkeypatch.delenv("PATHLAYER_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)


def _dump(tmp_path: Path) -> Path:
    _, trace = _record(tmp_path / "run", [_FAIL] * 3)
    from pathlayer.validation.traces import dump_trace

    path = tmp_path / "stopped.json"
    dump_trace(Trace(label="loop", events=trace.events), path)
    return path


def test_the_command_says_which_pipeline_it_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _dump(tmp_path)

    assert main([str(path)]) == 0
    harness = capsys.readouterr().out
    assert harness.splitlines()[0] == HARNESS_PIPELINE
    assert "loop: 0/1 intervened" in harness

    assert main(["--production", str(path)]) == 0
    production = capsys.readouterr().out
    assert production.splitlines()[0].startswith("pipeline: production")
    assert "(built-in defaults)" in production.splitlines()[0]
    assert "loop: 1/1 intervened" in production


def test_the_command_reads_an_explicit_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _dump(tmp_path)
    config = tmp_path / "config.json"
    config.write_text('{"detectors": {"retry": {"enabled": false}}}', encoding="utf-8")

    assert main(["--production", "--config", str(config), str(path)]) == 0

    out = capsys.readouterr().out
    assert str(config) in out.splitlines()[0]
    assert "loop: 0/1 intervened" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--config", "x.json"], "--config only applies with --production"),
        (["--production", "--stop-threshold", "2"], "invalid Pathlayer config"),
    ],
)
def test_the_command_rejects_inconsistent_options(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main([*argv, str(tmp_path)])

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_the_command_rejects_a_missing_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        main(["--production", "--config", str(tmp_path / "absent.json"), str(tmp_path)])

    assert "invalid Pathlayer config" in capsys.readouterr().err


def _no_retry_config(directory: Path) -> Path:
    path = directory / "noretry.json"
    path.write_text('{"detectors": {"retry": {"enabled": false}}}', encoding="utf-8")
    return path


def test_the_command_finds_the_config_like_the_listener(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The listener reads $PATHLAYER_CONFIG before discovery: a replay that
    # skipped it would decide with another config than the live run did.
    path = _dump(tmp_path)
    config = _no_retry_config(tmp_path)
    monkeypatch.setenv("PATHLAYER_CONFIG", str(config))

    assert main(["--production", str(path)]) == 0
    out = capsys.readouterr().out
    assert str(config) in out.splitlines()[0]
    assert "loop: 0/1 intervened" in out

    # Setting the variable never turns the harness mode into an error.
    assert main([str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == HARNESS_PIPELINE


def test_the_command_names_a_discovered_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _dump(tmp_path)
    (tmp_path / ".pathlayer").mkdir()
    discovered = tmp_path / ".pathlayer" / "config.json"
    discovered.write_text('{"detectors": {"retry": {"enabled": false}}}', encoding="utf-8")

    assert main(["--production", str(path)]) == 0

    out = capsys.readouterr().out
    assert str(discovered) in out.splitlines()[0]
    assert "loop: 0/1 intervened" in out


@pytest.mark.parametrize("kind", ["directory", "not utf-8"])
def test_an_unreadable_config_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    if kind == "directory":
        config = tmp_path / "config.json"
        config.mkdir()
    else:
        config = tmp_path / "config.json"
        config.write_bytes(b"\xff\xfe{}")

    with pytest.raises(SystemExit) as exit_info:
        main(["--production", "--config", str(config), str(tmp_path)])

    assert exit_info.value.code == 2
    assert "cannot read config" in capsys.readouterr().err
