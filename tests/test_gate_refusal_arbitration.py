"""A refusal by Pathlayer's own gate is not a tick of the arbitration.

The action detectors skip a ``GATE_REFUSAL`` event (#85), so on that event they
return their previous signals. Before this rule the pipeline still ran the
policy on those stale signals, and with ``escalate_ticks`` above 1 the refusal
counted as a second confirming tick: Kropemann's 2026-12-02 retest
(``stop_threshold`` 0.7, ``escalate_ticks`` 2, five identical parallel calls)
stopped on "loop: 3x repeat of 1-action block" when the refused fifth call came
back. The pipeline now holds the hysteresis on a refusal: it neither escalates
nor de-escalates, and the refusal stays in the trace, the decisions and the
report.

Every scenario here is synthetic.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from pathlayer.adapters.openclaw_recorder import OpenClawRunRecorder
from pathlayer.adapters.openclaw_report import build_run_report
from pathlayer.config import PathlayerConfig, PolicySection, build_pipeline
from pathlayer.detectors.base import Detector, Signal
from pathlayer.detectors.loop import LoopDetector
from pathlayer.events import EventKind, ToolEvent
from pathlayer.pipeline import Pipeline, PipelineDecision
from pathlayer.policies import Action, Policy
from pathlayer.policies.base import PolicyConfig
from pathlayer.validation.replay import replay_trace
from pathlayer.validation.traces import load_trace
from tests.test_openclaw_gate_cap import (
    _REFUSAL_SCENARIOS,
    _play,
    _run,
    _scenario_config,
    _scenario_recorder,
)

_LS = {"command": "ls"}


def _call(ts: float, args: dict[str, Any] | None = None) -> ToolEvent:
    return ToolEvent(tool="exec", args=dict(args or _LS), ts=ts)


def _refusal(ts: float) -> ToolEvent:
    return ToolEvent(
        tool="exec",
        args=dict(_LS),
        result="Pathlayer blocked this call (identical calls in flight)",
        ts=ts,
        kind=EventKind.GATE_REFUSAL,
    )


def _kropemann_pipeline() -> Pipeline:
    return Pipeline([LoopDetector()], Policy(PolicyConfig(stop_threshold=0.7, escalate_ticks=2)))


def _decisions(pipeline: Pipeline, events: Sequence[ToolEvent]) -> list[PipelineDecision]:
    decisions: list[PipelineDecision] = []
    for event in events:
        pipeline.process(event)
        decision = pipeline.last_decision
        assert decision is not None
        decisions.append(decision)
        if pipeline.stopped:
            break
    return decisions


def test_a_refusal_does_not_confirm_a_pending_escalation() -> None:
    pipeline = _kropemann_pipeline()

    actions = [pipeline.process(event) for event in (_call(0), _call(1), _call(2), _refusal(3))]

    # The third call is one tick toward STOP (loop 0.75 >= 0.7); the refusal
    # must not be the second one.
    assert actions == [Action.NONE] * 4
    assert pipeline.stopped is False
    decision = pipeline.last_decision
    assert decision is not None
    assert decision.arbitrated_action is Action.NONE
    # The refusal is still analyzed and recorded: the detectors' signals stand.
    assert decision.signals[0].reason == "3x repeat of 1-action block"
    assert pipeline.history[-1].kind is EventKind.GATE_REFUSAL


def test_a_real_repeated_call_still_stops_after_a_refusal() -> None:
    pipeline = _kropemann_pipeline()

    actions = pipeline.run([_call(0), _call(1), _call(2), _refusal(3), _call(4)])

    assert actions[-1] is Action.STOP
    post_mortem = pipeline.post_mortem
    assert post_mortem is not None
    assert post_mortem.stopped_at_index == 4
    assert post_mortem.reason == "loop: 4x repeat of 1-action block"


def test_refusals_alone_never_reach_stop() -> None:
    pipeline = Pipeline(
        [LoopDetector()], Policy(PolicyConfig(stop_threshold=0.7, escalate_ticks=3))
    )

    actions = pipeline.run([_call(0), _call(1), _call(2), *(_refusal(3 + i) for i in range(20))])

    assert set(actions) == {Action.NONE}
    assert pipeline.stopped is False


def test_a_refusal_after_a_stop_level_tick_with_one_escalate_tick_is_never_reached() -> None:
    # escalate_ticks=1: the third call stops at once, so the refusal arrives on
    # a halted pipeline -- the default behaviour is unchanged.
    pipeline = Pipeline([LoopDetector()], Policy(PolicyConfig(stop_threshold=0.7)))

    actions = pipeline.run([_call(0), _call(1), _call(2), _refusal(3)])

    assert actions == [Action.NONE, Action.NONE, Action.STOP]
    assert len(pipeline.history) == 3


class _ArgsConfidence(Detector):
    """Confidence read from the last tool call's ``args["c"]``; skips refusals."""

    name = "stub"
    event_kinds = frozenset({EventKind.TOOL_CALL})

    def evaluate(self, history: Sequence[ToolEvent]) -> Signal:
        relevant = self._relevant(history)
        if not relevant:
            return Signal(self.name, 0.0)
        return Signal(self.name, float(relevant[-1].args["c"]), "stub")


def _ladder_pipeline(*, dry_run: bool = False) -> Pipeline:
    policy = Policy(
        PolicyConfig(
            stop_threshold=0.9,
            tier_thresholds={Action.WARN: 0.5},
            escalate_ticks=2,
            deescalate_ticks=2,
        )
    )
    return Pipeline([_ArgsConfidence()], policy, dry_run=dry_run)


def test_a_refusal_does_not_relax_a_committed_tier() -> None:
    pipeline = _ladder_pipeline()
    events = [
        _call(0, {"c": 0.6}),
        _call(1, {"c": 0.6}),  # WARN committed
        _call(2, {"c": 0.0}),  # one tick toward NONE
        _refusal(3),  # must not be the second
        _call(4, {"c": 0.0}),  # the second real one
    ]

    actions = pipeline.run(events)

    assert actions == [Action.NONE, Action.WARN, Action.WARN, Action.WARN, Action.NONE]


def test_a_refusal_holds_the_counter_without_resetting_it() -> None:
    # Held, not reset: the real tick after the refusal is still the second
    # confirming one, exactly as if the refusal had never arrived.
    events = [_call(0, {"c": 0.6}), _refusal(1), _call(2, {"c": 0.6})]
    without = [_call(0, {"c": 0.6}), _call(2, {"c": 0.6})]

    assert _ladder_pipeline().run(events)[-1] is Action.WARN
    assert _ladder_pipeline().run(without)[-1] is Action.WARN


def test_a_dry_run_records_no_would_be_action_on_a_refusal() -> None:
    pipeline = Pipeline(
        [LoopDetector()],
        Policy(PolicyConfig(stop_threshold=0.7, escalate_ticks=2)),
        dry_run=True,
    )

    pipeline.run([_call(0), _call(1), _call(2), _refusal(3), _call(4)])

    assert [(entry.index, entry.action) for entry in pipeline.would_be_actions] == [
        (4, Action.STOP)
    ]


@pytest.mark.parametrize(
    "events",
    [
        [_call(0), _call(1), _call(2), _refusal(3), _call(4)],
        [_refusal(0), _call(1), _refusal(2), _call(3), _refusal(4), _call(5), _call(6)],
        [_call(0), _call(1), _call(2), _refusal(3), _refusal(4), _call(5, {"command": "pwd"})],
    ],
    ids=["kropemann", "interleaved", "moves-on"],
)
def test_a_restored_pipeline_decides_every_prefix_like_the_live_one(
    events: list[ToolEvent],
) -> None:
    live = _decisions(_kropemann_pipeline(), events)

    for end in range(1, len(live) + 1):
        restored = _kropemann_pipeline().restore_decisions(events[:end])
        assert restored == live[:end], end


# --- the OpenClaw listener, end to end -----------------------------------------

_KROPEMANN_CONFIG = PathlayerConfig(policy=PolicySection(stop_threshold=0.7, escalate_ticks=2))


def _kropemann_steps() -> list[Any]:
    """Five identical parallel calls: four run, the fifth is refused by the cap."""
    return [
        "start",
        *[{"query": f"c{i}", "tool": "exec", "params": _LS} for i in range(5)],
        *[{"result": f"c{i}", "tool": "exec", "params": _LS} for i in range(3)],
        {"refusal": "c4", "tool": "exec", "params": _LS},
        {"result": "c3", "tool": "exec", "params": _LS},
        {"end": True},
    ]


def _actions(run_root: Path) -> list[tuple[int, str]]:
    run = _run(run_root)
    lines = run.decisions_path.read_text(encoding="utf-8").splitlines()
    return [
        (record["event_index"], record["action"])
        for record in map(json.loads, lines)
        if "event_index" in record
    ]


def test_the_refused_fifth_call_does_not_stop_the_run(tmp_path: Path) -> None:
    steps = _kropemann_steps()
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, config=_KROPEMANN_CONFIG)
    recorder.startup()

    _play(recorder, steps[: steps.index({"result": "c3", "tool": "exec", "params": _LS})])

    assert _actions(tmp_path) == [(0, "NONE"), (1, "NONE"), (2, "NONE"), (3, "NONE")]


def test_the_fourth_identical_call_that_ran_still_stops_the_run(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, config=_KROPEMANN_CONFIG)
    recorder.startup()

    _play(recorder, _kropemann_steps())

    assert _actions(tmp_path)[-1] == (4, "STOP")
    manifest = _run(tmp_path).read_manifest()
    assert manifest["stopped"] is True
    assert manifest["health_reason"] == "pathlayer stopped: loop: 4x repeat of 1-action block"
    # The refusal stays in the trace and the report.
    kinds = [event.kind for event in load_trace(_run(tmp_path).trace_path).events]
    assert kinds == [EventKind.TOOL_CALL] * 3 + [EventKind.GATE_REFUSAL, EventKind.TOOL_CALL]
    report = build_run_report(_run(tmp_path))
    assert report.tool_call_gate is not None
    assert len(report.tool_call_gate.blocked) == 1


def test_a_production_replay_stops_where_the_listener_did(tmp_path: Path) -> None:
    recorder = OpenClawRunRecorder(tmp_path, enforce=True, config=_KROPEMANN_CONFIG)
    recorder.startup()
    _play(recorder, _kropemann_steps())

    result = replay_trace(
        load_trace(_run(tmp_path).trace_path), pipeline=build_pipeline(_KROPEMANN_CONFIG)
    )

    assert result.detected_at_index == 4
    assert result.intervention_reason == "loop: 4x repeat of 1-action block"


def test_a_resumed_listener_keeps_the_refusal_out_of_the_arbitration(tmp_path: Path) -> None:
    steps = _kropemann_steps()
    split = steps.index({"refusal": "c4", "tool": "exec", "params": _LS}) + 1
    first = OpenClawRunRecorder(tmp_path, enforce=True, config=_KROPEMANN_CONFIG)
    first.startup()
    _play(first, steps[:split])

    # A restarted listener rebuilds the run from its durable journal, then the
    # last call that ran comes back.
    resumed = OpenClawRunRecorder(tmp_path, enforce=True, config=_KROPEMANN_CONFIG)
    _play(resumed, steps[split:])

    assert _actions(tmp_path) == [
        (0, "NONE"),
        (1, "NONE"),
        (2, "NONE"),
        (3, "NONE"),
        (4, "STOP"),
    ]
    manifest = _run(tmp_path).read_manifest()
    assert manifest["status"] == "completed"
    assert manifest["health_reason"] == "pathlayer stopped: loop: 4x repeat of 1-action block"


def _outcome(root: Path) -> tuple[bool, str | None]:
    manifest = _run(root).read_manifest()
    return manifest["stopped"], manifest["health_reason"]


@pytest.mark.parametrize("path", _REFUSAL_SCENARIOS, ids=lambda path: path.stem)
def test_every_refusal_scenario_replays_and_resumes_like_the_live_run(
    tmp_path: Path, path: Path
) -> None:
    scenario = json.loads(path.read_text(encoding="utf-8"))
    steps = scenario["steps"]
    live_root = tmp_path / "live"
    live = _scenario_recorder(live_root, scenario)
    live.startup()
    _play(live, steps)

    config = _scenario_config(scenario) or PathlayerConfig()
    replayed = replay_trace(load_trace(_run(live_root).trace_path), pipeline=build_pipeline(config))
    live_stops = [index for index, action in _actions(live_root) if action == "STOP"]
    assert replayed.detected_at_index == (live_stops[0] if live_stops else None)

    # Resumed right after the last refusal (every refusal needs the gate's
    # answer to its query, which only the first listener saw).
    split = max(index for index, step in enumerate(steps) if "refusal" in step) + 1
    resumed_root = tmp_path / "resumed"
    first = _scenario_recorder(resumed_root, scenario)
    first.startup()
    _play(first, steps[:split])
    _play(_scenario_recorder(resumed_root, scenario), steps[split:])
    assert _actions(resumed_root) == _actions(live_root)
    assert _outcome(resumed_root) == _outcome(live_root)
