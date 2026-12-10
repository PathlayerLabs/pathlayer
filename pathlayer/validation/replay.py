"""VAL-3: offline replay harness + detector-quality metrics.

Replays recorded traces (VAL-1 format) through the existing
:class:`~pathlayer.pipeline.Pipeline` -- no live agent, no LLM -- and scores how
well the detectors behave:

- **false positives**: a ``healthy`` trace that triggers an intervention;
- **false negatives**: a ``loop`` / ``no_progress`` trace that is never caught;
- **detection latency**: how many steps until the first intervention;
- **events after the replayed STOP**: events (and their cost) the trace holds
  after the ``STOP`` the replay reaches.

Those events are not proven savings. The replayed STOP is a decision, not an
enforcement: in a passively recorded run every event after it executed, and
calls already running in parallel execute even under an enforced STOP. Avoided
work and cost depend on enforcement in the live run, which replay alone cannot
establish (#91). ``events_avoided`` /
``cost_avoided`` remain as deprecated aliases of ``events_after_stop`` /
``cost_after_stop`` until 0.2.0, and ``ReplayResult(cost_avoided=...)`` is still
accepted by the constructor, with a warning, until then.

This is the rig that makes thresholds tunable against data: build a custom
``Policy`` and feed it to :func:`score`.

``LoopDetector`` and ``NoProgressDetector`` (CUSUM) are wired by default. Since
NOP-3 the ``no_progress`` signal is actionable in the default policy, so an
anchored stall STOPs without any custom policy. The ``BudgetDetector`` and
``RetryDetector`` are implemented but not wired into the default detector set
here, so traces that depend on them surface as false negatives; the harness
reports that honestly.

That corpus harness is not the pipeline a live integration runs: the OpenClaw
recorder and :func:`~pathlayer.config.build_pipeline` also wire the retry
detector, so a run stopped live on three identical failures replays without a
STOP here. To reproduce a live verdict, replay with the production pipeline:
``replay_trace(trace, pipeline=build_pipeline(config))``, or
``pathlayer-replay --production`` (optionally ``--config PATH``; otherwise the
config is found like the OpenClaw listener's: ``$PATHLAYER_CONFIG``, then
``.pathlayer/config.*``). The command always prints which pipeline and which
config it used. With the default policy ladder the only action is STOP, so
"intervened" there is the recorder's ``stopped``; a config that enables lower
tiers (WARN...) also counts those as interventions.
"""

from __future__ import annotations

import argparse
import os
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pathlayer.config import ConfigError, _discover, build_pipeline, load_config
from pathlayer.detectors.base import Detector, Signal
from pathlayer.detectors.loop import LoopDetector
from pathlayer.detectors.no_progress import NoProgressDetector
from pathlayer.detectors.progress import ProgressAnchor, coding_anchors, loop_suppression_anchors
from pathlayer.pipeline import PROGRESS_EVIDENCE_KEY, Pipeline
from pathlayer.policies import Action, Policy, SuppressionRule
from pathlayer.policies.base import PolicyConfig
from pathlayer.validation.traces import CURATED_LABELS, HEALTHY_LABEL, Trace, load_trace


def _default_detectors() -> list[Detector]:
    # LoopDetector and NoProgressDetector (CUSUM) both intervene by default: since
    # NOP-3 no_progress is actionable, so an anchored stall STOPs without a custom
    # policy. RetryDetector and BudgetDetector are implemented but intentionally
    # not wired here, so traces that depend on them surface as false negatives.
    return [LoopDetector(), NoProgressDetector(coding_anchors())]


def _default_policy() -> Policy:
    """Mirrors ``build_pipeline``'s auto-wired ``loop<-progress`` suppression.

    Both the golden-trace regression tests and ad-hoc replay calls should
    reflect the same LOOP-2 precision fix as production, not an unfixed
    baseline -- otherwise the F1a fixture (``traces/healthy/
    repetitive_but_passing.json``) would stay a false positive here even after
    the bug is fixed in ``build_pipeline``.
    """
    return Policy(
        PolicyConfig(
            suppressions={
                LoopDetector.name: SuppressionRule(
                    evidence=PROGRESS_EVIDENCE_KEY, min_confidence=1.0
                )
            }
        )
    )


def _default_progress_anchors() -> list[ProgressAnchor]:
    """Anchors backing the default policy's suppression rule (see :func:`_default_policy`)."""
    return loop_suppression_anchors()


@dataclass(slots=True, init=False)
class ReplayResult:
    """Outcome of replaying a single trace through the pipeline."""

    label: str
    intervened: bool
    detected_at_index: int | None
    events_processed: int
    events_total: int
    cost_after_stop: float
    intervention_reason: str | None = None
    intervention_signals: tuple[Signal, ...] = ()

    def __init__(
        self,
        label: str,
        intervened: bool,
        detected_at_index: int | None,
        events_processed: int,
        events_total: int,
        cost_after_stop: float | None = None,
        intervention_reason: str | None = None,
        intervention_signals: tuple[Signal, ...] = (),
        *,
        cost_avoided: float | None = None,
    ) -> None:
        # ``cost_avoided=`` is the pre-rename keyword of the sixth parameter.
        # It is still accepted, with a warning, until 0.2.0; the positional
        # order is unchanged.
        if cost_avoided is not None:
            if cost_after_stop is not None:
                raise TypeError(
                    "ReplayResult got both cost_after_stop and the deprecated "
                    "cost_avoided; pass only cost_after_stop"
                )
            _warn_deprecated("cost_avoided", "cost_after_stop")
            cost_after_stop = cost_avoided
        if cost_after_stop is None:
            raise TypeError("ReplayResult missing required argument: 'cost_after_stop'")
        self.label = label
        self.intervened = intervened
        self.detected_at_index = detected_at_index
        self.events_processed = events_processed
        self.events_total = events_total
        self.cost_after_stop = cost_after_stop
        self.intervention_reason = intervention_reason
        self.intervention_signals = intervention_signals

    @property
    def events_after_stop(self) -> int:
        """Events the trace holds after the replayed STOP (0 without a STOP).

        Not proven savings: see the module docstring.
        """
        return self.events_total - self.events_processed

    @property
    def events_avoided(self) -> int:
        """Deprecated alias of :attr:`events_after_stop`, removed in 0.2.0."""
        _warn_deprecated("events_avoided", "events_after_stop")
        return self.events_after_stop

    @property
    def cost_avoided(self) -> float:
        """Deprecated alias of :attr:`cost_after_stop`, removed in 0.2.0."""
        _warn_deprecated("cost_avoided", "cost_after_stop")
        return self.cost_after_stop


def _warn_deprecated(old: str, new: str) -> None:
    warnings.warn(
        f"{old} is deprecated, use {new}: a replay counts the events after the "
        "replayed STOP, which it cannot show were avoided",
        DeprecationWarning,
        stacklevel=3,
    )


def replay_trace(
    trace: Trace,
    *,
    detectors: Sequence[Detector] | None = None,
    policy: Policy | None = None,
    progress_anchors: Sequence[ProgressAnchor] | None = None,
    pipeline: Pipeline | None = None,
) -> ReplayResult:
    """Replay one trace through a fresh pipeline and summarize the outcome.

    ``policy``/``progress_anchors`` default to the same loop<-progress
    suppression :func:`build_pipeline <pathlayer.config.build_pipeline>` wires
    in production (see :func:`_default_policy`), so an explicit caller has to
    opt *out* of the fix (pass a bare ``Policy()``), not opt into it.

    ``pipeline`` replays through a caller-built, unused pipeline instead of the
    corpus harness -- ``build_pipeline(config)`` reproduces what a live
    integration decided. It excludes the three other options.
    """
    if pipeline is not None:
        if detectors is not None or policy is not None or progress_anchors is not None:
            raise ValueError("pass either pipeline or detectors/policy/progress_anchors")
        if pipeline.history:
            raise ValueError("replay needs a fresh pipeline: this one has already run")
    else:
        chosen = list(detectors) if detectors is not None else _default_detectors()
        chosen_policy = policy if policy is not None else _default_policy()
        anchors = progress_anchors if progress_anchors is not None else _default_progress_anchors()
        pipeline = Pipeline(chosen, chosen_policy, progress_anchors=anchors)
    pipeline.run(trace.events)

    actions = pipeline.actions
    detected_at_index = next(
        (i for i, action in enumerate(actions) if action is not Action.NONE), None
    )
    processed = len(pipeline.history)
    total = len(trace.events)
    cost_after_stop = sum(event.cost_usd for event in trace.events[processed:])
    post_mortem = pipeline.post_mortem
    return ReplayResult(
        label=trace.label,
        intervened=detected_at_index is not None,
        detected_at_index=detected_at_index,
        events_processed=processed,
        events_total=total,
        cost_after_stop=cost_after_stop,
        intervention_reason=post_mortem.reason if post_mortem is not None else None,
        intervention_signals=post_mortem.signals if post_mortem is not None else (),
    )


# Printed under a non-zero count: the replayed STOP is a decision, not an
# enforcement, so the events after it are never reported as avoided.
AFTER_STOP_CAVEAT = (
    "  not proven savings: a recorded run executed them all in passive mode, and "
    "parallel calls can run even under an enforced STOP. Avoided work and cost "
    "depend on enforcement in the live run; replay alone cannot establish them."
)


@dataclass(slots=True)
class Report:
    """Aggregate detector-quality metrics over a set of replayed traces."""

    results: list[ReplayResult]

    def _count(self, *, healthy: bool, intervened: bool) -> int:
        return sum(
            1
            for r in self.results
            if r.label in CURATED_LABELS
            and (r.label == HEALTHY_LABEL) is healthy
            and r.intervened is intervened
        )

    @property
    def healthy_total(self) -> int:
        return sum(1 for r in self.results if r.label == HEALTHY_LABEL)

    @property
    def pathological_total(self) -> int:
        return sum(
            1
            for result in self.results
            if result.label in CURATED_LABELS and result.label != HEALTHY_LABEL
        )

    @property
    def unscored_total(self) -> int:
        """Results without a curated ground-truth label."""
        return sum(1 for result in self.results if result.label not in CURATED_LABELS)

    @property
    def false_positives(self) -> int:
        return self._count(healthy=True, intervened=True)

    @property
    def true_negatives(self) -> int:
        return self._count(healthy=True, intervened=False)

    @property
    def false_negatives(self) -> int:
        return self._count(healthy=False, intervened=False)

    @property
    def true_positives(self) -> int:
        return self._count(healthy=False, intervened=True)

    @property
    def fp_rate(self) -> float:
        return self.false_positives / self.healthy_total if self.healthy_total else 0.0

    @property
    def fn_rate(self) -> float:
        total = self.pathological_total
        return self.false_negatives / total if total else 0.0

    @property
    def mean_detection_latency(self) -> float:
        latencies = [
            r.detected_at_index
            for r in self.results
            if r.label in CURATED_LABELS
            and r.label != HEALTHY_LABEL
            and r.detected_at_index is not None
        ]
        return sum(latencies) / len(latencies) if latencies else 0.0

    @property
    def events_after_stop(self) -> int:
        return sum(r.events_after_stop for r in self.results)

    @property
    def cost_after_stop(self) -> float:
        return sum(r.cost_after_stop for r in self.results)

    @property
    def events_avoided(self) -> int:
        """Deprecated alias of :attr:`events_after_stop`, removed in 0.2.0."""
        _warn_deprecated("events_avoided", "events_after_stop")
        return self.events_after_stop

    @property
    def cost_avoided(self) -> float:
        """Deprecated alias of :attr:`cost_after_stop`, removed in 0.2.0."""
        _warn_deprecated("cost_avoided", "cost_after_stop")
        return self.cost_after_stop

    def per_class(self) -> dict[str, dict[str, Any]]:
        labels = sorted({r.label for r in self.results})
        out: dict[str, dict[str, Any]] = {}
        for label in labels:
            group = [r for r in self.results if r.label == label]
            events_after_stop = sum(r.events_after_stop for r in group)
            cost_after_stop = sum(r.cost_after_stop for r in group)
            out[label] = {
                "total": len(group),
                "intervened": sum(1 for r in group if r.intervened),
                "events_after_stop": events_after_stop,
                "cost_after_stop": cost_after_stop,
                # Deprecated aliases with the same values, removed in 0.2.0.
                "events_avoided": events_after_stop,
                "cost_avoided": cost_after_stop,
            }
        return out

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready metrics.

        ``events_avoided`` / ``cost_avoided`` (top level and per class) are
        deprecated aliases of ``events_after_stop`` / ``cost_after_stop`` with
        the same values, kept so existing readers do not break; they are removed
        in 0.2.0. Neither name is a proven saving (see the module docstring).
        """
        return {
            "traces": len(self.results),
            "unscored": self.unscored_total,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "fp_rate": self.fp_rate,
            "fn_rate": self.fn_rate,
            "mean_detection_latency": self.mean_detection_latency,
            "events_after_stop": self.events_after_stop,
            "cost_after_stop": self.cost_after_stop,
            # Deprecated aliases with the same values, removed in 0.2.0.
            "events_avoided": self.events_after_stop,
            "cost_avoided": self.cost_after_stop,
            "per_class": self.per_class(),
        }

    def format(self) -> str:
        lines = [
            f"traces: {len(self.results)} "
            f"(healthy={self.healthy_total}, pathological={self.pathological_total}, "
            f"unscored={self.unscored_total})",
            f"FP={self.false_positives} (rate {self.fp_rate:.2f})  "
            f"FN={self.false_negatives} (rate {self.fn_rate:.2f})  "
            f"TP={self.true_positives}  TN={self.true_negatives}",
            f"mean detection latency: {self.mean_detection_latency:.2f} steps",
            f"events after the replayed STOP: {self.events_after_stop}, "
            f"${self.cost_after_stop:.2f}",
        ]
        if self.events_after_stop:
            lines.append(AFTER_STOP_CAVEAT)
        lines.append("per class:")
        for label, stats in self.per_class().items():
            lines.append(
                f"  {label}: {stats['intervened']}/{stats['total']} intervened, "
                f"{stats['events_after_stop']} events after the replayed STOP, "
                f"${stats['cost_after_stop']:.2f}"
            )
        return "\n".join(lines)


def score(
    traces: Iterable[Trace],
    *,
    detectors: Sequence[Detector] | None = None,
    policy: Policy | None = None,
    pipeline_factory: Callable[[], Pipeline] | None = None,
) -> Report:
    """Replay every trace and aggregate the metrics into a :class:`Report`.

    ``pipeline_factory`` builds a fresh pipeline per trace (for instance
    ``lambda: build_pipeline(config)``) in place of the corpus harness.
    """
    if pipeline_factory is not None:
        if detectors is not None or policy is not None:
            raise ValueError("pass either pipeline_factory or detectors/policy")
        results = [replay_trace(trace, pipeline=pipeline_factory()) for trace in traces]
    else:
        results = [replay_trace(trace, detectors=detectors, policy=policy) for trace in traces]
    return Report(results)


HARNESS_PIPELINE = (
    "pipeline: corpus harness (loop and no_progress only; retry and budget are not "
    "wired, so it can miss a STOP a live run made). Use --production to replay "
    "with the pipeline a live integration runs."
)
PRODUCTION_PIPELINE = (
    "pipeline: production, built from the Pathlayer config ({source}) like the OpenClaw recorder's."
)
# The environment variable the OpenClaw listener reads its config path from
# (pathlayer.adapters.openclaw_cli.CONFIG_ENV): --production resolves the
# config in the same order, so a replay never uses another config silently.
CONFIG_ENV = "PATHLAYER_CONFIG"


def _config_source(explicit: str | None) -> str | None:
    """The config file --production loads, in the listener's order, or None.

    ``--config``, else ``$PATHLAYER_CONFIG``, else ``.pathlayer/config.*`` in
    the working directory; ``None`` means the built-in defaults.
    """
    if explicit is not None:
        return explicit
    from_env = os.environ.get(CONFIG_ENV)
    if from_env:
        return from_env
    discovered = _discover(Path.cwd())
    return str(discovered) if discovered is not None else None


# Subdirectories that are NOT part of the curated pipeline corpus and must not
# pollute an aggregate score of ``traces/``:
# - ``nop4_experiment``: anchor-only fixtures (see test_nop4_git_experiment.py);
#   some are 16x-identical edits that legitimately trip the LoopDetector in the
#   full pipeline, inflating the FP rate with traces never meant for it.
# - ``generated``: synthetic VAL-5 output, not hand-labeled golden traces.
# - ``val7``: concluding turns whose frozen cross-run context only counts with
#   ``pipeline.session_stitching`` enabled; the default replay would score the
#   failing one as a miss (test_session_stitching.py replays them correctly).
# They are skipped only when discovered *beneath* the scan root, so pointing
# load_traces directly at one of them still loads it (the experiment test does).
_NON_PIPELINE_SUBDIRS = frozenset({"nop4_experiment", "generated", "val7"})


def load_traces(path: str | Path) -> list[Trace]:
    """Load a single trace file or every ``*.json`` trace under a directory.

    When scanning a directory, non-pipeline subdirectories
    (:data:`_NON_PIPELINE_SUBDIRS`) are skipped so an aggregate score reflects
    only the curated pipeline corpus. Targeting such a subdirectory directly
    still loads it -- the exclusion only applies to nested discovery.
    """
    root = Path(path)
    if root.is_file():
        return [load_trace(root)]
    paths = [
        p
        for p in sorted(root.rglob("*.json"))
        if not _NON_PIPELINE_SUBDIRS.intersection(p.relative_to(root).parts[:-1])
    ]
    return [load_trace(p) for p in paths]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pathlayer-replay",
        description="Replay labeled traces through the pipeline and report detector quality.",
    )
    parser.add_argument("path", help="trace file or directory of traces")
    parser.add_argument(
        "--stop-threshold",
        type=float,
        default=None,
        help="override the policy stop_threshold (confidence in [0, 1])",
    )
    parser.add_argument(
        "--production",
        action="store_true",
        help=(
            "replay with the pipeline a live integration builds from the Pathlayer "
            "config (default: the corpus harness, which leaves retry and budget out)"
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        metavar="PATH",
        help=(
            f"Pathlayer config for --production (default: ${CONFIG_ENV}, else "
            ".pathlayer/config.* in the working directory, else the built-in "
            "defaults: the OpenClaw listener's order)"
        ),
    )
    args = parser.parse_args(argv)
    if args.config is not None and not args.production:
        parser.error("--config only applies with --production")

    if args.production:
        try:
            source = _config_source(args.config)
            config = load_config(source)
            if args.stop_threshold is not None:
                config = replace(
                    config, policy=replace(config.policy, stop_threshold=args.stop_threshold)
                )
            build_pipeline(config)  # reject an invalid config before replaying
        except ConfigError as exc:
            parser.error(f"invalid Pathlayer config: {exc}")
        header = PRODUCTION_PIPELINE.format(
            source=source if source is not None else "built-in defaults"
        )
        report = score(load_traces(args.path), pipeline_factory=lambda: build_pipeline(config))
    else:
        policy: Policy | None = None
        if args.stop_threshold is not None:
            policy = Policy(PolicyConfig(stop_threshold=args.stop_threshold))
        header = HARNESS_PIPELINE
        report = score(load_traces(args.path), policy=policy)
    print(header)
    print(report.format())
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
