"""Per-run OpenClaw recording: durable run directories + one pipeline per run.

Three properties this module owes its callers, all of them load-bearing:

- **A finished run is immutable.** Once a run reaches a terminal status
  (:data:`~pathlayer.adapters.openclaw_run_store.TERMINAL_STATUSES`) any further
  hook for that ``runId`` -- a duplicated ``agent_end``, a late tool call -- is
  ignored instead of reopening it. Reopening would restart the sequence counter
  and rewrite ``trace.json`` / ``final.json`` from an empty in-memory run. One
  thing is kept rather than ignored: an ``llm_output`` received after the
  run's ``agent_end``, which is how OpenClaw 2026.7 and later report a run's
  model usage. It is appended to the run's ``late.jsonl`` annex and
  the derived ``report.json`` rebuilt; it never reaches a detector, and every
  other file of the run stays byte-for-byte as it was.
- **A STOP ends analysis, not observation.** By default Pathlayer is a passive
  observer of OpenClaw; with ``enforce=True`` a STOP also blocks the run's
  later tool calls (see :meth:`OpenClawRunRecorder.tool_call_decision`). Either
  way events keep arriving after a STOP -- blocked calls included. They stay
  normalized, ordered and written to ``trace.json``; only the detectors and the
  arbitration stop running.
- **A live recording has no inferred ground truth.** Reaching ``agent_end`` or
  receiving a Pathlayer decision describes the observed outcome, not whether
  the run was truly healthy or pathological. The trace therefore stays at the
  neutral :data:`~pathlayer.validation.traces.UNKNOWN_LABEL` until curation.

OBS-2 adds a fourth: **every finalized run ends with a report**, written from the
run directory itself (``report.json``) -- at ``agent_end`` for a run that ends
normally, and during the startup sweep for one that was cut short, since nothing
else will ever speak for it. Every analyzed line of ``decisions.jsonl`` now
carries the tick that produced it, so the detector chronology a report needs is
durable rather than reconstructed from a live pipeline.

**A failed attempt does not end the run.** OpenClaw runs a loop of attempts
under one ``runId``: after a context-overflow compaction, a timeout compaction
or a provider failover it starts another attempt, and every attempt sends its
own ``agent_end``. An ``agent_end`` that reports a failure (``success: false``,
an ``error``, or a last assistant message that ended in error, see
:func:`~pathlayer.adapters.openclaw_lifecycle.attempt_end_failed`) is
therefore the end of an attempt: the run becomes ``awaiting_retry`` (not
terminal), gets a provisional report, and keeps its pipeline, sequence, cost
and STOP. A later ``before_agent_run`` of the same ``runId`` resumes it; a
model usage report does not, since OpenClaw sends one after every attempt, nor
does a tool call, which can arrive after the failed end it preceded. The run
ends for good at any other ``agent_end``, when the
next run of its session starts (OpenClaw runs one run at a time per session),
or at the startup sweep.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

from pathlayer import __version__
from pathlayer.adapters.http_ingest import HttpIngestAdapter
from pathlayer.adapters.openclaw import (
    SOURCE,
    _validate_input_ratio,
    translate_openclaw_event,
    translate_openclaw_llm_event,
)
from pathlayer.adapters.openclaw_lifecycle import (
    AFTER_TOOL_CALL,
    AGENT_END,
    OpenClawHookKind,
    attempt_end_error,
    attempt_end_failed,
    classify_openclaw_hook,
    extract_openclaw_context,
    extract_openclaw_run_id,
)
from pathlayer.adapters.openclaw_readable import detector_meaning
from pathlayer.adapters.openclaw_report import (
    COST_BUDGET_DISABLED,
    COST_BUDGET_ENABLED,
    COST_BUDGET_STATUS_KEY,
    COST_BUDGET_UNKNOWN,
    cost_manifest_fields,
    tick_columns,
    write_run_report,
)
from pathlayer.adapters.openclaw_resume import (
    build_resume_dossier,
    next_turn_note,
    stop_note_text,
    write_resume_dossier,
)
from pathlayer.adapters.openclaw_run_store import (
    ENDED_BY_NEXT_RUN,
    INTERRUPTED_WHILE_AWAITING_RETRY,
    LISTENER_VERSION,
    SCHEMA_VERSION,
    TERMINAL_STATUSES,
    RunDirectory,
    RunStore,
    append_jsonl,
    atomic_write_json,
    utc_now_iso,
)
from pathlayer.config import PathlayerConfig, StoreSection, build_pipeline
from pathlayer.detectors.budget import BudgetDetector, BudgetState
from pathlayer.detectors.proof import PROOF_METADATA_KEYS
from pathlayer.detectors.proof_producer import ProgressProofProducer, build_producer
from pathlayer.detectors.session import SESSION_METADATA_KEY
from pathlayer.events import EventKind, ToolEvent
from pathlayer.pipeline import Pipeline
from pathlayer.policies.actions import Action, action_name
from pathlayer.postmortem import AWAITING_RETRY_STATUS, SessionReport, TickRecord
from pathlayer.resource_sampling import sample_rss_bytes
from pathlayer.runtime import Scheduler, WatchdogEventSink, stamp_rss, wrap_with_rss_sampling
from pathlayer.session import SessionJournal
from pathlayer.store import (
    PersistentPipeline,
    SQLiteStateStore,
    StateClosedError,
    StateCompatibilityError,
    StateConcurrencyError,
    StateCorruptionError,
    StateIncompleteError,
    StateStoreError,
    StateWriteError,
    configuration_fingerprint,
)
from pathlayer.validation.traces import UNKNOWN_LABEL, Trace, trace_to_dict

logger = logging.getLogger(__name__)

PipelineFactory = Callable[[], Pipeline]
_LIFECYCLE_HOOK = "pathlayer_lifecycle"
# Reserved hook name for a durable proof sidecar record (see
# _handle_tool/_restore_recorded_events). A probe result cannot be recomputed
# from the raw wire payload alone -- replaying it must reconstruct the exact
# enriched event a live PersistentPipeline durably committed, or a resumed
# run's idempotency check (store.py's duplicate-tick comparison) sees a
# mismatched event and raises StateConcurrencyError.
_PROOF_HOOK = "pathlayer_progress_proof"
_CAPTURE_METADATA_KEYS = (*PROOF_METADATA_KEYS, SESSION_METADATA_KEY)


# The answer a ``before_tool_call`` query got, as logged in gate.jsonl.
GATE_BLOCK = "block"
GATE_ALLOW = "allow"
# Identical tool calls (same tool, same arguments) one run may have in flight at
# once before the gate blocks the next. OpenClaw runs the tool calls of one
# assistant message in parallel, and decides every gate query of the batch
# before any of them runs: a STOP that needs failures to be observed can never
# stop such a batch. Four is one below the run of identical actions the default
# pipeline already stops as a loop. The cap never adds a STOP of its own: a
# blocked call comes back from OpenClaw as a failed action, which the adapter
# translates as a GATE_REFUSAL event the action detectors ignore.
DEFAULT_MAX_IDENTICAL_IN_FLIGHT = 4
# Manifest key pinning, per run, that Pathlayer's own refusals are translated
# as GATE_REFUSAL events (see _classifies_refusals).
GATE_REFUSAL_KIND_KEY = "gate_refusal_kind"

# The ``outcome`` of a completed run (see run_outcome).
OUTCOME_OK = "ok"
OUTCOME_ERROR = "error"
OUTCOME_STOPPED = "stopped"
# How long OpenClaw keeps an unconsumed next-turn note: one hour.
NEXT_TURN_NOTE_TTL_MS = 3_600_000
OUTCOME_UNKNOWN = "unknown"


@dataclass(slots=True)
class _ActiveRun:
    directory: RunDirectory
    pipeline: Pipeline
    sequence: int = 0
    started: bool = False
    completed: bool = False
    # Every normalized event of the run, in arrival order -- including those
    # recorded after a passive STOP, which the pipeline's own ``history``
    # deliberately excludes (it stops accumulating once halted).
    events: list[ToolEvent] = field(default_factory=list)
    persistence_reported: bool = False
    # OBS-2 cost attribution only, and only when a budget detector is configured.
    # Advanced event by event so the estimate is already durable in the manifest
    # if the process dies before ``agent_end``; equal by construction to folding
    # ``events`` in one batch (``BudgetDetector.accumulate``).
    cost_state: BudgetState | None = None
    # HTTP hooks and the timer are two producers for one run. They share this
    # re-entrant lock so lifecycle injection, raw journaling and decisions stay
    # in one total order without deadlocking when start_run emits synchronously.
    lock: Any = field(default_factory=threading.RLock)
    runtime_sink: WatchdogEventSink | None = None
    # A lifecycle sink failure can occur after raw/event journaling but before
    # the pipeline commits. Reuse this logical record on the bounded watchdog
    # retry so RUN_START/RUN_TIMEOUT remain unique in raw history and replay.
    runtime_records: dict[EventKind, tuple[dict[str, Any], ToolEvent, int]] = field(
        default_factory=dict
    )
    # An OpenClaw run is a loop of attempts sharing one runId (compaction,
    # timeout, provider failover). A failed agent_end ends an attempt, not the
    # run: the run waits for another attempt with its pipeline, sequence and
    # STOP intact, and its duration watchdog paused (see _end_attempt).
    awaiting_retry: bool = False
    failed_attempts: int = 0
    # The last failed agent_end, (payload, raw record): the run's end if no
    # attempt follows and the next run of its session closes it.
    last_attempt_end: tuple[dict[str, Any], dict[str, Any]] | None = None
    # Digest of the failed agent_end the run is waiting after. The same end
    # arriving again before any new attempt is a repeated delivery, dropped
    # before anything is written (like a duplicated final end). Once a new
    # attempt has started, an identical end is that attempt's own: two attempts
    # can fail with the same error, snapshot and duration.
    last_attempt_end_digest: str | None = None
    # The run's session, kept in memory so finding the session's open run never
    # reads every manifest from disk under the recorder's global lock.
    session_key: str | None = None
    # Tool calls the gate let through and whose after_tool_call has not arrived
    # yet: toolCallId -> the plugin's fingerprint of (tool, arguments). Used
    # only by the gate's cap on identical calls in flight; never analyzed.
    in_flight: dict[str, str] = field(default_factory=dict)
    # Whether a call Pathlayer's gate refused is translated as a GATE_REFUSAL
    # event, which the action detectors ignore. Pinned per run in the manifest
    # (``gate_refusal_kind``): a run recorded before that rule analyzed its
    # refusals as tool calls, and rebuilding it otherwise would diverge from the
    # decisions it already committed.
    classify_refusals: bool = False


@dataclass(frozen=True, slots=True)
class _FinishedRun:
    """A terminal run a payload was addressed to, and the lock its producer held."""

    directory: RunDirectory
    lock: Any = None


def _hook_part(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    return dict(value) if isinstance(value, dict) else {}


def _classifies_refusals(manifest: dict[str, Any]) -> bool:
    """Whether a run translates Pathlayer's refusals as GATE_REFUSAL events.

    Only a run whose manifest pins ``gate_refusal_kind`` does: a run recorded
    with an enforcing gate since Pathlayer 0.1.3. One recorded by 0.1.2 or
    earlier analyzed its refusals as failed tool calls, and a passive recording
    has none to classify.
    """
    return manifest.get(GATE_REFUSAL_KIND_KEY) is True


def _translate_recorded_payload(
    payload: dict[str, Any],
    *,
    internal_lifecycle: bool = False,
    classify_refusals: bool = True,
) -> list[ToolEvent]:
    """Translate external OpenClaw hooks and Pathlayer lifecycle records."""
    if payload.get("hook") != _LIFECYCLE_HOOK:
        return translate_openclaw_event(payload, classify_refusals=classify_refusals)
    if not internal_lifecycle:
        # The hook name is reserved for records synthesized by this recorder.
        # Never promote an externally supplied payload into a trusted timeout
        # merely because it later passes through journal replay.
        return []
    raw = _hook_part(payload, "event")
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    try:
        kind = EventKind(raw.get("kind"))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid recorded Pathlayer lifecycle kind") from exc
    if kind not in {EventKind.RUN_START, EventKind.RUN_TIMEOUT}:
        raise ValueError("recorded Pathlayer lifecycle kind is not a run boundary")
    return [
        ToolEvent(
            tool=str(raw.get("tool") or f"pathlayer_{kind.value}"),
            kind=kind,
            run_id=extract_openclaw_run_id(payload),
            metadata=dict(metadata),
        )
    ]


def _next_turn_note(run_id: str, stop_reason: str | None) -> dict[str, Any]:
    """The note answer for a run Pathlayer stopped: text, idempotency key, TTL.

    The key is the run's, so every moment a note is built for it (the first
    blocked call, the end of the run) hands OpenClaw the same injection.
    """
    return {
        "text": stop_note_text(detector_meaning(stop_reason or "")),
        "idempotencyKey": f"pathlayer:{run_id}",
        "ttlMs": NEXT_TURN_NOTE_TTL_MS,
    }


def _stopped_run_ended(manifest: dict[str, Any]) -> bool:
    """A run Pathlayer stopped that has ended, or whose last attempt failed."""
    if manifest.get("status") == AWAITING_RETRY_STATUS:
        return manifest.get("stopped") is True
    return manifest.get("status") == "completed" and manifest.get("outcome") == OUTCOME_STOPPED


def _write_report(directory: RunDirectory) -> bool:
    """Write a run's OBS-2 report, never letting a failure escape the hook.

    The report is a summary of data that is already durable, so failing to write
    it must not take down the listener -- one unreadable journal would otherwise
    abort the whole startup sweep, or turn a completed run's ``agent_end`` into a
    raised exception. The failure is logged rather than swallowed silently.
    """
    try:
        report = write_run_report(directory)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "could not write the session report for run %r: %s",
            directory.original_run_id,
            exc,
        )
        _write_resume(directory)
        return False
    _write_resume(directory, report)
    return True


def _write_resume(directory: RunDirectory, report: SessionReport | None = None) -> None:
    """Write (or remove) a run's resume dossier, never letting a failure escape.

    Same contract as :func:`_write_report`: the dossier summarizes durable
    files, so a failure costs the dossier only, and is logged. A dossier that
    could not be rebuilt is removed rather than left stale: an older one could
    describe an attempt the run has since recovered from.
    """
    try:
        write_resume_dossier(directory, report)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "could not write the resume dossier for run %r: %s",
            directory.original_run_id,
            exc,
        )
        for path in (directory.resume_json_path, directory.resume_md_path):
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)


def _budget_detector_for(config: PathlayerConfig | None) -> BudgetDetector | None:
    """A detector mirroring the run's budget config, for cost attribution only.

    ``None`` when there is no config or the budget detector is disabled: no
    per-tool estimate was ever computed for such a run, and the report states
    that instead of printing ``$0.00`` as though it had measured something.

    The detector is stateless -- each run carries its own accumulator, which is
    passed in and returned (see
    :meth:`~pathlayer.detectors.budget.BudgetDetector.step`) -- so one instance
    shared across concurrent runs cannot leak one run's spend into another's
    report. Values are already validated: the constructor builds a pipeline from
    the same config first, which rejects an out-of-range ceiling.
    """
    if config is None or not config.detectors.budget.enabled:
        return None
    spec = config.detectors.budget
    return BudgetDetector(
        max_cost_usd=spec.max_cost_usd,
        baseline_usd=spec.baseline_usd,
        default_cost_usd=spec.default_cost_usd,
        tool_costs_usd=spec.tool_costs_usd,
    )


class OpenClawRunRecorder:
    """Record one self-contained run directory per OpenClaw ``runId``."""

    def __init__(
        self,
        runs_root: Path,
        *,
        config: PathlayerConfig | None = None,
        pipeline_factory: PipelineFactory | None = None,
        pathlayer_commit: str | None = None,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        scheduler: Scheduler | None = None,
        sample_rss: Callable[[], int | None] = sample_rss_bytes,
        enforce: bool = False,
        max_identical_in_flight: int = DEFAULT_MAX_IDENTICAL_IN_FLIGHT,
    ) -> None:
        """Record runs under ``runs_root``, one pipeline per ``ctx.runId``.

        ``config`` is a loaded :class:`~pathlayer.config.PathlayerConfig` (see
        :func:`~pathlayer.config.load_config`); omitting it keeps the built-in
        defaults. ``pipeline_factory`` stays available for tests and custom
        wiring and is mutually exclusive with ``config``.

        ``enforce`` makes a STOP block the run's later tool calls through the
        plugin's ``before_tool_call`` query (:meth:`tool_call_decision`). It is
        off by default: the recorder then never blocks anything.

        ``max_identical_in_flight`` caps how many identical tool calls (same
        tool, same arguments, as fingerprinted by the plugin) of one run may be
        running at once; with ``enforce``, the next one is blocked. ``0``
        disables the cap. See :meth:`tool_call_decision`.

        An invalid configuration raises :class:`~pathlayer.config.ConfigError`
        here, at construction: per-run pipelines are built lazily, and the HTTP
        ingest path deliberately swallows handler errors, so a config
        rejected on the first hook instead of at startup would be silent.
        """
        if config is not None and pipeline_factory is not None:
            raise ValueError("pass either config or pipeline_factory, not both")
        if isinstance(max_identical_in_flight, bool) or max_identical_in_flight < 0:
            raise ValueError("max_identical_in_flight must be a non-negative int")
        self._max_identical_in_flight = max_identical_in_flight
        self._store = RunStore(runs_root)
        self._pipeline_factory = pipeline_factory
        self._config: PathlayerConfig | None = None
        self._state_store: SQLiteStateStore | None = None
        self._state_init_error: StateStoreError | None = None
        self._proof_producer: ProgressProofProducer | None = None
        self._session_journal: SessionJournal | None = None
        if pipeline_factory is None:
            # A recorder without an explicit config keeps all of its durable
            # artifacts together under runs_root. Explicit store paths retain
            # their normal cwd-relative configuration semantics.
            effective_config = config or PathlayerConfig()
            _validate_input_ratio(effective_config.pricing.openclaw_input_ratio)
            if effective_config.store.path == StoreSection().path:
                effective_config = replace(
                    effective_config,
                    store=StoreSection(path=str(runs_root / "state.db")),
                )
            build_pipeline(effective_config)  # fail fast before hooks are swallowed
            self._config = effective_config
            if effective_config.pipeline.session_stitching:
                self._session_journal = SessionJournal(
                    effective_config.store.path + ".sessions",
                    fingerprint=configuration_fingerprint(effective_config),
                    tool_masks=effective_config.canonicalization.tool_masks,
                )
            if effective_config.detectors.progress_proof.enabled:
                # Same fail-fast boundary as build_pipeline above: a malformed
                # manifest must reject the recorder at construction, not the
                # first swallowed HTTP hook.
                self._proof_producer = build_producer(
                    effective_config.detectors.progress_proof.manifest_path,
                    effective_config.detectors.progress_proof.probe_command,
                    effective_config.detectors.progress_proof.timeout_seconds,
                )
            try:
                self._state_store = SQLiteStateStore(effective_config.store.path)
            except StateStoreError as error:
                self._state_init_error = error
                logger.exception(
                    "OpenClaw SQLite state is unavailable; raw recording and "
                    "memory-only analysis remain active"
                )
        # Kept for the OBS-2 cost section only: the BUD-3 estimate and the
        # cross-run baseline depend on this config and cannot be recomputed from
        # the run directory later. A recorder wired with a bare
        # ``pipeline_factory`` (tests, custom wiring) has none, and the report
        # says the estimate is unavailable rather than inventing a zero.
        self._budget_detector = _budget_detector_for(config)
        self._pathlayer_commit = pathlayer_commit or _detect_commit_sha()
        self._clock = clock
        self._monotonic = monotonic
        self._scheduler = scheduler
        self._sample_rss = sample_rss
        self._enforce = enforce
        self._lock = threading.Lock()
        self._runs: dict[str, _ActiveRun] = {}
        self._orphan_counters: dict[str, int] = {}
        # Serializes late.jsonl appends and the report rebuilt after each. A leaf
        # lock: nothing else is ever acquired while it is held.
        self._late_lock = threading.Lock()

    @property
    def runs_root(self) -> Path:
        return self._store.root

    def startup(self) -> None:
        """Mark unfinished runs as interrupted; never overwrite completed runs.

        An interrupted run gets its OBS-2 ``report.json`` written here, at the
        only moment anything can: its process is gone, so it will never reach
        ``agent_end``. The report is rebuilt from the run directory, so it
        describes what was actually recorded before the cut -- and its outcome is
        ``interrupted``, never ``completed``.

        This sweep adds no cost figure of its own, and must not: the recording
        process is the only thing that knew the run's budget configuration. It
        persisted the estimate as it went (see :meth:`_cost_fields`), so the
        report reads the last durable value. When even that is missing, the cost
        section reports the estimate as indeterminate rather than blaming a
        detector that may well have been enabled.

        A run left waiting for another attempt also gets its ``trace.json`` here,
        with every recorded event: it used to end at its first failed
        ``agent_end`` with a trace, and keeping it open must not lose that.
        """
        restored: dict[str, tuple[Pipeline, list[ToolEvent]]] = {}
        try:
            if self._session_journal is not None:
                for run in self._store.list_runs():
                    manifest = run.read_manifest()
                    key = manifest.get("session_key")
                    if manifest.get("status") not in TERMINAL_STATUSES and isinstance(key, str):
                        # The interrupted suffix may contain unobserved work.
                        # Existing frozen decisions still replay; future turns
                        # must not bridge that unknown suffix, so the window
                        # restarts after it.
                        self._session_journal.mark_gap(
                            source=SOURCE, session_key=key, reason="interrupted_run"
                        )
            if self._state_init_error is not None:
                for run in self._store.list_runs():
                    if run.read_manifest().get("status") not in TERMINAL_STATUSES:
                        self._record_persistence_error(run, self._state_init_error)
            elif self._state_store is not None:
                for run in self._store.list_runs():
                    manifest = run.read_manifest()
                    if (
                        manifest.get("status") in TERMINAL_STATUSES
                        or manifest.get("state_durable") is False
                    ):
                        continue
                    try:
                        try:
                            pipeline = self._new_pipeline(run.original_run_id)
                            _, events = self._restore_recorded_events(run, pipeline)
                            restored[run.dir_name] = (pipeline, events)
                            assert isinstance(pipeline, PersistentPipeline)
                            pipeline.close("interrupted")
                            self._record_pipeline_durability(run, pipeline)
                        except StateClosedError:
                            snapshot = self._state_store.read_scope(run.original_run_id)
                            if snapshot.status in {"completed", "interrupted"}:
                                run.update_manifest(
                                    status=snapshot.status,
                                    ended_at=run.read_manifest().get("ended_at") or utc_now_iso(),
                                )
                                # Terminal here means the sweep below will not
                                # see this run, so its report is written now.
                                _write_report(run)
                    except StateStoreError as error:
                        logger.exception(
                            "could not restore durable state for OpenClaw run %r",
                            run.original_run_id,
                        )
                        self._record_persistence_error(run, error)
        finally:
            self._seal_awaiting_runs(restored)
            for run in self._store.mark_unfinished_as_interrupted():
                _write_report(run)

    def _seal_awaiting_runs(self, restored: dict[str, tuple[Pipeline, list[ToolEvent]]]) -> None:
        """Write the final trace of every run the sweep finds after a failed attempt.

        That is a run waiting for another attempt, or one cut during a later
        attempt: either already journaled an ``agent_end``, and would have had a
        trace had its first attempt been its end.

        The trace holds every recorded event, rebuilt from the raw journal --
        the same events a live run would have written. ``restored`` reuses a
        replay the durable-state pass already made, so the session journal is
        never consulted twice for one run. A failure only costs that run its
        trace: the sweep still marks it interrupted and writes its report.
        """
        try:
            runs = self._store.list_runs()
        except (OSError, ValueError):
            logger.exception("could not list OpenClaw runs to seal those awaiting an attempt")
            return
        for run in runs:
            try:
                manifest = run.read_manifest()
                waiting = manifest.get("status") == AWAITING_RETRY_STATUS
                if not waiting and (
                    manifest.get("status") in TERMINAL_STATUSES or not _failed_attempt_ends(run)
                ):
                    continue
                entry = restored.get(run.dir_name)
                if entry is None:
                    pipeline = self._memory_pipeline()
                    _, events = self._restore_recorded_events(run, pipeline)
                else:
                    pipeline, events = entry
                failed_ends = _failed_attempt_ends(run)
                last_error = (
                    attempt_end_error(_hook_part(failed_ends[-1][0], "event"))
                    if failed_ends
                    else None
                )
                health, health_reason = evaluate_health(pipeline, success=False, error=last_error)
                metadata: dict[str, Any] = {
                    "run_id": run.original_run_id,
                    "session_key": manifest.get("session_key"),
                    "agent_id": manifest.get("agent_id"),
                    "recorded_at": utc_now_iso(),
                    "health_reason": health_reason,
                    "failed_attempts": len(failed_ends),
                }
                if waiting:
                    metadata[INTERRUPTED_WHILE_AWAITING_RETRY] = True
                trace = Trace(
                    label=health,
                    description=f"Recorded OpenClaw run {run.original_run_id}",
                    events=list(events),
                    metadata=metadata,
                )
                atomic_write_json(run.trace_path, trace_to_dict(trace))
                if waiting:
                    sealed: dict[str, Any] = {INTERRUPTED_WHILE_AWAITING_RETRY: True}
                    if last_error is not None:
                        sealed["error"] = last_error
                    run.update_manifest(**sealed)
            except (OSError, ValueError, KeyError, TypeError, StateStoreError):
                logger.exception(
                    "could not write the trace of OpenClaw run %r, left waiting for an attempt",
                    run.original_run_id,
                )

    def _new_pipeline(self, run_id: str) -> Pipeline:
        if self._pipeline_factory is not None:
            return self._pipeline_factory()
        assert self._config is not None
        if self._state_store is None:
            return build_pipeline(self._config)
        return build_pipeline(self._config, state_key=run_id, store=self._state_store)

    def _memory_pipeline(self) -> Pipeline:
        if self._pipeline_factory is not None:
            return self._pipeline_factory()
        assert self._config is not None
        return build_pipeline(self._config)

    @staticmethod
    def _error_category(error: StateStoreError) -> str:
        return type(error).__name__

    def _record_persistence_error(self, directory: RunDirectory, error: StateStoreError) -> None:
        directory.update_manifest(
            state_durable=False,
            persistence_error=self._error_category(error),
        )

    def _record_pipeline_durability(self, directory: RunDirectory, pipeline: Pipeline) -> None:
        if not isinstance(pipeline, PersistentPipeline) or pipeline.durable:
            return
        error = pipeline.persistence_error
        directory.update_manifest(
            state_durable=False,
            persistence_error=self._error_category(error)
            if error is not None
            else "StateStoreError",
        )

    def _interrupt_active_run(self, active: _ActiveRun, error: StateStoreError) -> None:
        """Contain an incompatible live history without losing its raw journal."""
        if isinstance(active.pipeline, PersistentPipeline):
            active.pipeline.abandon_persistence(error)
        self._finalize_interrupted_run(active.directory, error=error, active=active)

    def _finalize_interrupted_run(
        self,
        directory: RunDirectory,
        *,
        error: StateStoreError | None = None,
        active: _ActiveRun | None = None,
    ) -> None:
        """Make one interrupted run terminal and leave its report behind.

        Every caller that discovers an unrecoverable persistence state goes
        through this seam. Otherwise setting the terminal manifest status and
        returning would make the startup sweep skip the run forever, leaving no
        ``report.json``. For a live run, persist the cost accumulator *after* the
        failing event was folded so the controlled interruption does not lose
        its final known spend.
        """
        if active is not None:
            # Stop timer production before any filesystem write below: this is
            # already an error path, so even the manifest update may fail.
            active.completed = True
            if active.runtime_sink is not None:
                active.runtime_sink.end_run()
        fields: dict[str, Any] = {
            "status": "interrupted",
            "ended_at": utc_now_iso(),
        }
        if active is not None:
            fields.update(
                event_count=active.sequence,
                stopped=active.pipeline.stopped,
                **self._cost_fields(active),
            )
            active.persistence_reported = True
        if error is not None:
            try:
                self._record_persistence_error(directory, error)
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception(
                    "could not persist the interruption error for OpenClaw run %r",
                    directory.original_run_id,
                )
        try:
            directory.update_manifest(**fields)
        except (OSError, ValueError, KeyError, TypeError):
            logger.exception(
                "could not persist terminal interruption metadata for OpenClaw run %r",
                directory.original_run_id,
            )
        _write_report(directory)
        if active is not None:
            with self._lock:
                self._runs.pop(directory.original_run_id, None)

    def process_payload(self, payload: Any) -> None:
        """Record one forwarded hook payload.

        A payload addressed to an already finished run is dropped before
        anything is written, so a duplicated ``agent_end`` leaves every file --
        and the sequence counter -- exactly as the first one left them.
        """
        if not isinstance(payload, dict):
            raise ValueError(f"OpenClaw payload must be an object, got {type(payload).__name__}")
        if payload.get("hook") == _LIFECYCLE_HOOK:
            raise ValueError(f"OpenClaw hook {_LIFECYCLE_HOOK!r} is reserved for Pathlayer")
        if payload.get("hook") == _PROOF_HOOK:
            raise ValueError(f"OpenClaw hook {_PROOF_HOOK!r} is reserved for Pathlayer")
        hook_kind = classify_openclaw_hook(payload)
        if hook_kind is OpenClawHookKind.TOOL_DECISION:
            # A decision query (see tool_call_decision), not an observation:
            # never journaled, never analyzed, and it never creates a run.
            return
        run_id = extract_openclaw_run_id(payload)
        if hook_kind is OpenClawHookKind.COMPACTION:
            # OpenClaw sends compaction hooks with the session key only. They
            # are a fact about the session's current run, never a run of their
            # own: no orphan directory, and dropped when that run is unknown.
            run_id = run_id or self._current_session_run_id(payload)
            if run_id is None:
                return
            with self._lock:
                if run_id not in self._runs:
                    return
        if run_id is None:
            run_id = self._orphan_run_id(payload)
        elif hook_kind is OpenClawHookKind.RUN_START:
            self._close_superseded_runs(run_id, payload)
        active = self._get_or_create_run(run_id, payload, hook_kind)
        if isinstance(active, _FinishedRun):
            self._record_late_cost(active, payload, hook_kind)
            return
        if active is None:
            return
        with active.lock:
            if hook_kind is OpenClawHookKind.TOOL:
                call_id = _hook_part(payload, "event").get("toolCallId")
                if isinstance(call_id, str):
                    active.in_flight.pop(call_id, None)
            elif hook_kind in {OpenClawHookKind.RUN_START, OpenClawHookKind.RUN_END}:
                # An attempt boundary: no tool call of the run is running.
                active.in_flight.clear()
            if active.completed:
                self._record_late_cost(_FinishedRun(active.directory), payload, hook_kind)
                return
            if (
                hook_kind is OpenClawHookKind.RUN_END
                and active.awaiting_retry
                and _attempt_end_digest(payload) == active.last_attempt_end_digest
            ):
                # The end the run is already waiting after, delivered again: no
                # new attempt started in between, so it ends nothing new. It is
                # dropped before anything is written, exactly like a duplicated
                # end of a finished run.
                return
            if active.awaiting_retry and hook_kind is OpenClawHookKind.RUN_START:
                # Only a new attempt's start proves the run is alive again. A
                # usage report does not: OpenClaw sends one after every attempt,
                # failed or not. Nor does a tool call: the plugin posts hooks
                # without ordering them, so the failed attempt's last tool call
                # can arrive after its end. It is recorded and analyzed like any
                # other, but leaves the run waiting and the watchdog paused.
                self._resume_attempt(active)
            assert active.runtime_sink is not None
            if any(event.kind is EventKind.RUN_START for event in active.pipeline.history):
                # Reattachment happens under the recorder's global map lock;
                # re-arm only after it is released so an immediately overdue
                # callback can safely finalize/remove this run.
                active.runtime_sink.start_run()
            elif hook_kind in {OpenClawHookKind.TOOL, OpenClawHookKind.LLM}:
                # A missing before_agent_run must not disable RES-2. Start at
                # the first observable tool boundary and make the unmeasured
                # prefix explicit in logs, matching the generic sink fallback.
                active.runtime_sink.start_run(fallback=True)
            if active.completed:
                self._record_late_cost(_FinishedRun(active.directory), payload, hook_kind)
                return
            # OpenClaw processes tool hooks itself rather than forwarding them
            # through WatchdogEventSink.__call__. Preserve the same delayed-
            # scheduler guarantee explicitly at every observed HTTP boundary,
            # Check before reserving the external sequence so the raw source of
            # truth and live processing share one total order. A successful
            # passive STOP still records the payload below as not analyzed; a
            # controlled interruption does not append past its terminal state.
            active.runtime_sink.check_deadline()
            if active.completed:
                self._record_late_cost(_FinishedRun(active.directory), payload, hook_kind)
                return
            record = self._append_raw(active, payload)
            if hook_kind is OpenClawHookKind.RUN_START:
                self._handle_run_start(active, payload, record)
            elif hook_kind is OpenClawHookKind.TOOL:
                self._handle_tool(active, payload, record)
                if active.awaiting_retry and not active.completed:
                    # A late tool call of the failed attempt can still select a
                    # STOP: the provisional manifest and report say so now, not
                    # only once the run is closed.
                    active.directory.update_manifest(stopped=active.pipeline.stopped)
                    _write_report(active.directory)
            elif hook_kind is OpenClawHookKind.LLM:
                self._handle_llm(active, payload, record)
                if active.awaiting_retry and not active.completed:
                    # The usage of the attempt that just failed: still this
                    # run's spend, so the provisional report is rebuilt with it.
                    _write_report(active.directory)
            elif hook_kind is OpenClawHookKind.RUN_END:
                self._handle_run_end(active, payload, record)
            else:
                active.directory.update_manifest(event_count=active.sequence)

    def tool_call_decision(self, payload: Any) -> dict[str, Any] | None:
        """Answer a ``before_tool_call`` query: block the tool calls of a stopped run.

        Without ``enforce`` the answer is always ``None``: OpenClaw runs every
        tool call. With it, every tool call of a run whose pipeline has stopped
        gets ``{"block": True, "blockReason": ...}``; any other run, an unknown
        run, a finished run and any other hook get ``None``. A run waiting for
        another attempt after a failed ``agent_end`` is not finished: its next
        attempt's tool calls stay blocked. A block caused by a STOP also carries
        ``"next_turn_note"`` (text, idempotency key, TTL): OpenClaw awaits this
        hook, so the note can be queued before the turn ends and before any next
        turn's prompt is built. A block by the identical-call cap carries none.

        Every query about a run being recorded is logged with its answer in the
        run's ``gate.jsonl`` (see :meth:`_log_gate`), with or without
        ``enforce``. Nothing else is written: no raw journal line, no decision,
        no new run, so recordings and their replay are the same with or without
        enforcement. A STOP is enforced from the first query that arrives after
        the event that triggered it has been processed; the reference plugin
        waits (for a bounded time) for its previous forward of the run before
        asking.
        """
        if classify_openclaw_hook(payload) is not OpenClawHookKind.TOOL_DECISION:
            return None
        run_id = extract_openclaw_run_id(payload)
        if run_id is None:
            return None
        with self._lock:
            active = self._runs.get(run_id)
        if active is None:
            return None
        event = _hook_part(payload, "event")
        tool_name = event.get("toolName")
        call_id = event.get("toolCallId")
        digest = event.get("paramsDigest")
        with active.lock:
            if active.completed:
                return None
            stopped = active.pipeline.stopped
            reason: str | None = None
            stop_reason: str | None = None
            identical = 0
            if stopped:
                post_mortem = active.pipeline.post_mortem
                reason = post_mortem.reason if post_mortem is not None else "stop"
                stop_reason = post_mortem.reason if post_mortem is not None else None
            elif isinstance(digest, str) and digest and self._max_identical_in_flight:
                identical = sum(1 for other in active.in_flight.values() if other == digest)
                if identical >= self._max_identical_in_flight:
                    reason = (
                        f"identical calls in flight: {identical} {tool_name} call(s) with "
                        "the same arguments already running"
                    )
            capped = not stopped and reason is not None
            block = self._enforce and (stopped or capped)
            if not block and isinstance(call_id, str) and isinstance(digest, str) and digest:
                active.in_flight[call_id] = digest
            self._log_gate(
                active,
                payload,
                block=block,
                stopped=stopped,
                reason=reason,
                cap_exceeded=capped,
            )
        if not block:
            return None
        logger.info("blocking tool call %r of OpenClaw run %r (%s)", tool_name, run_id, reason)
        if capped:
            return {
                "block": True,
                "blockReason": (
                    f"Pathlayer blocked this call ({reason}). This exact call is already "
                    "running: use its result and do not call it again."
                ),
            }
        answer: dict[str, Any] = {
            "block": True,
            "blockReason": (
                f"Pathlayer stopped this run ({reason}). Do not call more tools: "
                "report your progress and what blocked you."
            ),
        }
        # An enforced STOP just blocked a call: the note for the session's next
        # turn rides on this answer. OpenClaw awaits the gate but not
        # ``agent_end``, so this is the earliest point the note can be queued
        # before the next turn's prompt is built. Built outside the run's lock,
        # from facts read under it: no dossier, no file.
        answer["next_turn_note"] = _next_turn_note(run_id, stop_reason)
        return answer

    def decision(self, payload: Any) -> dict[str, Any] | None:
        """The answer to one ingest request: a gate decision, or a next-turn note.

        A ``before_tool_call`` query gets :meth:`tool_call_decision`'s answer; an
        ``agent_end`` gets :meth:`next_turn_note_for`'s. Any other hook gets none.
        The HTTP listener does not call this: it runs the two halves apart, the
        gate under the ingest lock and the note after releasing it (see
        :meth:`attach_http`).
        """
        if classify_openclaw_hook(payload) is OpenClawHookKind.RUN_END:
            return self.next_turn_note_for(payload)
        return self.tool_call_decision(payload)

    def next_turn_note_for(self, payload: Any) -> dict[str, Any] | None:
        """Answer an ``agent_end`` with the note the session's next turn should get.

        Only while enforcement is on, for a run Pathlayer stopped *and* blocked a
        call of (a STOP that blocked nothing gets none): ``{"next_turn_note":
        {"text", "idempotencyKey", "ttlMs"}}``. That covers a run completed as
        stopped and a stopped run whose failed ``agent_end`` left it
        ``awaiting_retry`` (it may never be retried; the key makes a later end
        of the same run a duplicate while the note is pending). This is the
        fallback: the same note already rides on the first blocked call's gate
        answer (:meth:`tool_call_decision`), which OpenClaw awaits, unlike
        ``agent_end``. A healthy run,
        an error Pathlayer did not cause, a passive recording and an unknown run
        get ``None``. It is read-only: nothing is written and the run's state
        machine is untouched, so the recording, its replay and every decision
        are unchanged.
        The text is built from the dossier's template lines (no argument, no
        error text); the plugin enqueues it in OpenClaw. Delivery is not observed.
        """
        if not self._enforce or classify_openclaw_hook(payload) is not OpenClawHookKind.RUN_END:
            return None
        run_id = extract_openclaw_run_id(payload)
        if run_id is None:
            return None
        try:
            run = self._store.resolve_run(run_id)
            if run is None:
                return None
            manifest = run.read_manifest()
            if not _stopped_run_ended(manifest):
                return None
            dossier = build_resume_dossier(run)
            text = next_turn_note(dossier) if dossier is not None else None
        except (OSError, ValueError, KeyError, TypeError):
            logger.warning("could not build the next-turn note of run %r", run_id, exc_info=True)
            return None
        if text is None:
            return None
        logger.info("next-turn note for the session of OpenClaw run %r", run_id)
        return {
            "next_turn_note": {
                "text": text,
                "idempotencyKey": f"pathlayer:{run_id}",
                "ttlMs": NEXT_TURN_NOTE_TTL_MS,
            }
        }

    def _log_gate(
        self,
        active: _ActiveRun,
        payload: dict[str, Any],
        *,
        block: bool,
        stopped: bool,
        reason: str | None,
        cap_exceeded: bool = False,
    ) -> None:
        """Append one gate query and its answer to the run's ``gate.jsonl``.

        ``decision`` is what OpenClaw was told (``block`` or ``allow``);
        ``run_stopped`` says whether the run was stopped at that moment, so a
        passive recording shows which calls an enforced one would have blocked;
        ``cap_exceeded`` does the same for the cap on identical calls in flight.
        ``answered_at`` is when the answer was computed, under the run's lock:
        the moment that orders it against a STOP. The line is flushed, not
        fsynced: the log is diagnostic, a torn last line is tolerated by its
        readers, and an fsync on the gate's critical path could outlast the
        plugin's budget and turn a block into a fail-open. A failure to log
        never changes the answer: it is logged and dropped.
        """
        event = _hook_part(payload, "event")
        record = {
            "answered_at": utc_now_iso(),
            "tool_call_id": event.get("toolCallId"),
            "tool_name": event.get("toolName"),
            "params_digest": event.get("paramsDigest"),
            "decision": GATE_BLOCK if block else GATE_ALLOW,
            "run_stopped": stopped,
            "cap_exceeded": cap_exceeded,
            "reason": reason,
            "enforced": self._enforce,
        }
        try:
            with active.directory.gate_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            logger.exception(
                "could not log a gate query of OpenClaw run %r", active.directory.original_run_id
            )

    def attach_http(self, *, host: str = "127.0.0.1", port: int = 0) -> HttpIngestAdapter:
        """Start loopback ingest that routes payloads to this recorder.

        Responses carry :meth:`decision`'s answer under ``decision``: the gate's answer
        to a ``before_tool_call`` query, a next-turn note for the ``agent_end`` of a
        run Pathlayer stopped.
        """

        def _ingest_translator(payload: Any) -> list[ToolEvent]:
            self.process_payload(payload)
            return []

        adapter = HttpIngestAdapter(
            lambda _event: None,
            translators={SOURCE: _ingest_translator},
            host=host,
            port=port,
            # The gate answers under the adapter's lock, which orders it after
            # every event already ingested. The note of an ``agent_end`` rebuilds
            # a dossier from the run's files: it runs after the lock is released.
            deciders={SOURCE: self.tool_call_decision},
            deferred_deciders={SOURCE: self.next_turn_note_for},
        )
        adapter.attach()
        return adapter

    def _record_late_cost(
        self, finished: _FinishedRun, payload: dict[str, Any], hook_kind: OpenClawHookKind
    ) -> None:
        """Keep a cost hook addressed to an already finished run.

        Only ``llm_output`` carries a cost; any other late hook is still ignored.
        The payload goes to the append-only ``late.jsonl`` annex -- never to the
        raw journal, the trace, the decisions or a detector -- so the run keeps
        its immutable record and the report can still attribute the spend to the
        run the source named. Taking the run's own lock first waits out an
        ``agent_end`` still finalizing, so the rebuilt report sees its files.
        """
        if hook_kind is not OpenClawHookKind.LLM:
            return
        if finished.lock is not None:
            with finished.lock:
                self._append_late(finished.directory, payload)
        else:
            self._append_late(finished.directory, payload)

    def _append_late(self, directory: RunDirectory, payload: dict[str, Any]) -> None:
        with self._late_lock:
            append_jsonl(
                directory.late_events_path,
                {
                    "received_at": utc_now_iso(),
                    "after_status": directory.read_manifest().get("status"),
                    "hook": payload.get("hook"),
                    "payload": payload,
                },
            )
            _write_report(directory)

    def _current_session_run_id(self, payload: dict[str, Any]) -> str | None:
        """The one run of the payload's session this process is recording, if any.

        OpenClaw runs one run at a time per session (its session lane has a
        concurrency of 1), so a single open run of the session is the run the
        hook belongs to. Zero or several open runs: no attribution.
        """
        session_key = extract_openclaw_context(payload).session_key
        if session_key is None:
            return None
        with self._lock:
            candidates = [
                run_id
                for run_id, active in self._runs.items()
                if not active.completed and active.session_key == session_key
            ]
        return candidates[0] if len(candidates) == 1 else None

    def _orphan_run_id(self, payload: dict[str, Any]) -> str:
        context = extract_openclaw_context(payload)
        key = context.session_key or "unknown"
        counter = self._orphan_counters.get(key, 0) + 1
        self._orphan_counters[key] = counter
        return f"orphan-{key}-{counter}-{uuid.uuid4().hex[:8]}"

    def _get_or_create_run(
        self, run_id: str, payload: dict[str, Any], hook_kind: OpenClawHookKind
    ) -> _ActiveRun | _FinishedRun | None:
        """Return the active run for ``run_id``, or say it is finished.

        Three cases: a run this process is already recording (returned as is), a
        run directory left behind by an earlier listener (re-attached, resuming
        its sequence rather than restarting at 1), and a terminal run (never
        reopened -- a :class:`_FinishedRun`). ``None`` when the run could not be
        opened at all.
        """
        with self._lock:
            active = self._runs.get(run_id)
            if active is not None:
                status = active.directory.read_manifest().get("status")
                if status in TERMINAL_STATUSES:
                    self._runs.pop(run_id, None)
                    return _FinishedRun(active.directory, active.lock)
                return active
            existing = self._store.resolve_run(run_id)
            if existing is not None:
                return self._reattach(existing, run_id, payload, hook_kind)
            context = extract_openclaw_context(payload)
            status = "started" if hook_kind is OpenClawHookKind.RUN_START else "orphan"
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "dir_name": None,  # filled by store
                "session_key": context.session_key,
                "agent_id": context.agent_id,
                "status": status,
                "started_at": utc_now_iso(),
                "ended_at": None,
                "event_count": 0,
                # Execution status and health verdict are separate fields on
                # purpose: reaching ``completed`` says the run ended, never that
                # it was sound. The verdict stays neutral until ``agent_end``
                # lets :func:`evaluate_health` describe the observed outcome;
                # live capture itself never promotes the curated label.
                "health": UNKNOWN_LABEL,
                "health_reason": None,
                "stopped": False,
                "pathlayer_version": __version__,
                "pathlayer_commit": self._pathlayer_commit,
                "listener_version": LISTENER_VERSION,
                "llm_pricing_snapshot": self._pricing_snapshot(),
                # Only a gate that blocks can refuse a call: a passive recorder
                # never classifies one, so a payload merely shaped like a
                # refusal cannot hide a failure from its detectors.
                GATE_REFUSAL_KIND_KEY: self._enforce,
                "openclaw_model": _extract_model(payload),
                "openclaw_provider": _extract_provider(payload),
                "workspace": _extract_workspace(payload),
                COST_BUDGET_STATUS_KEY: (
                    COST_BUDGET_UNKNOWN
                    if self._pipeline_factory is not None
                    else (
                        COST_BUDGET_DISABLED
                        if self._budget_detector is None
                        else COST_BUDGET_ENABLED
                    )
                ),
            }
            if self._pipeline_factory is None:
                manifest["state_durable"] = self._state_store is not None
                manifest["persistence_error"] = (
                    self._error_category(self._state_init_error)
                    if self._state_init_error is not None
                    else None
                )
            directory = self._store.open_or_create(run_id, manifest=manifest)
            manifest["dir_name"] = directory.dir_name
            atomic_write_json(directory.manifest_path, manifest)
            try:
                pipeline = self._new_pipeline(run_id)
            except (
                StateCompatibilityError,
                StateCorruptionError,
                StateIncompleteError,
                StateClosedError,
            ) as error:
                logger.exception("incompatible durable state for OpenClaw run %r", run_id)
                self._finalize_interrupted_run(directory, error=error)
                return None
            except StateStoreError as error:
                logger.exception("durable state unavailable for OpenClaw run %r", run_id)
                self._record_persistence_error(directory, error)
                pipeline = self._memory_pipeline()
            active = _ActiveRun(
                directory=directory,
                pipeline=pipeline,
                cost_state=self._initial_cost_state(),
                session_key=context.session_key,
                classify_refusals=_classifies_refusals(manifest),
            )
            self._arm_runtime(active)
            self._runs[run_id] = active
            return active

    def _reattach(
        self,
        existing: RunDirectory,
        run_id: str,
        payload: dict[str, Any],
        hook_kind: OpenClawHookKind,
    ) -> _ActiveRun | _FinishedRun | None:
        """Adopt an on-disk run directory this process is not yet recording.

        A terminal run is never adopted: it keeps its files and its sequence,
        and the payload is dropped (the duplicated ``agent_end`` case). A
        non-terminal directory -- a listener restarted without the startup
        sweep -- is adopted with its sequence resumed from ``event_count``, so
        ``events.raw.jsonl`` keeps strictly increasing sequence numbers instead
        of restarting at 1. Its manifest is kept as is (never overwritten with a
        fresh, empty one).
        """
        manifest = existing.read_manifest()
        status = manifest.get("status")
        if status in TERMINAL_STATUSES:
            if hook_kind is OpenClawHookKind.LLM:
                # OpenClaw reports a run's model usage after its agent_end: the
                # normal order, not an anomaly worth a warning on every run.
                logger.info(
                    "usage report for finished run %r (status=%s) kept in its late annex",
                    run_id,
                    status,
                )
            else:
                logger.warning(
                    "%r hook for finished run %r (status=%s): a terminal run is never "
                    "reopened; the hook is dropped",
                    payload.get("hook"),
                    run_id,
                    status,
                )
            return _FinishedRun(existing)
        logger.debug("re-attaching to unfinished run %r (status=%s)", run_id, status)
        persistence_reported = manifest.get("state_durable") is False
        if persistence_reported:
            logger.warning(
                "interrupting OpenClaw run %r: its SQLite journal is only a prefix",
                run_id,
            )
            self._finalize_interrupted_run(existing)
            return None
        try:
            pipeline = self._new_pipeline(run_id)
        except (
            StateCompatibilityError,
            StateCorruptionError,
            StateIncompleteError,
            StateClosedError,
        ) as error:
            logger.exception("incompatible durable state for OpenClaw run %r", run_id)
            self._finalize_interrupted_run(existing, error=error)
            return None
        except StateStoreError as error:
            logger.exception("durable state unavailable for OpenClaw run %r", run_id)
            self._record_persistence_error(existing, error)
            pipeline = self._memory_pipeline()
            persistence_reported = True
        if self._state_init_error is not None and not persistence_reported:
            self._record_persistence_error(existing, self._state_init_error)
            persistence_reported = True
        try:
            sequence, events = self._restore_recorded_events(existing, pipeline)
        except (StateConcurrencyError, StateCompatibilityError, StateCorruptionError) as error:
            logger.exception("durable/raw journal divergence for OpenClaw run %r", run_id)
            if isinstance(pipeline, PersistentPipeline):
                pipeline.abandon_persistence(error)
            self._finalize_interrupted_run(existing, error=error)
            return None
        except StateStoreError as error:
            logger.exception("durable state failed while reattaching OpenClaw run %r", run_id)
            self._record_persistence_error(existing, error)
            persistence_reported = True
            pipeline = self._memory_pipeline()
            sequence, events = self._restore_recorded_events(existing, pipeline)
        if isinstance(pipeline, PersistentPipeline) and not pipeline.durable:
            self._record_pipeline_durability(existing, pipeline)
            persistence_reported = True
            pipeline = self._memory_pipeline()
            sequence, events = self._restore_recorded_events(existing, pipeline)
        sequence = max(sequence, _as_int(manifest.get("event_count")))
        session_key = manifest.get("session_key")
        active = _ActiveRun(
            directory=existing,
            pipeline=pipeline,
            session_key=session_key if isinstance(session_key, str) else None,
            sequence=sequence,
            started=existing.request_path.is_file(),
            events=events,
            persistence_reported=persistence_reported,
            classify_refusals=_classifies_refusals(manifest),
            # The replayed events are part of this run's spend: fold them in one
            # batch so the resumed accumulator matches an uninterrupted one.
            cost_state=(
                None if self._budget_detector is None else self._budget_detector.accumulate(events)
            ),
        )
        self._arm_runtime(active)
        attempt_ends = _failed_attempt_ends(existing)
        active.failed_attempts = len(attempt_ends)
        if status == AWAITING_RETRY_STATUS:
            # Same paused watchdog as a live failed attempt: only a resuming
            # hook may re-arm it (see process_payload).
            active.awaiting_retry = True
            active.last_attempt_end = attempt_ends[-1] if attempt_ends else None
            if attempt_ends:
                active.last_attempt_end_digest = _attempt_end_digest(attempt_ends[-1][0])
            assert active.runtime_sink is not None
            active.runtime_sink.end_run()
        self._runs[run_id] = active
        return active

    def _arm_runtime(self, active: _ActiveRun) -> None:
        # Tool-call events never reach this sink -- OpenClaw processes
        # tool hooks itself, see _handle_tool -- so they are stamped directly
        # there via self._sample_rss instead. RSS sampling is stateless (a
        # live current reading, not a growth delta), so no per-run object
        # needs to be shared between the two call sites.
        inner_sink = wrap_with_rss_sampling(
            partial(self._handle_runtime_event, active),
            max_duration_seconds=active.pipeline.max_duration_seconds,
            sample=self._sample_rss,
        )
        active.runtime_sink = WatchdogEventSink(
            inner_sink,
            max_duration_seconds=active.pipeline.max_duration_seconds,
            history=lambda: active.pipeline.history,
            clock=self._clock,
            monotonic=self._monotonic,
            scheduler=self._scheduler,
            terminal=lambda: active.completed or active.pipeline.stopped,
            logger=logger,
            lock=active.lock,
        )

    def _initial_cost_state(self) -> BudgetState | None:
        """A fresh cost accumulator, or ``None`` when no budget detector is wired."""
        return None if self._budget_detector is None else self._budget_detector.create_state()

    def _restore_recorded_events(
        self, directory: RunDirectory, pipeline: Pipeline
    ) -> tuple[int, list[ToolEvent]]:
        """Rebuild an unfinished run from its durable raw journal.

        Re-attaching only the sequence counter would make a later ``trace.json``
        omit every pre-restart event and would restart decision indexes at zero.
        The raw JSONL journal is the durable source of truth, so replay its tool
        payloads into a fresh pipeline without writing duplicate decisions.

        ANC-2's proof sidecar records (``_PROOF_HOOK``, durably journaled by
        ``_handle_tool`` alongside the tool event they enriched) are collected
        first and re-applied by ``event_id`` below -- never replayed as events
        of their own, and never re-derived by re-probing: a live probe result
        cannot be recomputed from the raw wire payload alone, and the
        reconstructed event must match byte-for-byte what a live
        ``PersistentPipeline`` already durably committed, or its duplicate-tick
        idempotency check (see ``store.py``) raises ``StateConcurrencyError``.
        """
        if not directory.raw_events_path.is_file():
            return 0, []
        lines = directory.raw_events_path.read_text(encoding="utf-8").splitlines()
        # Whichever of PROOF_METADATA_KEYS the sidecar carries: a proof, a
        # proof plus an unobserved marker, or a marker alone. Sidecars
        # journaled before the marker existed carry the first two keys only.
        proofs_by_event_id: dict[str, dict[str, dict[str, Any]]] = {}
        for line in lines:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # malformed JSON is re-raised properly by the pass below
            if not isinstance(record, dict) or record.get("hook") != _PROOF_HOOK:
                continue
            sidecar = record.get("payload")
            if not isinstance(sidecar, dict):
                continue
            event_id = sidecar.get("for_event_id")
            # In the sidecar's own order, which is the order attach() wrote the
            # keys into the live event: the durable event codec preserves
            # mapping order, so any other order makes the restored event
            # differ from the committed one (StateConcurrencyError).
            payloads = {
                key: value
                for key, value in sidecar.items()
                if key in _CAPTURE_METADATA_KEYS and isinstance(value, dict)
            }
            if isinstance(event_id, str) and payloads:
                proofs_by_event_id.setdefault(event_id, {}).update(payloads)

        classify_refusals = _classifies_refusals(directory.read_manifest())
        sequence = 0
        events: list[ToolEvent] = []
        for line_number, line in enumerate(lines, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {directory.raw_events_path} at line {line_number}"
                ) from exc
            if isinstance(record, dict):
                # Sidecars occupy a real slot in the append-only raw journal.
                # Include them when recovering the next sequence even though
                # they are folded into their tool event rather than replayed as
                # events themselves. Otherwise a crash after the sidecar fsync
                # but before the manifest update can make reattachment reuse
                # the sidecar's sequence number.
                sequence = max(sequence, _as_int(record.get("sequence")))
            if isinstance(record, dict) and record.get("hook") == _PROOF_HOOK:
                continue  # already folded into proofs_by_event_id above
            if not isinstance(record, dict) or not isinstance(record.get("payload"), dict):
                raise ValueError(
                    f"invalid record in {directory.raw_events_path} at line {line_number}"
                )
            internal_lifecycle = record.get("internal_lifecycle") is True
            translated = _translate_recorded_payload(
                record["payload"],
                internal_lifecycle=internal_lifecycle,
                classify_refusals=classify_refusals,
            )
            if self._config is not None and record["payload"].get("hook") == "llm_output":
                if (
                    directory.read_manifest().get("llm_pricing_snapshot")
                    != self._pricing_snapshot()
                ):
                    raise StateCompatibilityError(
                        "OpenClaw LLM pricing changed or was not recorded; use a new run id"
                    )
                translated.extend(
                    translate_openclaw_llm_event(
                        record["payload"],
                        prices=self._config.pricing.effective_prices(),
                        input_ratio=self._config.pricing.openclaw_input_ratio,
                    )
                )
            for offset, event in enumerate(translated):
                event.ts = float(len(events))
                event_id = _openclaw_event_id(_as_int(record.get("sequence")), offset)
                journaled = proofs_by_event_id.get(event_id)
                if journaled is not None:
                    event.metadata.update(journaled)
                if self._session_journal is not None and SESSION_METADATA_KEY not in event.metadata:
                    session_key = directory.read_manifest().get("session_key")
                    if isinstance(session_key, str):
                        recovered = self._session_journal.lookup(
                            source=SOURCE,
                            session_key=session_key,
                            run_id=directory.original_run_id,
                            event_id=event_id,
                        )
                        if recovered is not None:
                            event = recovered
                        elif event.kind is EventKind.TOOL_CALL:
                            self._session_journal.mark_gap(
                                source=SOURCE,
                                session_key=session_key,
                                reason="unrecovered_capture",
                            )
                events.append(event)
                if not pipeline.stopped:
                    _process_pipeline(pipeline, event, event_id)
        return sequence, events

    def _append_raw(
        self,
        active: _ActiveRun,
        payload: dict[str, Any],
        *,
        internal_lifecycle: bool = False,
    ) -> dict[str, Any]:
        active.sequence += 1
        record = {
            "sequence": active.sequence,
            "received_at": utc_now_iso(),
            "hook": payload.get("hook"),
            "payload": payload,
        }
        if internal_lifecycle:
            record["internal_lifecycle"] = True
        append_jsonl(active.directory.raw_events_path, record)
        return record

    def _handle_run_start(
        self, active: _ActiveRun, payload: dict[str, Any], record: dict[str, Any]
    ) -> None:
        assert active.runtime_sink is not None
        active.runtime_sink.start_run()
        if active.completed:
            return
        if active.started and active.directory.request_path.is_file():
            # Duplicate start for the same run_id: preserve first request snapshot.
            active.directory.update_manifest(status="started", event_count=active.sequence)
            return
        active.started = True
        hook_event: dict[str, Any] = _hook_part(payload, "event")
        hook_ctx: dict[str, Any] = _hook_part(payload, "ctx")
        request_doc = {
            "sequence": record["sequence"],
            "received_at": record["received_at"],
            "prompt": hook_event.get("prompt"),
            "messages": hook_event.get("messages"),
            "system_prompt": hook_event.get("systemPrompt") or hook_event.get("system_prompt"),
            "session_key": hook_ctx.get("sessionKey"),
            "agent_id": hook_ctx.get("agentId"),
            "run_id": extract_openclaw_run_id(payload),
            "raw": payload,
        }
        atomic_write_json(active.directory.request_path, request_doc)
        active.directory.update_manifest(
            status="started",
            event_count=active.sequence,
            # Fixed when the run directory is created and never rebound by a
            # later hook: VAL-7 keys the session journal on this value, so a
            # run must not change session mid-way (before VAL-7 the start hook
            # overwrote it with its own ctx.sessionKey).
            session_key=active.directory.read_manifest().get("session_key"),
            agent_id=hook_ctx.get("agentId"),
            openclaw_model=_extract_model(payload),
            openclaw_provider=_extract_provider(payload),
            workspace=_extract_workspace(payload),
        )

    def _handle_runtime_event(self, active: _ActiveRun, event: ToolEvent) -> None:
        """Journal, analyze and report one synthetic lifecycle event."""
        pending = active.runtime_records.get(event.kind)
        if pending is None:
            payload = {
                "hook": _LIFECYCLE_HOOK,
                "event": {
                    "kind": event.kind.value,
                    "tool": event.tool,
                    "metadata": dict(event.metadata),
                },
                "ctx": {"runId": active.directory.original_run_id},
            }
            raw_path = active.directory.raw_events_path
            try:
                size_before = raw_path.stat().st_size if raw_path.exists() else 0
            except OSError:
                size_before = None
            try:
                record = self._append_raw(active, payload, internal_lifecycle=True)
            except OSError as error:
                # append_jsonl may have written and flushed the complete line
                # before fsync failed. Adopt that exact last record if visible;
                # otherwise propagate so a later retry may append safely.
                recovered_record = self._recover_appended_lifecycle(active, payload)
                if recovered_record is None:
                    try:
                        size_after = raw_path.stat().st_size if raw_path.exists() else 0
                    except OSError:
                        size_after = None
                    if size_before is not None and size_after == size_before:
                        # No bytes own the reserved sequence; return it before
                        # the bounded retry. A size change with no complete
                        # record means a torn JSONL line and is non-durable.
                        active.sequence -= 1
                        raise
                wrapped = StateWriteError(
                    "OpenClaw lifecycle journal could not confirm append durability"
                )
                wrapped.__cause__ = error
                logger.error(
                    "interrupting OpenClaw run %r after lifecycle journal durability failed",
                    active.directory.original_run_id,
                    exc_info=(type(error), error, error.__traceback__),
                )
                self._interrupt_active_run(active, wrapped)
                return
            normalized = _translate_recorded_payload(payload, internal_lifecycle=True)[0]
            normalized.ts = float(len(active.events))
            active.events.append(normalized)
            index = len(active.events) - 1
            active.runtime_records[event.kind] = (record, normalized, index)
        else:
            record, normalized, index = pending
        if active.pipeline.stopped:
            self._record_decision(
                active, record, normalized, Action.STOP, index=index, analyzed=False
            )
            return
        try:
            action = _process_pipeline(
                active.pipeline,
                normalized,
                _openclaw_event_id(_as_int(record.get("sequence")), 0),
            )
        except StateStoreError as error:
            logger.exception(
                "interrupting OpenClaw run %r after lifecycle persistence failed",
                active.directory.original_run_id,
            )
            self._interrupt_active_run(active, error)
            return
        durability_must_be_reported = (
            isinstance(active.pipeline, PersistentPipeline)
            and not active.pipeline.durable
            and not active.persistence_reported
        )
        if normalized.kind is EventKind.RUN_TIMEOUT:
            self._finalize_timeout_artifacts(active, record, normalized, action, index=index)
            return
        if durability_must_be_reported:
            assert isinstance(active.pipeline, PersistentPipeline)
            self._record_pipeline_durability(active.directory, active.pipeline)
            active.persistence_reported = True
        self._record_decision(active, record, normalized, action, index=index)
        active.directory.update_manifest(
            event_count=active.sequence,
            stopped=active.pipeline.stopped,
            **self._cost_fields(active),
        )

    def _finalize_timeout_artifacts(
        self,
        active: _ActiveRun,
        record: dict[str, Any],
        event: ToolEvent,
        action: Action,
        *,
        index: int,
    ) -> None:
        """Persist the timeout snapshot after its pipeline tick committed.

        Lifecycle identity is already durable at this point, so artifact
        failures must never escape to the watchdog and invite another timeout.
        Instead the run becomes an honest controlled interruption while the
        canonical RUN_TIMEOUT stays committed exactly once.
        """
        trace_document = trace_to_dict(
            Trace(
                label=UNKNOWN_LABEL,
                description=(
                    f"Recorded OpenClaw run {active.directory.original_run_id} "
                    "at its runtime timeout"
                ),
                events=list(active.events),
                metadata={
                    "run_id": active.directory.original_run_id,
                    "recorded_at": utc_now_iso(),
                    "snapshot": "runtime_timeout",
                },
            )
        )
        try:
            if (
                isinstance(active.pipeline, PersistentPipeline)
                and not active.pipeline.durable
                and not active.persistence_reported
            ):
                # The timeout tick may have committed only in memory. Publishing
                # that poison marker is part of the same protected artifact
                # phase as the snapshot and decision; a manifest failure here
                # must produce the same controlled interruption.
                self._record_pipeline_durability(active.directory, active.pipeline)
                active.persistence_reported = True
            # Write the event-sourced snapshot first: if a later sidecar fails,
            # the controlled-interruption report can still describe the timeout.
            atomic_write_json(active.directory.trace_path, trace_document)
            self._record_decision(active, record, event, action, index=index)
            active.directory.update_manifest(
                event_count=active.sequence,
                stopped=active.pipeline.stopped,
                **self._cost_fields(active),
            )
            if not _write_report(active.directory):
                raise OSError("OpenClaw timeout report could not be written")
        except (OSError, ValueError, KeyError, TypeError) as error:
            self._interrupt_after_timeout_artifact_failure(active, error, trace_document)

    def _interrupt_after_timeout_artifact_failure(
        self,
        active: _ActiveRun,
        error: Exception,
        trace_document: dict[str, Any],
    ) -> None:
        """Contain a sidecar failure without invalidating the durable tick."""
        logger.error(
            "interrupting OpenClaw run %r after timeout artifact finalization failed",
            active.directory.original_run_id,
            exc_info=(type(error), error, error.__traceback__),
        )
        active.completed = True
        if active.runtime_sink is not None:
            active.runtime_sink.end_run()

        # Atomic trace writes are safe to retry and maximize the evidence an
        # interrupted report can consume. Append-only decisions are not retried:
        # an fsync failure could have left a complete line visible.
        if not active.directory.trace_path.is_file():
            try:
                atomic_write_json(active.directory.trace_path, trace_document)
            except (OSError, ValueError, KeyError, TypeError):
                logger.exception(
                    "could not preserve the timeout trace for interrupted OpenClaw run %r",
                    active.directory.original_run_id,
                )

        persistence_error: StateStoreError | None = None
        if isinstance(active.pipeline, PersistentPipeline):
            active.pipeline.close("interrupted")
            if not active.pipeline.durable:
                persistence_error = active.pipeline.persistence_error or StateWriteError(
                    "OpenClaw durable scope could not close after artifact failure"
                )
        self._finalize_interrupted_run(
            active.directory,
            error=persistence_error,
            active=active,
        )

    @staticmethod
    def _recover_appended_lifecycle(
        active: _ActiveRun, payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        path = active.directory.raw_events_path
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            if not lines:
                return None
            record = json.loads(lines[-1])
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if (
            not isinstance(record, dict)
            or record.get("sequence") != active.sequence
            or record.get("internal_lifecycle") is not True
            or record.get("payload") != payload
        ):
            return None
        return record

    def _handle_tool(
        self, active: _ActiveRun, payload: dict[str, Any], record: dict[str, Any]
    ) -> None:
        """Normalize one ``after_tool_call`` and, unless halted, analyze it.

        A STOP in V1 is passive: OpenClaw keeps running and keeps forwarding
        hooks. Every event is therefore appended to :attr:`_ActiveRun.events`
        (and so to ``trace.json``) with its position preserved, whether or not
        the pipeline is still analyzing. After a STOP the detectors and the
        arbitration no longer run -- that is what "stopped" means -- and the
        event is recorded as not analyzed.
        """
        if payload.get("hook") != AFTER_TOOL_CALL:
            return
        for offset, event in enumerate(
            translate_openclaw_event(payload, classify_refusals=active.classify_refusals)
        ):
            # Tool-call events never reach runtime_sink ("OpenClaw
            # processes tool hooks itself", see process_payload above), so
            # stamp them here directly instead. Same "is RSS sampling
            # wanted" gate as wrap_with_rss_sampling (see its docstring).
            if active.pipeline.max_duration_seconds is not None:
                event = stamp_rss(event, sample=self._sample_rss)
            event_id = _openclaw_event_id(_as_int(record.get("sequence")), offset)
            # Probe live, once per captured tool-call event, same as RSS
            # above. Unlike RSS (a real resource cost that keeps accruing after
            # a passive STOP), a proof is pure detector input: once the
            # pipeline has stopped, detectors never run again, so probing
            # further would only spend the operator's probe cost for a result
            # nothing reads.
            # A refusal by Pathlayer's own gate is not a step of the agent:
            # nothing ran, so there is nothing new for a probe to observe.
            if (
                self._proof_producer is not None
                and not active.pipeline.stopped
                and event.kind is not EventKind.GATE_REFUSAL
            ):
                attached = self._proof_producer.attach(event)
                # A raw-journal replay can never re-derive a live probe
                # result (nor should it re-invoke the probe -- see
                # _restore_recorded_events). Durably journal exactly what was
                # attached -- a proof, or the unobserved marker a
                # failed probe leaves instead -- as its own sidecar record,
                # correlated by event_id, so a resumed run reconstructs the
                # identical enriched event a live PersistentPipeline already
                # committed -- otherwise the idempotency check in store.py's
                # duplicate-tick comparison sees a mismatch and raises
                # StateConcurrencyError.
                if attached:
                    self._append_raw(
                        active,
                        {"hook": _PROOF_HOOK, "for_event_id": event_id, **attached},
                        internal_lifecycle=True,
                    )
            if not self._process_captured_event(active, record, event, event_id):
                return
        active.directory.update_manifest(event_count=active.sequence, **self._cost_fields(active))

    def _pricing_snapshot(self) -> dict[str, Any] | None:
        """Pin the effective rates, including built-ins, for safe raw-journal replay.

        ``split_usage`` and ``unwrap_model_ids`` pin the pricing rules as well: a
        report rebuilt later prices a reported input/output/cache split, and
        unwraps a provider-wrapped model id, only for a run recorded with them.
        """
        if self._config is None:
            return None
        return {
            "split_usage": True,
            "unwrap_model_ids": True,
            "input_ratio": self._config.pricing.openclaw_input_ratio,
            "models": {
                name: asdict(price)
                for name, price in self._config.pricing.effective_prices().items()
            },
        }

    def _handle_llm(
        self, active: _ActiveRun, payload: dict[str, Any], record: dict[str, Any]
    ) -> None:
        """Record a separately captured OpenClaw LLM counter estimate.

        The adapter accepts only ``llm_output`` with usable token counters; no
        tool hook is used to infer model activity. The event is deliberately
        separate from a tool call so BudgetDetector sees the model spend.
        """
        if self._config is None:
            return
        estimate = translate_openclaw_llm_event(
            payload,
            prices=self._config.pricing.effective_prices(),
            input_ratio=self._config.pricing.openclaw_input_ratio,
        )
        for offset, event in enumerate(estimate):
            event_id = _openclaw_event_id(_as_int(record.get("sequence")), offset)
            if not self._process_captured_event(active, record, event, event_id):
                return
        active.directory.update_manifest(event_count=active.sequence, **self._cost_fields(active))

    def _process_captured_event(
        self, active: _ActiveRun, record: dict[str, Any], event: ToolEvent, event_id: str
    ) -> bool:
        """Record a captured event and report persistence degradation on either hook.

        Return false if a durable identity conflict interrupted the run.
        """
        event.ts = float(len(active.events))
        if self._session_journal is not None and event.kind is EventKind.TOOL_CALL:
            session_key = active.directory.read_manifest().get("session_key")
            if isinstance(session_key, str) and session_key:
                event = self._session_journal.capture(
                    event,
                    source=SOURCE,
                    session_key=session_key,
                    run_id=active.directory.original_run_id,
                    event_id=event_id,
                    linked=event.metadata.get("session_key") == session_key,
                )
                self._append_raw(
                    active,
                    {
                        "hook": _PROOF_HOOK,
                        "for_event_id": event_id,
                        SESSION_METADATA_KEY: event.metadata[SESSION_METADATA_KEY],
                    },
                    internal_lifecycle=True,
                )
        active.events.append(event)
        self._advance_cost(active, event)
        index = len(active.events) - 1
        if active.pipeline.stopped:
            self._record_decision(active, record, event, Action.STOP, index=index, analyzed=False)
            return True
        try:
            action = _process_pipeline(active.pipeline, event, event_id)
        except StateStoreError as error:
            logger.exception(
                "interrupting OpenClaw run %r after a durable identity conflict",
                active.directory.original_run_id,
            )
            self._interrupt_active_run(active, error)
            return False
        if (
            isinstance(active.pipeline, PersistentPipeline)
            and not active.pipeline.durable
            and not active.persistence_reported
        ):
            self._record_pipeline_durability(active.directory, active.pipeline)
            active.persistence_reported = True
        self._record_decision(active, record, event, action, index=index)
        if active.pipeline.stopped:
            # The STOP was just latched (the stopped branch above returned
            # otherwise): a provisional dossier now, rewritten when the run ends.
            _write_resume(active.directory)
        return True

    def _handle_run_end(
        self, active: _ActiveRun, payload: dict[str, Any], record: dict[str, Any]
    ) -> None:
        if active.completed:
            return
        # A payload without a runId gets a fresh orphan directory every time,
        # so no later attempt could ever resume it: its end is the run's end.
        if _is_failed_attempt_end(payload) and extract_openclaw_run_id(payload) is not None:
            self._end_attempt(active, payload, record)
            return
        self._finalize_run(active, payload, record)

    def _end_attempt(
        self, active: _ActiveRun, payload: dict[str, Any], record: dict[str, Any]
    ) -> None:
        """End one failed attempt and keep the run open for the next one.

        Nothing final is written: no ``final.json``, no ``trace.json``, no
        terminal status. The pipeline, sequence, cost accumulator and any STOP
        stay as they are, so a later attempt continues the same analysis and an
        enforced STOP keeps blocking it.

        The duration watchdog is paused, not reset. OpenClaw sends no signal when
        a failed attempt was the run's last, so a live timer could later fire on
        a run that has already ended and record a STOP nothing caused. The
        deadline keeps its original anchor (the durable ``RUN_START``): the next
        attempt's start re-arms it, and an overdue deadline fires right there, on
        a run that has just proven to be alive.
        """
        assert active.runtime_sink is not None
        # A deadline already due at this boundary still fires here, as it would
        # at any other hook.
        active.runtime_sink.end_run()
        if active.completed:
            return
        active.awaiting_retry = True
        active.failed_attempts += 1
        active.last_attempt_end = (payload, record)
        active.last_attempt_end_digest = _attempt_end_digest(payload)
        active.directory.update_manifest(
            status=AWAITING_RETRY_STATUS,
            event_count=active.sequence,
            failed_attempts=active.failed_attempts,
            stopped=active.pipeline.stopped,
            **self._cost_fields(active),
        )
        _write_report(active.directory)

    def _resume_attempt(self, active: _ActiveRun) -> None:
        """Reopen a run waiting for another attempt; nothing in it restarts.

        The manifest is written first: if that fails, the run is still waiting
        and the next hook tries again. A fresh watchdog adopts the durable
        ``RUN_START`` anchor, so the deadline is the run's original one.
        """
        active.directory.update_manifest(
            status="started" if active.started else "orphan",
            event_count=active.sequence,
        )
        active.awaiting_retry = False
        self._arm_runtime(active)

    def _close_superseded_runs(self, run_id: str, payload: dict[str, Any]) -> None:
        """End the runs of this session still waiting for another attempt.

        OpenClaw runs one run at a time per session: every run of a session goes
        through one command lane whose concurrency is 1. A new ``runId``
        starting in a session therefore proves that a run of that session
        waiting after a failed attempt will get no further attempt. It ends as
        ``completed``, its last failed ``agent_end`` being its end. Without this,
        every run whose last attempt failed (a user abort, an error OpenClaw
        does not retry) would stay open until the listener restarts.
        """
        session_key = extract_openclaw_context(payload).session_key
        if session_key is None:
            return
        with self._lock:
            waiting = [
                other
                for other_id, other in self._runs.items()
                if other_id != run_id and other.awaiting_retry
            ]
        if not waiting:
            return
        existing = self._store.resolve_run(run_id)
        if existing is not None and existing.read_manifest().get("status") in TERMINAL_STATUSES:
            # A duplicated start of a run that already ended says nothing about
            # the session's current run.
            return
        for other in waiting:
            with other.lock:
                if other.completed or not other.awaiting_retry or other.last_attempt_end is None:
                    continue
                if other.directory.read_manifest().get("session_key") != session_key:
                    continue
                logger.info(
                    "closing OpenClaw run %r after a failed attempt: run %r started in its session",
                    other.directory.original_run_id,
                    run_id,
                )
                end_payload, end_record = other.last_attempt_end
                try:
                    self._finalize_run(other, end_payload, end_record, superseded_by=run_id)
                except (OSError, ValueError, KeyError, TypeError):
                    # Contained: this hook belongs to the new run, which must
                    # not lose its start to the old run's disk error. The old
                    # run keeps waiting; a later start or the sweep ends it.
                    logger.exception(
                        "could not close OpenClaw run %r after run %r started in its session",
                        other.directory.original_run_id,
                        run_id,
                    )

    def _finalize_run(
        self,
        active: _ActiveRun,
        payload: dict[str, Any],
        record: dict[str, Any],
        *,
        superseded_by: str | None = None,
    ) -> None:
        """Write a run's final files from the ``agent_end`` that ended it.

        ``superseded_by`` names the run whose start ended this one, when its last
        failed attempt is its end (see :meth:`_close_superseded_runs`).
        """
        assert active.runtime_sink is not None
        active.runtime_sink.end_run()
        hook_event: dict[str, Any] = _hook_part(payload, "event")
        hook_ctx: dict[str, Any] = _hook_part(payload, "ctx")
        duration_ms = hook_event.get("durationMs")
        if duration_ms is None:
            duration_ms = hook_event.get("duration_ms")
        final_doc = {
            "sequence": record["sequence"],
            "received_at": record["received_at"],
            "success": hook_event.get("success"),
            "duration_ms": duration_ms,
            "messages": hook_event.get("messages"),
            "result": hook_event.get("result"),
            "session_key": hook_ctx.get("sessionKey"),
            "agent_id": hook_ctx.get("agentId"),
            "run_id": extract_openclaw_run_id(payload),
            "raw": payload,
        }
        atomic_write_json(active.directory.final_path, final_doc)
        error = attempt_end_error(hook_event)
        health, health_reason = evaluate_health(
            active.pipeline, success=hook_event.get("success"), error=error
        )
        outcome = run_outcome(active.pipeline, success=hook_event.get("success"), error=error)
        metadata: dict[str, Any] = {
            "run_id": active.directory.original_run_id,
            "session_key": hook_ctx.get("sessionKey"),
            "agent_id": hook_ctx.get("agentId"),
            "recorded_at": utc_now_iso(),
        }
        if health_reason is not None:
            metadata["health_reason"] = health_reason
        attempt_fields: dict[str, Any] = {"outcome": outcome}
        if error is not None:
            attempt_fields["error"] = error
        if active.failed_attempts:
            attempt_fields["failed_attempts"] = active.failed_attempts
        if superseded_by is not None:
            attempt_fields["ended_by"] = ENDED_BY_NEXT_RUN
            attempt_fields["superseded_by_run_id"] = superseded_by
        metadata.update(attempt_fields)
        trace = Trace(
            label=health,
            description=f"Recorded OpenClaw run {active.directory.original_run_id}",
            events=list(active.events),
            metadata=metadata,
        )
        # Same atomic writer as every other run file: a crash mid-write must
        # leave the previous trace.json intact rather than a truncated one
        # (``dump_trace`` writes in place -- fine for offline corpus tooling,
        # not for a live listener).
        atomic_write_json(active.directory.trace_path, trace_to_dict(trace))
        if isinstance(active.pipeline, PersistentPipeline):
            try:
                active.pipeline.close("completed")
            except StateStoreError as error:
                logger.exception(
                    "OpenClaw run %r completed after durable close failed",
                    active.directory.original_run_id,
                )
                active.pipeline.abandon_persistence(error)
                self._record_persistence_error(active.directory, error)
                active.persistence_reported = True
            self._record_pipeline_durability(active.directory, active.pipeline)
        active.directory.update_manifest(
            status="completed",
            ended_at=utc_now_iso(),
            event_count=active.sequence,
            health=health,
            health_reason=health_reason,
            stopped=active.pipeline.stopped,
            **attempt_fields,
            **self._cost_fields(active),
        )
        active.completed = True
        active.awaiting_retry = False
        # Written last, from the finalized directory, so the report is
        # exactly what a later ``pathlayer-report`` rebuilds from the same files.
        _write_report(active.directory)
        with self._lock:
            self._runs.pop(active.directory.original_run_id, None)

    def _advance_cost(self, active: _ActiveRun, event: ToolEvent) -> None:
        """Fold one event into the run's cost accumulator, if any.

        Every recorded event counts, analyzed or not: a call made after a passive
        STOP still spent money. The arbitration side of
        :meth:`~pathlayer.detectors.budget.BudgetDetector.step` is discarded --
        this accumulator only attributes cost in the report, it never influences
        detection, which the pipeline's own budget detector owns.
        """
        detector = self._budget_detector
        if detector is None or active.cost_state is None:
            return
        active.cost_state, _ = detector.step(active.cost_state, event)

    def _cost_fields(self, active: _ActiveRun) -> dict[str, Any]:
        """Manifest cost fields for this run, empty when nothing computes them.

        Written on every manifest update rather than only at ``agent_end``, so a
        run whose process disappears keeps the estimate for what it had already
        spent. Without that, its report could not tell "the budget detector was
        off" from "the run was cut before anything was persisted", and it used to
        assert the first.
        """
        if self._budget_detector is None or active.cost_state is None:
            return {}
        return cost_manifest_fields(self._budget_detector, active.cost_state)

    def _record_decision(
        self,
        active: _ActiveRun,
        record: dict[str, Any],
        event: ToolEvent,
        action: Action,
        *,
        index: int,
        analyzed: bool = True,
    ) -> None:
        """Append one line to ``decisions.jsonl``.

        ``index`` is the event's position in ``trace.json``, so the two files
        line up event for event -- including past a passive STOP, where
        ``analyzed`` is ``False``.

        Every *analyzed* line also carries the tick Pathlayer just
        computed (every detector's confidence, the fused score, the arbitrated
        action and its reason -- see
        :func:`~pathlayer.adapters.openclaw_report.tick_columns`). This journal is
        therefore the run's durable detector chronology, and an end-of-session
        report needs nothing else. Before OBS-2 those columns only appeared once
        a post-mortem existed, i.e. from the STOP onward, so a run that never
        stopped left no detector evidence at all.

        A line past a passive STOP still carries none: no detector ran for that
        event, and repeating the STOP tick's confidences next to it would assert
        a reading that was never taken.
        """
        decision: dict[str, Any] = {
            "sequence": record["sequence"],
            "received_at": record["received_at"],
            "event_index": index,
            "event_ts": event.ts,
            "tool": event.tool,
            "action": action_name(action),
            "stopped": active.pipeline.stopped,
            "analyzed": analyzed,
        }
        last_decision = active.pipeline.last_decision
        if analyzed and last_decision is not None:
            decision.update(tick_columns(TickRecord.from_decision(last_decision)))
        append_jsonl(active.directory.decisions_path, decision)


def evaluate_health(
    pipeline: Pipeline, *, success: Any, error: str | None = None
) -> tuple[str, str]:
    """Describe the observed outcome without inventing a ground-truth label.

    Live capture can establish what OpenClaw reported and what Pathlayer
    decided, but neither detector silence nor a STOP proves the curated VAL-1
    class. Every recorded trace therefore remains ``unknown`` until a human or
    another explicit curation workflow labels it. ``reason`` preserves the
    useful observed outcome separately from that ground truth.
    """
    post_mortem = pipeline.post_mortem
    if post_mortem is not None:
        return UNKNOWN_LABEL, f"pathlayer stopped: {post_mortem.reason}"
    emitted = sorted({action.name for action in pipeline.actions if action is not Action.NONE})
    if emitted:
        return UNKNOWN_LABEL, f"pathlayer intervened below STOP: {', '.join(emitted)}"
    if pipeline.would_be_actions:
        tiers = sorted({entry.action.name for entry in pipeline.would_be_actions})
        return UNKNOWN_LABEL, f"dry-run would have acted: {', '.join(tiers)}"
    if error is not None:
        return UNKNOWN_LABEL, f"openclaw reported an error: {error}"
    if not pipeline.history:
        return UNKNOWN_LABEL, "no tool call was analyzed"
    if success is not True:
        return UNKNOWN_LABEL, f"agent_end did not report success (success={success!r})"
    return UNKNOWN_LABEL, "live recording requires human curation"


def run_outcome(pipeline: Pipeline, *, success: Any, error: str | None) -> str:
    """How a completed run ended, in one word: ``stopped``, ``error``, ``ok`` or ``unknown``.

    ``completed`` only says the run reached an end. This field says which one:
    Pathlayer stopped it, OpenClaw reported an error on its last attempt, or
    OpenClaw reported success. ``ok`` is OpenClaw's own claim, never a proof
    that the task was done. A last attempt that did not succeed without any
    error text -- a user abort, which OpenClaw deliberately reports without
    ``error`` -- is ``unknown``, not ``error``.
    """
    if pipeline.stopped:
        return OUTCOME_STOPPED
    if error is not None:
        return OUTCOME_ERROR
    if success is True:
        return OUTCOME_OK
    return OUTCOME_UNKNOWN


def _is_failed_attempt_end(payload: dict[str, Any]) -> bool:
    """An ``agent_end`` that closes a failed attempt: an attempt, not the run.

    See :func:`~pathlayer.adapters.openclaw_lifecycle.attempt_end_failed` for
    what counts as failed. Any other end keeps the historical meaning: the run
    ended.
    """
    return payload.get("hook") == AGENT_END and attempt_end_failed(_hook_part(payload, "event"))


def _attempt_end_digest(payload: dict[str, Any]) -> str:
    """Identity of one attempt's ``agent_end``, to recognize a repeated delivery.

    Content alone cannot tell a repeated delivery from a second attempt that
    failed the same way, so it is compared only with the end the run is waiting
    after, before any new attempt has started (see ``process_payload``).
    """
    canonical = json.dumps(
        {"event": payload.get("event"), "ctx": payload.get("ctx")},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _failed_attempt_ends(directory: RunDirectory) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Every failed ``agent_end`` journaled for a run, as (payload, raw record).

    Unreadable lines are skipped: the raw-journal replay that runs alongside
    this scan reports them.
    """
    if not directory.raw_events_path.is_file():
        return []
    ends: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for line in directory.raw_events_path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = record.get("payload") if isinstance(record, dict) else None
        if isinstance(payload, dict) and _is_failed_attempt_end(payload):
            ends.append((payload, record))
    return ends


def _as_int(value: Any) -> int:
    """Coerce a manifest counter to a non-negative int (0 when unusable)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _openclaw_event_id(sequence: int, offset: int) -> str:
    """Stable id for one normalized event produced by a raw hook record."""
    return f"openclaw:{sequence}:{offset}"


def _process_pipeline(pipeline: Pipeline, event: ToolEvent, event_id: str) -> Action:
    """Persist built-in recorder pipelines without widening custom factories."""
    if isinstance(pipeline, PersistentPipeline):
        return pipeline.process(event, event_id=event_id)
    return pipeline.process(event)


def _detect_commit_sha() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    sha = completed.stdout.strip()
    return sha or None


def _extract_model(payload: dict[str, Any]) -> Any:
    hook_event = _hook_part(payload, "event")
    hook_ctx = _hook_part(payload, "ctx")
    return (
        hook_event.get("model")
        or hook_ctx.get("model")
        or hook_ctx.get("resolvedModel")
        or hook_ctx.get("modelId")
    )


def _extract_provider(payload: dict[str, Any]) -> Any:
    hook_event = _hook_part(payload, "event")
    hook_ctx = _hook_part(payload, "ctx")
    return (
        hook_event.get("provider")
        or hook_ctx.get("provider")
        or hook_ctx.get("resolvedProvider")
        or hook_ctx.get("modelProviderId")
    )


def _extract_workspace(payload: dict[str, Any]) -> Any:
    hook_ctx = _hook_part(payload, "ctx")
    return hook_ctx.get("workspaceDir") or hook_ctx.get("workspace")
