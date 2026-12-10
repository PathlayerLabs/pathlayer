"""Post-session reports for recorded OpenClaw runs, plus ``pathlayer-report``.

After a run ends the user needs one view of what happened: what it cost, which
detectors reacted and how strongly, what Pathlayer did, and how the run ended.
This module builds that view -- a :class:`~pathlayer.postmortem.SessionReport` --
and the CLI that reads it back.

Two properties shape the design:

- **A report is rebuilt from the run directory, never from memory.** Everything
  comes from ``manifest.json``, ``decisions.jsonl``, ``trace.json`` and
  ``final.json``. That is what makes an ``interrupted`` run reportable at all:
  its process is gone, so there is no in-memory state left to ask. The run
  directory is the adapter's own capture and predates OBS-2; this module reads
  it, and adds no state of its own. The engine's cross-run state belongs to
  INF-1's store and is read through its own interface; the run directory cannot
  see it, so ``CostBreakdown.carried_over_usd`` stays empty here and would not
  enter the effective total anyway.
- **A report never fills a gap with a zero, and never hides a computed zero.**
  A journal line written before OBS-2 has no fused score. An OpenClaw LLM event
  carries a cost estimated from token counters at local rates; its estimated
  status remains explicit. Missing token/model evidence is reported as
  *unmeasured*, never as "nothing happened" or "$0.00". Conversely a computed
  free-model value is reported even when it is zero. The report is aggregation
  only -- no detector, no threshold, no inference beyond what the files say.

The report data model itself lives in :mod:`pathlayer.postmortem` next to the
ACT-5 post-mortem, as OBS-2 asks. Only the filesystem reconstruction and the CLI
live here, in the adapter layer, because reading an OpenClaw run directory is
adapter knowledge -- exactly like :mod:`pathlayer.adapters.openclaw_export`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pathlayer.adapters.openclaw import translate_openclaw_llm_event
from pathlayer.adapters.openclaw_facts import build_proof_ledger
from pathlayer.adapters.openclaw_lifecycle import (
    AGENT_END,
    BEFORE_AGENT_RUN,
    GATE_REFUSAL_KIND_KEY,
    LLM_OUTPUT,
    attempt_end_error,
    attempt_end_failed,
    classifies_refusals,
    extract_openclaw_run_id,
)
from pathlayer.adapters.openclaw_readable import render_run_text, report_payload, summary_line
from pathlayer.adapters.openclaw_run_store import (
    ENDED_BY_NEXT_RUN,
    INTERRUPTED_WHILE_AWAITING_RETRY,
    RunDirectory,
    RunStore,
    atomic_write_json,
    parse_iso,
    read_journal,
    read_json_object,
    runs_root_from_env,
)
from pathlayer.detectors.budget import BudgetDetector, BudgetState, budget_delta
from pathlayer.events import ToolEvent
from pathlayer.policies import Action
from pathlayer.policies.actions import action_from_export, action_name
from pathlayer.postmortem import (
    AWAITING_RETRY_STATUS,
    COMPLETED_STATUS,
    TRIGGER_ABSENT,
    UNATTRIBUTED_MISSING_RUN_ID,
    BlockedToolCall,
    CostAttribution,
    CostBreakdown,
    CostShare,
    ProofLedger,
    SessionReport,
    SignalObservation,
    TickRecord,
    ToolCallGate,
    UnattributedCost,
    build_session_report,
)
from pathlayer.pricing import ModelPrice
from pathlayer.validation.traces import load_trace

# Manifest keys carrying the two cost components a report cannot recompute from
# the run directory, because they depend on the config the run was recorded with
# (see :func:`cost_manifest_fields`). Three different situations leave them
# absent, and the report must not conflate them: a completed run recorded without
# the budget detector (no estimate was ever computed), a run cut before its first
# tool call, and a run journaled by a listener that predates these keys. Only the
# first supports a conclusion; see the ``estimated`` branches in
# :func:`_build_cost`.
ESTIMATED_COST_KEY = "cost_estimated_usd"
BASELINE_COST_KEY = "cost_baseline_usd"
COST_BUDGET_STATUS_KEY = "cost_budget_status"
COST_BUDGET_ENABLED = "enabled"
COST_BUDGET_DISABLED = "disabled"
COST_BUDGET_UNKNOWN = "unknown"

# Columns the recorder appends to every *analyzed* line of ``decisions.jsonl``,
# carrying one :class:`~pathlayer.postmortem.TickRecord`. The event's position and
# timestamp already travel as ``event_index`` / ``event_ts`` and are not
# duplicated; ``action`` stays the *emitted* action, so the arbitrated one gets
# its own column (they differ in dry-run).
SIGNALS_COLUMN = "signals"
FUSED_COLUMN = "fused"
ARBITRATED_COLUMN = "arbitrated_action"
DRY_RUN_COLUMN = "dry_run"
REASON_COLUMN = "reason"

# ``fused`` and ``arbitrated_action`` are also the schema discriminator: OBS-2
# introduced both, so a line carrying neither was written by an earlier listener.
# ``signals`` and ``reason`` are *not* usable for that test -- the previous
# recorder already wrote them, copied from the post-mortem, on the STOP line.
_OBS2_COLUMNS = (FUSED_COLUMN, ARBITRATED_COLUMN)


def tick_columns(tick: TickRecord) -> dict[str, Any]:
    """The durable per-tick columns of one ``decisions.jsonl`` line."""
    return {
        SIGNALS_COLUMN: [signal.to_dict() for signal in tick.signals],
        FUSED_COLUMN: tick.fused,
        ARBITRATED_COLUMN: action_name(tick.action),
        DRY_RUN_COLUMN: tick.dry_run,
        REASON_COLUMN: tick.reason,
    }


def cost_manifest_fields(detector: BudgetDetector, state: BudgetState) -> dict[str, Any]:
    """The cost components a later report could not recompute on its own.

    The captured cost is already in ``trace.json`` (every event carries its own
    ``cost_usd``), so only the total estimate and the configured cross-run
    baseline are persisted here: the BUD-3 fallback and baseline depend on the run
    config. A marker distinguishes this combined estimate from older manifests
    carrying only BUD-3 fallback costs, so trace estimates are never added twice.

    ``state`` is the accumulator folded over *every* recorded event, including
    those that arrived after a passive STOP and were never analyzed. A session
    report is about the session, and those calls really did happen.

    The recorder writes these fields on every tool call, not only at
    ``agent_end``: a run killed mid-flight must still carry the estimate for what
    it had spent, otherwise its report would have to guess whether the budget
    detector was even enabled.
    """
    return {
        ESTIMATED_COST_KEY: state.estimated_usd,
        "cost_estimate_includes_event_estimates": True,
        BASELINE_COST_KEY: detector.baseline_usd,
        COST_BUDGET_STATUS_KEY: COST_BUDGET_ENABLED,
    }


def _is_legacy_decision(record: dict[str, Any]) -> bool:
    """True for an analyzed line written before OBS-2 added the tick columns."""
    return not any(column in record for column in _OBS2_COLUMNS)


def _tick_from_decision(record: dict[str, Any]) -> TickRecord | None:
    """Rebuild one tick from a decision line, or ``None`` if the line has none.

    ``None`` means the line was never analyzed (``analyzed: false``, recorded
    past a passive STOP): no detector ran for that event, so there is no tick to
    rebuild and inventing one would assert a reading nobody took.

    Every analyzed line yields a tick, including one written before OBS-2, and
    what such a line does not carry is reported as unknown rather than as zero:

    - the action comes from the pre-OBS-2 ``action`` column when
      ``arbitrated_action`` is absent. That column has always held the action
      Pathlayer *emitted*, so a legacy STOP is still reported as a STOP with its
      real reason instead of being flattened to ``NONE``.
    - the fused score stays ``None`` when the column is absent. A missing score
      is not a score of zero, and defaulting it to ``0.0`` used to hide the run's
      real peak behind a fabricated one.
    - the signals stay empty when the column is absent, which the report renders
      as "what the detectors saw is unknown", never as "the detectors were
      silent". A legacy journal carries them on the STOP line only, copied from
      the post-mortem.

    ``event_index`` and ``event_ts`` are required, on every journal format this
    module reads: a tick placed at index 0 and t=0.0 because the line carried
    neither would be a fabricated position, and the report would print it as a
    measurement.
    """
    if not record.get("analyzed", True):
        return None
    raw_signals = record.get(SIGNALS_COLUMN) or []
    if not isinstance(raw_signals, list):
        raise ValueError("signals in a decision record must be a list")
    raw_action = record.get(ARBITRATED_COLUMN)
    if raw_action is None:
        raw_action = record.get("action", Action.NONE.name)
    try:
        action = action_from_export(raw_action, field="arbitrated action")
    except ValueError as exc:
        raise ValueError(f"unknown arbitrated action {raw_action!r} in a decision record") from exc
    index = _optional_float(record.get("event_index"))
    ts = _optional_float(record.get("event_ts"))
    if index is None or ts is None:
        raise ValueError("an analyzed decision record must carry event_index and event_ts")
    try:
        signals = tuple(SignalObservation.from_dict(entry) for entry in raw_signals)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid signals in a decision record") from exc
    return TickRecord(
        index=int(index),
        ts=ts,
        signals=signals,
        fused=_optional_float(record.get(FUSED_COLUMN)),
        action=action,
        reason=str(record.get(REASON_COLUMN) or ""),
        dry_run=bool(record.get(DRY_RUN_COLUMN, False)),
    )


def _duration_seconds(
    final: dict[str, Any], started_at: Any, ended_at: Any, *, completed: bool
) -> float | None:
    """Run duration, from OpenClaw's own measurement or the recorded timestamps.

    The recorded timestamps are a fallback only for a run that reached its end:
    the ``ended_at`` of an interrupted run is stamped by the startup sweep that
    noticed the interruption, which can be hours later, so deriving a duration
    from it would report the listener's downtime as the run's own length.
    ``None`` when nothing usable measured it -- an unknown duration is reported
    as unknown rather than as ``0.0s``.
    """
    duration_ms = final.get("duration_ms")
    if isinstance(duration_ms, (int, float)) and not isinstance(duration_ms, bool):
        return float(duration_ms) / 1000.0
    if not completed:
        return None
    start = parse_iso(started_at)
    end = parse_iso(ended_at)
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def _attempt_ends(run: RunDirectory) -> list[dict[str, Any]]:
    """The ``event`` of every ``agent_end`` the run journaled, in order.

    One per attempt that ended. A failed end delivered again before a new
    attempt started is not journaled; one delivered after a new start cannot be
    told from that attempt's own end and is counted as it.
    A corrupt journal yields none, and the run is reported as a single attempt;
    the cost attribution already names that corruption.
    """
    try:
        records, _ = read_journal(run.raw_events_path)
    except ValueError:
        return []
    ends: list[dict[str, Any]] = []
    for record in records:
        payload = _record_payload(record)
        if payload.get("hook") == AGENT_END:
            event = payload.get("event")
            ends.append(event if isinstance(event, dict) else {})
    return ends


def _attempts_duration_seconds(ends: Sequence[dict[str, Any]]) -> float | None:
    """Sum of the attempts' own durations, or ``None`` if one is unknown.

    OpenClaw measures each attempt from its prompt to its ``agent_end``; the
    time between two attempts (a compaction, a backoff) is in no measurement,
    and no listener timestamp stands in for it.
    """
    total = 0.0
    for end in ends:
        value = end.get("durationMs")
        if value is None:
            value = end.get("duration_ms")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        total += float(value)
    return total / 1000.0


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _build_cost(
    manifest: dict[str, Any],
    events: Sequence[ToolEvent],
    trace_available: bool,
    *,
    completed: bool,
    legacy_journal: bool,
    events_from_journal: bool = False,
) -> CostBreakdown:
    """Assemble the cost section, naming what nothing measured.

    The captured component is recomputed from the trace; the BUD-3 estimate and
    the configured baseline come from the manifest (see
    :func:`cost_manifest_fields`). ``carried_over_usd`` stays ``None``: the
    cumulative total of a multi-run scope lives in a state store this function
    does not read, and a store that restores by replay recounts those dollars
    itself.

    An absent estimate supports the conclusion "no budget detector was enabled"
    in exactly one case: a run that reached ``agent_end`` while recorded by a
    listener that would have persisted the estimate. A run cut before its end, or
    one journaled by a listener that never wrote those keys at all
    (``legacy_journal``), proves nothing either way, and the gap is reported as
    indeterminate rather than blamed on a detector that may well have been on.

    ``events_from_journal`` marks events read back from ``events.raw.jsonl``
    because the run never wrote a ``trace.json``: its model calls were
    captured all the same, and leaving them out would report a spend that
    happened as unmeasured.
    """
    estimated = _optional_float(manifest.get(ESTIMATED_COST_KEY))
    baseline = _optional_float(manifest.get(BASELINE_COST_KEY))
    budget_status = manifest.get(COST_BUDGET_STATUS_KEY)
    captured: float | None = None
    priced: int | None = None
    adapter_estimate: float | None = None
    if trace_available:
        deltas = [budget_delta(event) for event in events]
        priced = sum(delta.priced_events for delta in deltas)
        if priced:
            captured = sum(delta.captured_usd for delta in deltas)
        if any(
            event.metadata.get("cost_measurement") == "estimated_total_tokens"
            and _optional_float(event.cost_usd) is not None
            and 0.0 <= event.cost_usd < float("inf")
            for event in events
        ):
            adapter_estimate = sum(delta.estimated_usd for delta in deltas)
    manifest_estimated = estimated
    if adapter_estimate is not None:
        if estimated is None:
            estimated = adapter_estimate
        elif not manifest.get("cost_estimate_includes_event_estimates", False):
            # Older manifests contain only BUD-3 per-call fallback estimates.
            estimated += adapter_estimate
    reasons: list[str] = []
    if events_from_journal:
        reasons.append(
            "trace.json is absent: the LLM cost was read back from the raw hook journal "
            "at the prices pinned when the run was recorded"
        )
    if not trace_available:
        reasons.append("no trace.json, so no event cost could be read back")
    elif not priced:
        reasons.append(
            "no recorded event carried a positive measured price; LLM spend can be "
            "estimated when token usage and model pricing are available"
        )
    if manifest_estimated is None and budget_status == COST_BUDGET_DISABLED:
        reasons.append(
            "no configured cost estimate: the budget detector was not enabled for this run, "
            "so no per-tool estimate was ever computed"
        )
    elif manifest_estimated is None and budget_status == COST_BUDGET_UNKNOWN:
        reasons.append(
            "the configured cost estimate is indeterminate: this run used a custom pipeline "
            "factory, so the recorder cannot establish whether a budget detector was enabled"
        )
    elif manifest_estimated is None and legacy_journal:
        reasons.append(
            "the configured cost estimate is indeterminate: this run was recorded before Pathlayer "
            "persisted cost components, so whether the budget detector was enabled cannot "
            "be established from this directory"
        )
    elif manifest_estimated is None and not completed:
        reasons.append(
            "the configured cost estimate is indeterminate: this run never reached its end, and no "
            "estimate was journaled before the cut, so whether the budget detector was "
            "enabled cannot be established from this directory"
        )
    elif manifest_estimated is None:
        reasons.append(
            "the configured cost estimate is indeterminate: this run directory does not record "
            "whether the budget detector was enabled"
        )
    elif manifest_estimated == 0.0:
        reasons.append(
            "the budget estimate is a computed $0.00: no positive estimated cost "
            "applied to the recorded calls"
        )
    if adapter_estimate is not None:
        reasons.extend(_estimate_methods(events))
    if trace_available:
        reasons.extend(_unpriced_cache_reasons(events))
    return CostBreakdown(
        captured_usd=captured,
        priced_events=priced,
        estimated_usd=estimated,
        baseline_usd=baseline,
        carried_over_usd=None,
        source="; ".join(reasons),
    )


# How each ``token_split`` turned token counters into an estimate. A run
# recorded before split pricing carries no ``token_split``: it divided the total.
_ESTIMATE_METHODS = {
    "reported": "the reported input, output and cache token counters at local rates",
    "input_ratio": "total tokens and an input/output ratio",
}


def _estimate_methods(events: Sequence[ToolEvent], *, after_run: bool = False) -> list[str]:
    """One line per pricing method the adapter estimates used, with its amount.

    ``after_run`` marks the usage OpenClaw reported after the run had ended.
    """
    received = ", received after the run" if after_run else ""
    amounts: dict[str, float] = {}
    for event in events:
        if event.metadata.get("cost_measurement") != "estimated_total_tokens":
            continue
        split = event.metadata.get("token_split")
        method = split if split in _ESTIMATE_METHODS else "input_ratio"
        amounts[method] = amounts.get(method, 0.0) + budget_delta(event).estimated_usd
    return [
        f"${amounts[method]:.6f} estimated from {description}{received}"
        for method, description in _ESTIMATE_METHODS.items()
        if method in amounts
    ]


def _unpriced_cache_reasons(events: Sequence[ToolEvent], *, after_run: bool = False) -> list[str]:
    """Name the cache tokens no rate priced, and the models that lack one."""
    # After the run, OpenClaw's payloads are usage reports, each summing an
    # attempt's model calls.
    unit = "usage report(s) received after the run" if after_run else "model call(s)"
    tokens = 0
    calls = 0
    models: set[str] = set()
    for event in events:
        unpriced = _unpriced_cache_tokens(event)
        if unpriced:
            tokens += unpriced
            calls += 1
            models.add(event.tool)
    if not tokens:
        return []
    return [
        f"{tokens:,} cache token(s) over {calls} {unit} are not priced: no cache "
        f"rate is known for {', '.join(sorted(models))}, so the estimate leaves them out"
    ]


# --------------------------------------------------------------------------- #
# Cost attribution
# --------------------------------------------------------------------------- #


def _record_payload(record: dict[str, Any]) -> dict[str, Any]:
    payload = record.get("payload")
    return payload if isinstance(payload, dict) else {}


def _pinned_rate(value: Any) -> float | None:
    """A pinned rate or ratio component, or ``None`` unless it is a finite number >= 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    rate = float(value)
    return rate if math.isfinite(rate) and rate >= 0.0 else None


@dataclass(frozen=True, slots=True)
class _PinnedPricing:
    """The pricing a run was recorded with: rates, total split ratio and rules."""

    prices: dict[str, ModelPrice]
    input_ratio: float
    split_usage: bool
    unwrap_model_ids: bool


def _pinned_pricing(manifest: dict[str, Any]) -> _PinnedPricing | None:
    """The price table this run was recorded with, or ``None`` if none is usable.

    Never the current configuration: repricing an old run with today's table
    would report a figure nobody computed when the call was made. A snapshot
    with any rate that is not a finite number ``>= 0`` (negative, ``NaN``,
    infinite, a string) is unusable as a whole: pricing with it would print a
    negative or ``NaN`` cost, so its calls stay counted but unmeasured. The
    cache rates may be absent or ``null`` (unknown). A snapshot without
    ``split_usage: true`` predates split pricing, so its runs keep the total
    split they were priced with; one without ``unwrap_model_ids: true``
    predates provider-wrapped ids (Bedrock, Vertex, routing prefixes), so a
    call its recording left unpriced stays unmeasured.
    """
    snapshot = manifest.get("llm_pricing_snapshot")
    if not isinstance(snapshot, dict):
        return None
    ratio = _pinned_rate(snapshot.get("input_ratio"))
    models = snapshot.get("models")
    if ratio is None or ratio > 1.0 or not isinstance(models, dict):
        return None
    prices: dict[str, ModelPrice] = {}
    for name, raw in models.items():
        if not isinstance(raw, dict):
            return None
        input_rate = _pinned_rate(raw.get("input_usd_per_mtok"))
        output_rate = _pinned_rate(raw.get("output_usd_per_mtok"))
        if input_rate is None or output_rate is None:
            return None
        cache_rates: list[float | None] = []
        for key in ("cache_read_usd_per_mtok", "cache_write_usd_per_mtok"):
            value = raw.get(key)
            cache_rate = None if value is None else _pinned_rate(value)
            if value is not None and cache_rate is None:
                return None
            cache_rates.append(cache_rate)
        prices[str(name)] = ModelPrice(input_rate, output_rate, *cache_rates)
    return _PinnedPricing(
        prices,
        ratio,
        split_usage=snapshot.get("split_usage") is True,
        unwrap_model_ids=snapshot.get("unwrap_model_ids") is True,
    )


def _llm_events(payload: dict[str, Any], pricing: _PinnedPricing | None) -> list[ToolEvent]:
    """The cost event(s) of one ``llm_output`` payload, exactly as recording made them.

    Empty when nothing can be computed -- no pinned price table, an invalid one,
    or no usable token counter -- which the callers report as unmeasured.
    """
    if pricing is None:
        return []
    try:
        return translate_openclaw_llm_event(
            payload,
            prices=pricing.prices,
            input_ratio=pricing.input_ratio,
            split_usage=pricing.split_usage,
            unwrap_model_ids=pricing.unwrap_model_ids,
        )
    except ValueError:
        return []


def _share_of(events: Sequence[ToolEvent]) -> CostShare:
    """Cost one payload contributed, via the same fold as the budget detector."""
    if not events:
        return CostShare(unmeasured_events=1)
    share = CostShare()
    for event in events:
        delta = budget_delta(event)
        unpriced = _unpriced_cache_tokens(event)
        if delta.priced_events or event.metadata.get("cost_measurement") == (
            "estimated_total_tokens"
        ):
            share = share.plus(
                CostShare(
                    measured_usd=delta.captured_usd,
                    estimated_usd=delta.estimated_usd,
                    costed_events=1,
                    partially_priced_events=int(unpriced > 0),
                    unpriced_cache_tokens=unpriced,
                )
            )
        else:
            share = share.plus(CostShare(unmeasured_events=1, unpriced_cache_tokens=unpriced))
    return share


def _unpriced_cache_tokens(event: ToolEvent) -> int:
    """The cache tokens an event's estimate left out for want of a cache rate."""
    value = event.metadata.get("unpriced_cache_tokens")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def _source_trigger(payload: dict[str, Any]) -> str:
    """``ctx.trigger`` verbatim (``cron``, ``heartbeat``, ...), never inferred."""
    ctx = payload.get("ctx")
    trigger = ctx.get("trigger") if isinstance(ctx, dict) else None
    if isinstance(trigger, str) and trigger.strip():
        return trigger
    return TRIGGER_ABSENT


def build_cost_attribution(run: RunDirectory) -> CostAttribution:
    """Attribute every cost hook this run directory recorded.

    Read from the hook journals -- ``events.raw.jsonl`` and the ``late.jsonl``
    annex -- because only the raw payload says whether the *source* named the
    run, and what it gave as a trigger. ``llm_output`` is the only OpenClaw hook
    that carries a cost; tool calls carry none and BUD-3 per-tool estimates are
    configuration, not captured cost, so neither appears here. Each payload is
    re-translated at the prices pinned in the manifest, the very translation the
    recorder applied live, so the figures match ``trace.json`` for a run that
    has one.
    """
    manifest = run.read_manifest()
    pricing = _pinned_pricing(manifest)
    raw, _ = read_journal(run.raw_events_path)
    late, _ = read_journal(run.late_events_path)
    turn_started = any(_record_payload(record).get("hook") == BEFORE_AGENT_RUN for record in raw)
    attributed = late_share = without_start = CostShare()
    unattributed: dict[str, CostShare] = {}
    entries = [(record, False) for record in raw] + [(record, True) for record in late]
    for record, is_late in entries:
        payload = _record_payload(record)
        if payload.get("hook") != LLM_OUTPUT:
            continue
        share = _share_of(_llm_events(payload, pricing))
        if extract_openclaw_run_id(payload) is None:
            trigger = _source_trigger(payload)
            unattributed[trigger] = unattributed.get(trigger, CostShare()).plus(share)
            continue
        attributed = attributed.plus(share)
        if is_late:
            late_share = late_share.plus(share)
        if not turn_started:
            without_start = without_start.plus(share)
    return CostAttribution(
        attributed=attributed,
        late=late_share,
        without_turn_start=without_start,
        unattributed=tuple(
            UnattributedCost(reason=UNATTRIBUTED_MISSING_RUN_ID, trigger=trigger, share=share)
            for trigger, share in sorted(unattributed.items())
        ),
        runs=1,
    )


def build_store_cost_attribution(runs: Sequence[RunDirectory]) -> CostAttribution:
    """One attribution over several runs: unattributed cost lives in its own directories."""
    total = CostAttribution()
    for run in runs:
        total = total.merged(build_cost_attribution(run))
    return total


def _journal_llm_events(run: RunDirectory, manifest: dict[str, Any]) -> list[ToolEvent]:
    """The LLM cost events of a run that never wrote ``trace.json``, from its raw journal."""
    pricing = _pinned_pricing(manifest)
    records, _ = read_journal(run.raw_events_path)
    return [
        event
        for record in records
        if _record_payload(record).get("hook") == LLM_OUTPUT
        for event in _llm_events(_record_payload(record), pricing)
    ]


def _post_run_llm_events(run: RunDirectory, manifest: dict[str, Any]) -> list[ToolEvent]:
    """The LLM cost events of the usage received after the run ended, as attributed."""
    pricing = _pinned_pricing(manifest)
    records, _ = read_journal(run.late_events_path)
    return [
        event
        for record in records
        if _record_payload(record).get("hook") == LLM_OUTPUT
        and extract_openclaw_run_id(_record_payload(record)) is not None
        for event in _llm_events(_record_payload(record), pricing)
    ]


def llm_cost_split(run: RunDirectory, after_sequence: int | None) -> tuple[CostShare, CostShare]:
    """Captured model cost up to raw record ``after_sequence``, and after it.

    Split by when each ``llm_output`` reached Pathlayer, at the recording's
    pinned prices: OpenClaw can report a turn's usage late, so a usage report
    received after the split may cover a model call made before it. Usage
    received after the run ended (``late.jsonl``) is after any split point.
    With no split point, everything is before, late usage included.
    """
    manifest = run.read_manifest()
    pricing = _pinned_pricing(manifest)
    before = CostShare()
    after = CostShare()
    raw, _ = read_journal(run.raw_events_path)
    late, _ = read_journal(run.late_events_path)
    for records, is_late in ((raw, False), (late, True)):
        for record in records:
            payload = _record_payload(record)
            if payload.get("hook") != LLM_OUTPUT:
                continue
            share = _share_of(_llm_events(payload, pricing))
            sequence = record.get("sequence")
            past = after_sequence is not None and (
                is_late
                or (
                    isinstance(sequence, int)
                    and not isinstance(sequence, bool)
                    and sequence > after_sequence
                )
            )
            if past:
                after = after.plus(share)
            else:
                before = before.plus(share)
    return before, after


def build_run_report(run: RunDirectory) -> SessionReport:
    """Rebuild the session report of one recorded run from its directory alone."""
    manifest = run.read_manifest()
    decisions, truncated_journal = read_journal(run.decisions_path)
    ticks = [tick for tick in (_tick_from_decision(record) for record in decisions) if tick]
    final = read_json_object(run.final_path)

    status = str(manifest.get("status") or "")
    completed = status == COMPLETED_STATUS
    # A run between two attempts has no final trace yet. A trace.json it holds
    # is a runtime-timeout snapshot, older than its journals: the provisional
    # report reads the journals instead of passing that snapshot off as the
    # whole history.
    provisional = status == AWAITING_RETRY_STATUS
    trace_available = run.trace_path.is_file() and not provisional
    events: list[ToolEvent] = list(load_trace(run.trace_path).events) if trace_available else []
    events_recorded = len(events) if trace_available else len(decisions)

    ended_at = manifest.get("ended_at")
    attempt_ends = _attempt_ends(run)
    failed_attempts = sum(1 for end in attempt_ends if attempt_end_failed(end))
    if provisional:
        duration = None
    elif completed and len(attempt_ends) > 1:
        duration = _attempts_duration_seconds(attempt_ends)
    else:
        duration = _duration_seconds(
            final, manifest.get("started_at"), ended_at, completed=completed
        )
    notes: list[str] = []
    if truncated_journal:
        notes.append(
            "the last journal line was truncated and was dropped: this run's record "
            "stops one event short"
        )
    if provisional:
        last_error = attempt_end_error(attempt_ends[-1]) if attempt_ends else None
        notes.append(
            f"provisional report: attempt {len(attempt_ends)} of this run did not succeed "
            f"({last_error or 'success=false'}). "
            "OpenClaw may start another attempt of the same run (after a "
            "compaction, a timeout or a provider failover); this report is rewritten when "
            "the run ends, and until then its figures come from the hook journals"
        )
    if completed and manifest.get("ended_by") == ENDED_BY_NEXT_RUN:
        notes.append(
            "this run ended when the next run of its session started: OpenClaw runs one run "
            "at a time per session, so its last attempt, which did not succeed, "
            "was its end"
        )
    if completed and len(attempt_ends) > 1:
        measured = (
            "its duration is the sum of the attempts' durations as measured by OpenClaw, "
            "without the time between attempts (compaction, backoff)"
            if duration is not None
            else "its duration is unknown: at least one attempt reported none"
        )
        notes.append(
            f"OpenClaw ran this run in {len(attempt_ends)} attempts, {failed_attempts} of "
            f"which did not succeed; {measured}"
        )
    error = manifest.get("error")
    if completed and manifest.get("outcome") == "error" and isinstance(error, str):
        notes.append(
            f"OpenClaw reported an error on this run's last attempt: {error}. The run "
            "reached an end, but not a successful one"
        )
    if manifest.get(INTERRUPTED_WHILE_AWAITING_RETRY) is True:
        notes.append(
            f"the listener restarted while this run waited for another attempt after "
            f"{failed_attempts} failed one(s): the run may have ended with its failed "
            "attempt, or a later attempt went unobserved"
        )
    if duration is None and not completed and not provisional:
        # The recorded end is only named when there is one: a run still in flight
        # has none, and claiming otherwise would invent the very stamp this note
        # exists to distrust.
        stamped = ", and its recorded end is when the interruption was noticed"
        notes.append(
            f"duration unknown: this run never reached its end{stamped if ended_at else ''}"
        )
    analyzed = [record for record in decisions if record.get("analyzed", True)]
    legacy = [record for record in analyzed if _is_legacy_decision(record)]
    # OBS-5 reads the hook journals as well. They only add to the report, so a
    # corrupt one costs the attribution, never the rest of the report.
    attribution: CostAttribution | None
    post_run_events: list[ToolEvent] = []
    try:
        cost_events = events if trace_available else _journal_llm_events(run, manifest)
        attribution = build_cost_attribution(run)
        post_run_events = _post_run_llm_events(run, manifest)
    except ValueError:
        cost_events = events
        attribution = None
        notes.append(
            "a hook journal (events.raw.jsonl or late.jsonl) is corrupt: the cost "
            "attribution is unavailable for this run, and the total leaves out any "
            "usage received after the run ended"
        )
    from_journal = not trace_available and bool(cost_events)
    cost = _build_cost(
        manifest,
        cost_events,
        trace_available or from_journal,
        completed=completed,
        legacy_journal=bool(legacy),
        events_from_journal=from_journal,
    )
    late = attribution.late if attribution is not None else CostShare()
    pricing = _pinned_pricing(manifest)
    # A run recorded before 0.1.1 reported its post-run usage as attributed,
    # never in its total: adding it now would print a headline nobody computed.
    # Without a usable snapshot nothing post-run is priced, whatever the version.
    recorded_before_0_1_1 = pricing is not None and not pricing.split_usage
    post_run_in_total = not recorded_before_0_1_1
    post_run_reasons = _unpriced_cache_reasons(post_run_events, after_run=True)
    if late.costed_events and post_run_in_total:
        # Only the annex is added: in-run estimates already come from the trace
        # or raw journal and, when enabled, the budget accumulator.
        cost = replace(cost, post_run_estimated_usd=late.estimated_usd)
        post_run_reasons = [*_estimate_methods(post_run_events, after_run=True), *post_run_reasons]
    if post_run_reasons:
        cost = replace(cost, source="; ".join(filter(None, (cost.source, *post_run_reasons))))
    if (late.costed_events or late.unmeasured_events) and not recorded_before_0_1_1:
        notes.append(
            f"{late.costed_events + late.unmeasured_events} model usage report(s) "
            "reached Pathlayer "
            "after this run had ended. OpenClaw can report aggregated model usage after "
            "agent_end; priced usage is included in the total as received after run, "
            "but was not available to the in-run budget detector. Unpriced usage stays unmeasured"
        )
    elif late.costed_events or late.unmeasured_events:
        notes.append(
            f"{late.costed_events + late.unmeasured_events} model usage report(s) "
            "reached Pathlayer after this run had ended. The run was recorded before "
            "Pathlayer 0.1.1, which kept such usage out of the total: it is attributed "
            "to the run below, not added to the cost figure above"
        )
    if legacy:
        notes.append(
            f"{len(legacy)} of {len(analyzed)} analyzed line(s) were journaled before "
            "end-of-run reports existed: "
            "they carry the action Pathlayer emitted, but no fused score and no detector "
            "confidence except on a STOP, so what the detectors saw there is unknown, not silent"
        )
    if cost.estimated_usd is not None and events_recorded > len(ticks):
        notes.append(
            f"the cost figures cover all {events_recorded} recorded event(s) while the "
            f"detectors only analyzed {len(ticks)}: a passive STOP ends analysis, not the "
            "run, so the per-tick budget signal stops short of the run's own total"
        )
    if not trace_available and not provisional:
        notes.append(
            "trace.json is absent: this run never reached agent_end"
            if not attempt_ends
            else "trace.json is absent: this run was cut before its final agent_end"
        )

    try:
        raw_records, torn = read_journal(run.raw_events_path)
        built = build_proof_ledger(
            raw_records,
            classify_refusals=classifies_refusals(manifest),
            legacy_gate=_legacy_gate_records(run, manifest),
        )
        ledger: ProofLedger | None = built
        if manifest.get("stopped") is True and any(
            entry.statement.startswith("contract checkpoint") for entry in built.entries
        ):
            notes.append(
                "the operator's progress probe runs only until the STOP: the contract "
                "checkpoints are as of the last probe before it, while later tool calls "
                "still appear in the ledger"
            )
        if torn and not truncated_journal:
            notes.append(
                "the last line of the raw event journal was truncated: the proof ledger "
                "stops one record short"
            )
    except ValueError:
        ledger = None
        notes.append("the raw event journal is corrupt: the proof ledger is not reported")
    try:
        gate = _tool_call_gate(run)
    except ValueError:
        gate = None
        notes.append("the tool-call gate log is corrupt: the blocked calls are not reported")
    report = build_session_report(
        run_id=str(manifest.get("run_id") or run.original_run_id),
        status=status,
        ticks=ticks,
        events_recorded=events_recorded,
        events=events if trace_available else None,
        cost=cost,
        cost_attribution=attribution,
        stopped=manifest.get("stopped") is True,
        session_key=manifest.get("session_key"),
        agent_id=manifest.get("agent_id"),
        started_at=manifest.get("started_at"),
        ended_at=ended_at,
        duration_seconds=duration,
        notes=notes,
    )
    return replace(report, proof_ledger=ledger, tool_call_gate=gate)


def _legacy_gate_records(
    run: RunDirectory, manifest: Mapping[str, Any]
) -> list[dict[str, Any]] | None:
    """The gate log of a run recorded before refusals were classified, else ``None``.

    Only the ledger's wording reads it: what the run's events meant was decided
    without the log. A missing or unreadable log is ``[]``, so the ledger says
    it cannot tell who refused a call.
    """
    if GATE_REFUSAL_KIND_KEY in manifest:
        return None
    try:
        records, _ = read_journal(run.gate_path)
    except ValueError:
        return []
    return records


def _tool_call_gate(run: RunDirectory) -> ToolCallGate | None:
    """Summarize ``gate.jsonl``: the tool calls OpenClaw asked about, and those blocked.

    ``None`` for a run without the log (no tool call was asked about, or the
    run was recorded before the log existed). A torn last line is dropped like
    in every other journal.
    """
    records, _ = read_journal(run.gate_path)
    if not records:
        return None
    blocked = tuple(
        BlockedToolCall(
            tool_name=_optional_str(record.get("tool_name")),
            tool_call_id=_optional_str(record.get("tool_call_id")),
            at=_optional_str(record.get("answered_at")),
            reason=_optional_str(record.get("reason")),
        )
        for record in records
        if record.get("decision") == "block"
    )
    would_have_blocked = sum(
        1
        for record in records
        if record.get("decision") != "block"
        and (record.get("run_stopped") is True or record.get("cap_exceeded") is True)
    )
    return ToolCallGate(
        queries=len(records),
        enforced=any(record.get("enforced") is True for record in records),
        blocked=blocked,
        would_have_blocked=would_have_blocked,
    )


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def write_run_report(run: RunDirectory) -> SessionReport:
    """Build the report and persist it as ``report.json`` (same atomic writer).

    The file is the session report plus its plain-language fields (the one
    status line and clock times, see :func:`report_payload`).
    """
    report = build_run_report(run)
    atomic_write_json(run.report_path, report_payload(run, report))
    return report


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _sort_key(run: RunDirectory) -> tuple[str, str]:
    """Chronological, deterministic ordering: recorded start, then run id."""
    try:
        manifest = run.read_manifest()
    except (OSError, ValueError):
        return ("", run.original_run_id)
    started = manifest.get("started_at")
    return (started if isinstance(started, str) else "", run.original_run_id)


def _select_runs(
    store: RunStore, *, run_id: str | None, last: bool, today: bool
) -> list[RunDirectory]:
    """Resolve one selection mode to an ordered list of run directories.

    ``today`` is the one mode that reads the wall clock: it keeps the runs whose
    recorded start falls on the current UTC date, so the same command returns a
    different set tomorrow, and a run started just before midnight UTC is out.
    That is CLI selection, not detection -- nothing downstream of here reads a
    clock.
    """
    runs = sorted(store.list_runs(), key=_sort_key)
    if run_id is not None:
        matches = [run for run in runs if run.original_run_id == run_id]
        if not matches:
            raise LookupError(f"no recorded run found for run_id={run_id!r}")
        if len(matches) > 1:
            raise LookupError(
                f"ambiguous run_id={run_id!r}: {len(matches)} directories match; refine the id"
            )
        return matches
    if last:
        if not runs:
            raise LookupError("no recorded run found")
        return [runs[-1]]
    if today:
        stamp = datetime.now(UTC).date().isoformat()
        return [run for run in runs if _sort_key(run)[0].startswith(stamp)]
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pathlayer-report",
        description="Show the post-session report of one or more recorded OpenClaw runs.",
    )
    parser.add_argument(
        "run_id",
        nargs="?",
        default=None,
        help="Original OpenClaw runId (ctx.runId) of a single run",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--last", action="store_true", help="the most recently started run")
    selection.add_argument("--today", action="store_true", help="every run started today (UTC)")
    selection.add_argument("--all", action="store_true", help="every recorded run")
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=None,
        help="Recorded runs root (default: $PATHLAYER_RUNS_DIR or /var/lib/pathlayer/runs)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print the structured report instead of the human-readable summary",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "print the resume dossier of a single run (resume.md; resume.json with --json), "
            "rebuilt from its directory"
        ),
    )
    parser.add_argument(
        "--technical",
        action="store_true",
        help="append the technical details of a single run: every detector reading",
    )
    parser.add_argument(
        "--cost-attribution",
        action="store_true",
        help=(
            "show captured LLM cost over the selected runs split into attributed to a run "
            "and unattributed, by reason"
        ),
    )
    args = parser.parse_args(argv)

    modes = [args.run_id is not None, args.last, args.today, args.all]
    if sum(1 for mode in modes if mode) != 1:
        parser.error("choose exactly one of: run_id, --last, --today, --all")
    if args.technical and (args.today or args.all or args.as_json or args.cost_attribution):
        parser.error("--technical applies to the text report of one run (run_id or --last)")
    if args.resume and (args.today or args.all or args.technical or args.cost_attribution):
        parser.error("--resume applies to one run (run_id or --last)")

    store = RunStore(args.runs_root or runs_root_from_env())
    if args.resume:
        return _print_resume(store, run_id=args.run_id, last=args.last, as_json=args.as_json)
    try:
        runs = _select_runs(store, run_id=args.run_id, last=args.last, today=args.today)
        if args.cost_attribution:
            attribution = build_store_cost_attribution(runs)
        else:
            reports = [(run, build_run_report(run)) for run in runs]
    except (LookupError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.cost_attribution:
        if args.as_json:
            print(json.dumps(attribution.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"cost attribution over {attribution.runs} run(s), from llm_output hooks")
            print("\n".join(attribution.describe_lines()))
        return 0

    if args.as_json:
        payloads = [report_payload(run, report) for run, report in reports]
        payload: Any = payloads[0] if len(payloads) == 1 else payloads
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    if not reports:
        # An empty-but-valid query is not an error: say so and exit clean.
        print("no run matched the selection")
        return 0
    # One full report when a single run was asked for; one line per run when a
    # whole set was, so a long history stays readable.
    if len(reports) == 1:
        run, report = reports[0]
        print(render_run_text(run, report, technical=args.technical))
    else:
        for run, report in reports:
            print(summary_line(run, report))
    return 0


def _print_resume(store: RunStore, *, run_id: str | None, last: bool, as_json: bool) -> int:
    """Print one run's resume dossier, built on the fly: nothing is written."""
    # Imported here: the dossier module builds on this one.
    from pathlayer.adapters.openclaw_resume import build_resume_dossier, render_resume_markdown

    try:
        (run,) = _select_runs(store, run_id=run_id, last=last, today=False)
        dossier = build_resume_dossier(run)
    except (LookupError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if dossier is None:
        print(
            "no resume dossier: this run ended normally (OpenClaw reported success, "
            "and Pathlayer neither stopped it nor blocked a call)"
        )
        return 0
    if as_json:
        print(json.dumps(dossier, indent=2, ensure_ascii=False))
    else:
        print(render_resume_markdown(dossier), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
