"""Facts an OpenClaw run's tool calls establish, read from its raw journal.

OpenClaw's runtime reports what a tool call did in the ``after_tool_call``
result: an ``exec`` carries its exit code, failure kind, time-out flag and
working directory in ``result.details``; a ``write`` answers with the number of
bytes it wrote; a call the runtime refused carries ``details.status:
"blocked"`` and the refusal reason. The agent chooses the command, never these
fields, so they are observed facts, not claims.

This module extracts them, and nothing else:

- It is pure: it reads payloads already journaled and returns facts. It never
  feeds a detector, and adds no field to the events the pipeline analyzes.
  Mapping ``details.exitCode`` onto the ``exit_code`` progress anchor would
  make ``no_progress`` able to STOP on OpenClaw, and silence the loop detector
  on a run of identical successful calls; that needs its own labeled evidence.
- It abstains on anything it cannot read: an absent, mistyped or malformed
  field yields no fact rather than a guess.
- A command sent to the background with a trailing ``&`` is only known to
  have been started. Edits, patches and writes that change nothing yield no
  fact.
- A fact says what a call did, never that the task was done. An exit code of 0
  proves that a command exited 0; a write proves that bytes were written at
  that moment, not what the file holds now, and its size is as the tool
  reported it (characters in 2026.7.1, UTF-8 bytes later). An edit proves the
  tool replaced that many blocks then. A read proves only that the file was
  readable at that moment and how long its text was; the text itself is never
  kept, and nothing says the agent understood it or that the file is unchanged.

Each fact points back to the raw journal record (``sequence``, which
``decisions.jsonl`` also names) and to the normalized event the recorder
derived from it (``event_id``, its id in the durable state), so a reader can
check it against the source.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pathlayer.adapters.openclaw_lifecycle import (
    AFTER_TOOL_CALL,
    PLUGIN_REFUSAL,
    is_pathlayer_refusal,
)
from pathlayer.postmortem import (
    LEDGER_FAILED,
    LEDGER_PROVEN,
    LEDGER_UNPROVEN,
    LedgerEntry,
    ProofLedger,
)

# The answer ``gate.jsonl`` records for a refused call (the recorder's ``GATE_BLOCK``).
_GATE_BLOCK = "block"

# The raw journal hook of the recorder's progress-probe records (ANC-2/ANC-4).
PROOF_HOOK = "pathlayer_progress_proof"

# Longest command or error text kept in a fact.
MAX_FACT_TEXT_CHARS = 200

# "Successfully wrote 1113 bytes to chess/index.html": OpenClaw's write tool.
# The number is a character count in 2026.7.1 and a UTF-8 byte count in later
# versions, so it is kept as reported, not as bytes.
_WROTE = re.compile(r"^Successfully wrote (\d+) bytes to (.+)$")

# "Successfully replaced 1 block(s) in doc.md.": OpenClaw's edit tool.
_EDITED = re.compile(r"^Successfully replaced (\d+) block\(s\) in (.+)\.$")


class FactKind(str, Enum):
    """What one tool call established."""

    COMMAND_SUCCEEDED = "command_succeeded"
    COMMAND_FAILED = "command_failed"
    COMMAND_TIMED_OUT = "command_timed_out"
    COMMAND_BACKGROUNDED = "command_backgrounded"
    FILE_WRITTEN = "file_written"
    FILE_EDITED = "file_edited"
    FILE_READ = "file_read"
    CALL_BLOCKED = "call_blocked"
    CALL_FAILED = "call_failed"


@dataclass(frozen=True, slots=True)
class OpenClawFact:
    """One observed fact about one tool call, traceable to its journal record."""

    kind: FactKind
    sequence: int
    event_id: str
    tool: str
    tool_call_id: str | None
    detail: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "sequence": self.sequence,
            "event_id": self.event_id,
            "tool": self.tool,
            "tool_call_id": self.tool_call_id,
            "detail": dict(self.detail),
        }


_Make = Callable[["FactKind", dict[str, Any]], "OpenClawFact"]


def extract_facts(
    records: Iterable[Mapping[str, Any]],
    *,
    classify_refusals: bool = False,
    legacy_gate: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[OpenClawFact, ...]:
    """Every fact the ``after_tool_call`` records of a raw journal establish, in order.

    ``records`` are raw journal records (``{"sequence": ..., "payload": ...}``,
    as in ``events.raw.jsonl``). Other hooks, and records without a usable
    sequence or tool name, are skipped.

    ``classify_refusals`` is the run's
    :func:`~pathlayer.adapters.openclaw_lifecycle.classifies_refusals`: only
    then is a blocked call shaped like Pathlayer's refusal marked
    ``by_pathlayer``, exactly as the recorder classified it. A passive run
    blocks nothing, so the same shape there is a refusal Pathlayer did not make.

    ``legacy_gate`` is for a run recorded before ``gate_refusal_kind`` existed
    (0.1.2 or earlier): its ``gate.jsonl`` records (``[]`` when the log is
    missing), ``None`` for any other run. It changes how a refusal is *shown*,
    never how the run was analyzed: a refusal-shaped result whose tool call id
    has only ``block`` records in the gate log is marked ``by_pathlayer``;
    one the log cannot settle (no log, no record, conflicting records) carries
    ``attribution_gap``, the reason Pathlayer's part is unknown.
    """
    gate_answers = _gate_answers(legacy_gate) if legacy_gate is not None else None
    facts: list[OpenClawFact] = []
    for record in records:
        sequence = record.get("sequence")
        payload = record.get("payload")
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            continue
        if not isinstance(payload, Mapping) or payload.get("hook") != AFTER_TOOL_CALL:
            continue
        event = payload.get("event")
        if not isinstance(event, Mapping):
            continue
        fact = _fact(event, sequence, classify_refusals, gate_answers, bool(legacy_gate))
        if fact is not None:
            facts.append(fact)
    return tuple(facts)


def _gate_answers(records: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    """The answers ``gate.jsonl`` recorded, per tool call id."""
    answers: dict[str, set[str]] = {}
    for record in records:
        call_id = record.get("tool_call_id")
        decision = record.get("decision")
        if isinstance(call_id, str) and call_id and isinstance(decision, str):
            answers.setdefault(call_id, set()).add(decision)
    return answers


def _legacy_attribution(
    event: Mapping[str, Any], answers: dict[str, set[str]], has_log: bool
) -> tuple[bool, str | None]:
    """Who refused a plugin-refused call of a legacy run: ``(by_pathlayer, gap)``.

    ``(True, None)``: a Pathlayer-worded refusal whose call id only has
    ``block`` answers in the gate log. ``(False, None)``: the gate allowed it,
    so another plugin refused. ``(False, gap)``: the evidence is missing or
    ambiguous, and ``gap`` says what is missing.
    """
    call_id = event.get("toolCallId")
    if not has_log:
        return False, GAP_NO_GATE_LOG
    decisions = answers.get(call_id) if isinstance(call_id, str) else None
    if not decisions:
        return False, GAP_NO_GATE_RECORD
    if decisions == {_GATE_BLOCK}:
        if is_pathlayer_refusal(event):
            return True, None
        return False, GAP_CONFLICT
    if _GATE_BLOCK in decisions:
        return False, GAP_CONFLICT
    return False, None


def _fact(
    event: Mapping[str, Any],
    sequence: int,
    classify_refusals: bool,
    gate_answers: dict[str, set[str]] | None = None,
    has_log: bool = False,
) -> OpenClawFact | None:
    tool = event.get("toolName")
    if not isinstance(tool, str) or not tool:
        return None
    call_id = event.get("toolCallId")
    result = event.get("result")
    details = result.get("details") if isinstance(result, Mapping) else None
    details = details if isinstance(details, Mapping) else {}

    def make(kind: FactKind, detail: dict[str, Any]) -> OpenClawFact:
        return OpenClawFact(
            kind=kind,
            sequence=sequence,
            # Same id as the recorder gives the normalized event (offset 0:
            # one after_tool_call is one event).
            event_id=f"openclaw:{sequence}:0",
            tool=tool,
            tool_call_id=call_id if isinstance(call_id, str) else None,
            detail=detail,
        )

    exec_denied = _exec_approval_denied(tool, result)
    if details.get("status") == "blocked" or exec_denied is not None:
        reason = details.get("reason")
        denied = exec_denied if exec_denied is not None else details.get("deniedReason")
        params = event.get("params")
        command = params.get("command") if isinstance(params, Mapping) else None
        blocked: dict[str, Any] = {
            "command": _clip(command) if isinstance(command, str) else None,
            "command_sha256": _sha256(command) if isinstance(command, str) else None,
            "denied_reason": denied if isinstance(denied, str) else None,
            "reason": _clip(reason) if isinstance(reason, str) else None,
            "by_pathlayer": classify_refusals and is_pathlayer_refusal(event),
        }
        if gate_answers is not None and not classify_refusals and denied == PLUGIN_REFUSAL:
            # A run recorded before the recorder classified refusals: the
            # gate log, when it has the call, says who refused. Presentation
            # only: the run's events were translated without it.
            blocked["by_pathlayer"], gap = _legacy_attribution(event, gate_answers, has_log)
            if gap is not None:
                blocked["attribution_gap"] = gap
        return make(FactKind.CALL_BLOCKED, blocked)
    if tool == "exec":
        return _exec_fact(event, details, make)
    error = event.get("error")
    if isinstance(error, str) and error.strip():
        return make(FactKind.CALL_FAILED, {"error": _clip(error.strip())})
    if tool == "write":
        return _write_fact(event, result, make)
    if tool == "edit":
        return _edit_fact(result, make)
    if tool == "read":
        return _read_fact(event, result, make)
    return None


def _exec_fact(
    event: Mapping[str, Any], details: Mapping[str, Any], make: _Make
) -> OpenClawFact | None:
    params = event.get("params")
    command = params.get("command") if isinstance(params, Mapping) else None
    base: dict[str, Any] = {
        "command": _clip(command) if isinstance(command, str) else None,
        "command_sha256": _sha256(command) if isinstance(command, str) else None,
        "cwd": details.get("cwd") if isinstance(details.get("cwd"), str) else None,
    }
    failure_kind = details.get("failureKind")
    if failure_kind in _TIMEOUT_FAILURE_KINDS:
        return make(FactKind.COMMAND_TIMED_OUT, base)
    exit_code = details.get("exitCode")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        # No exit code: still running (``background`` / ``yieldMs``), killed
        # by a signal, or an unknown runtime. Nothing observed about its end.
        error = event.get("error")
        if isinstance(error, str) and error.strip():
            return make(FactKind.CALL_FAILED, {**base, "error": _clip(error.strip())})
        return None
    if exit_code == 0 and details.get("status") == "completed" and not _has_error(event):
        if isinstance(command, str) and _shell_backgrounded(command):
            # The shell exited 0 after sending the command to the background:
            # nothing says the command itself ran.
            return make(FactKind.COMMAND_BACKGROUNDED, {**base, "exit_code": 0})
        return make(FactKind.COMMAND_SUCCEEDED, {**base, "exit_code": 0})
    if exit_code == 0:
        # Exit 0 with a failed status or an error: contradictory, no fact.
        return None
    return make(
        FactKind.COMMAND_FAILED,
        {
            **base,
            "exit_code": exit_code,
            "failure_kind": failure_kind if isinstance(failure_kind, str) else None,
        },
    )


def _write_fact(event: Mapping[str, Any], result: Any, make: _Make) -> OpenClawFact | None:
    text = _first_text(result)
    if text is None:
        return None
    match = _WROTE.match(text.strip())
    if match is None:
        return None
    params = event.get("params")
    content = params.get("content") if isinstance(params, Mapping) else None
    return make(
        FactKind.FILE_WRITTEN,
        {
            "path": match.group(2),
            # As the write tool reported it: characters in 2026.7.1, UTF-8
            # bytes later.
            "reported_size": int(match.group(1)),
            "content_utf8_bytes": (
                len(content.encode("utf-8")) if isinstance(content, str) else None
            ),
            # The content the agent asked to write: what was written at that
            # moment, not what the file holds now.
            "content_sha256": _sha256(content) if isinstance(content, str) else None,
        },
    )


def _edit_fact(result: Any, make: _Make) -> OpenClawFact | None:
    text = _first_text(result)
    match = _EDITED.match(text.strip()) if text is not None else None
    if match is None:
        return None
    return make(FactKind.FILE_EDITED, {"path": match.group(2), "blocks": int(match.group(1))})


def _read_fact(event: Mapping[str, Any], result: Any, make: _Make) -> OpenClawFact | None:
    text = _first_text(result)
    params = event.get("params")
    path = params.get("path") if isinstance(params, Mapping) else None
    if text is None or not isinstance(path, str) or not path:
        return None
    # Only the length: the text is the file's, never kept.
    return make(FactKind.FILE_READ, {"path": path, "chars": len(text)})


# exec failure kinds that mean the command ran out of time. A denied approval
# also sets ``timedOut`` when its reason mentions a timeout, without running.
_TIMEOUT_FAILURE_KINDS = frozenset({"overall-timeout", "no-output-timeout"})


def _has_error(event: Mapping[str, Any]) -> bool:
    error = event.get("error")
    return isinstance(error, str) and bool(error.strip())


def _shell_backgrounded(command: str) -> bool:
    """A command ending with a shell ``&`` (not ``&&``): sent to the background."""
    stripped = command.rstrip()
    return stripped.endswith("&") and not stripped.endswith("&&")


def _exec_approval_denied(tool: str, result: Any) -> str | None:
    """The reason of an ``exec`` the gateway's approval denied, or ``None``.

    OpenClaw answers such a call with ``status: failed``, no exit code and the
    text ``Exec denied (gateway id=..., <reason>): <command>``: the command
    never ran.
    """
    if tool != "exec":
        return None
    text = _first_text(result)
    if text is None or not text.startswith("Exec denied ("):
        return None
    head = text[len("Exec denied (") :].split(")", 1)[0]
    reason = head.split(", ", 1)[1] if ", " in head else ""
    return f"exec-approval: {reason}" if reason else "exec-approval"


def _first_text(result: Any) -> str | None:
    if not isinstance(result, Mapping):
        return None
    content = result.get("content")
    if not isinstance(content, list) or not content:
        return None
    first = content[0]
    if not isinstance(first, Mapping) or first.get("type") != "text":
        return None
    text = first.get("text")
    return text if isinstance(text, str) else None


def _clip(text: str) -> str:
    if len(text) <= MAX_FACT_TEXT_CHARS:
        return text
    return text[: MAX_FACT_TEXT_CHARS - 3] + "..."


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def facts_to_json(facts: Iterable[OpenClawFact]) -> str:
    """Deterministic JSON of a fact list (sorted keys), for snapshots and exports."""
    return json.dumps([fact.to_dict() for fact in facts], sort_keys=True, ensure_ascii=False)


def build_proof_ledger(
    records: Iterable[Mapping[str, Any]],
    *,
    classify_refusals: bool = False,
    legacy_gate: Sequence[Mapping[str, Any]] | None = None,
) -> ProofLedger:
    """The proof ledger of a run: its facts in three columns, identical ones grouped.

    - **proven**: commands that exited 0, files written or edited (what the
      runtime confirmed, at that moment), files read back (only that they were
      readable then);
    - **failed**: commands that exited non-zero or timed out, failed calls,
      calls OpenClaw or another plugin refused;
    - **unproven**: commands sent to the background (their exit 0 only says
      they started), calls Pathlayer's own gate refused (they never ran;
      flagged ``not_run_by_pathlayer``), and tool calls whose result says
      nothing observable about how they ended (a search), counted per tool.

    ``classify_refusals`` is the run's
    :func:`~pathlayer.adapters.openclaw_lifecycle.classifies_refusals`, as for
    :func:`extract_facts`, and so is ``legacy_gate``: for a run recorded before
    refusals were classified, the gate log lets the ledger say which refusals
    were Pathlayer's, and say so when it cannot tell.

    Identical facts (same kind, full command, working directory, path, content
    and error) are one entry with a count, in the order of their first
    occurrence. A command's working directory is named when it differs from the
    run's most common one. Text the agent controls (commands, paths, errors) is
    rendered on one line, with control characters escaped, so it cannot forge
    ledger lines or terminal output.
    """
    materialized = list(records)
    facts = extract_facts(
        materialized, classify_refusals=classify_refusals, legacy_gate=legacy_gate
    )
    with_fact = {fact.sequence for fact in facts}
    cwds = Counter(fact.detail["cwd"] for fact in facts if isinstance(fact.detail.get("cwd"), str))
    usual_cwd = cwds.most_common(1)[0][0] if cwds else None
    groups: dict[tuple[Any, ...], list[OpenClawFact]] = {}
    for fact in facts:
        groups.setdefault(_identity(fact), []).append(fact)
    entries = [
        LedgerEntry(
            status=ledger_status(group[0]),
            statement=_statement(group[0], usual_cwd),
            count=len(group),
            sequences=tuple(fact.sequence for fact in group),
            not_run_by_pathlayer=is_refused_by_pathlayer(group[0]),
        )
        for group in groups.values()
    ]
    silent: dict[str, list[int]] = {}
    for record in materialized:
        sequence = record.get("sequence")
        payload = record.get("payload")
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence in with_fact:
            continue
        if not isinstance(payload, Mapping) or payload.get("hook") != AFTER_TOOL_CALL:
            continue
        event = payload.get("event")
        tool = event.get("toolName") if isinstance(event, Mapping) else None
        if isinstance(tool, str) and tool:
            silent.setdefault(tool, []).append(sequence)
    entries.extend(
        LedgerEntry(
            status=LEDGER_UNPROVEN,
            statement=f"{_inline(tool)}: no outcome fact in its result",
            count=len(sequences),
            sequences=tuple(sequences),
        )
        for tool, sequences in silent.items()
    )
    entries.extend(_contract_entries(materialized))
    return ProofLedger(entries=tuple(entries))


def _contract_entries(records: list[Mapping[str, Any]]) -> list[LedgerEntry]:
    """The checkpoints of the operator's progress contract, at their last observation.

    Read from the proof records the recorder journals when a progress probe is
    configured (``pathlayer_progress_proof``, internal records only: an
    external payload can never use that hook). The probe runs outside the
    agent, so a satisfied checkpoint is the strongest fact in the ledger. Each
    required checkpoint of the latest contract is reported once, at its last
    observation: satisfied (proven), not satisfied (failed), or not observed
    by the last probe that named it (unproven).
    """
    required: tuple[str, ...] = ()
    last: dict[str, tuple[str, int, str | None]] = {}
    # The last observed value of each checkpoint, kept through unobserved probes.
    known: dict[str, tuple[bool, int]] = {}
    for record in records:
        payload = record.get("payload")
        sequence = record.get("sequence")
        if record.get("internal_lifecycle") is not True or not isinstance(payload, Mapping):
            continue
        if payload.get("hook") != PROOF_HOOK:
            continue
        if isinstance(sequence, bool) or not isinstance(sequence, int):
            continue
        spec = payload.get("proof_spec")
        if isinstance(spec, Mapping) and isinstance(spec.get("required"), list):
            names = tuple(name for name in spec["required"] if isinstance(name, str))
            if names != required:
                required = names
                last = {}
                known = {}
        proof = payload.get("progress_proof")
        checkpoints = proof.get("checkpoints") if isinstance(proof, Mapping) else None
        if isinstance(checkpoints, Mapping):
            for name, value in checkpoints.items():
                if isinstance(name, str) and isinstance(value, bool):
                    status = LEDGER_PROVEN if value else LEDGER_FAILED
                    last[name] = (status, sequence, None)
                    known[name] = (value, sequence)
        marker = payload.get("progress_proof_unobserved")
        unobserved = marker.get("unobserved") if isinstance(marker, Mapping) else None
        if isinstance(unobserved, list):
            reason = marker.get("reason") if isinstance(marker, Mapping) else None
            for name in unobserved:
                if isinstance(name, str):
                    last[name] = (
                        LEDGER_UNPROVEN,
                        sequence,
                        _clip(reason) if isinstance(reason, str) else None,
                    )
    entries = []
    for name in required:
        if name not in last:
            entries.append(
                LedgerEntry(
                    status=LEDGER_UNPROVEN,
                    statement=f"contract checkpoint `{name}`: never observed",
                    count=1,
                    sequences=(),
                )
            )
            continue
        status, sequence, reason = last[name]
        label = _inline(name)
        if status == LEDGER_PROVEN:
            statement = (
                f"contract checkpoint `{label}` satisfied at the last probe (record {sequence})"
            )
        elif status == LEDGER_FAILED:
            statement = (
                f"contract checkpoint `{label}` not satisfied at the last probe (record {sequence})"
            )
        else:
            why = f": {_inline(reason)}" if reason else ""
            earlier = ""
            if name in known:
                value, seen_at = known[name]
                state = "satisfied" if value else "not satisfied"
                earlier = f" (last observed {state} at record {seen_at})"
            statement = (
                f"contract checkpoint `{label}` not observed by the last probe{why}{earlier}"
            )
        entries.append(
            LedgerEntry(status=status, statement=statement, count=1, sequences=(sequence,))
        )
    return entries


# How the ledger words a call Pathlayer's gate refused (it never ran). Wording
# only: a reader of the ledger counts these calls by the entry's structured
# ``not_run_by_pathlayer`` flag, never by this text, which a clip can cut.
NOT_RUN_BY_PATHLAYER = " not run: blocked by Pathlayer"
# Why a legacy run's refusal cannot be attributed (see ``extract_facts``).
GAP_NO_GATE_LOG = "gate log missing, cannot tell if Pathlayer blocked it"
GAP_NO_GATE_RECORD = "no matching gate log record, cannot tell if Pathlayer blocked it"
GAP_CONFLICT = "gate log and result disagree, cannot tell if Pathlayer blocked it"


def is_refused_by_pathlayer(fact: OpenClawFact) -> bool:
    """True for a call Pathlayer's own gate refused, as the recorder classified it."""
    return fact.kind is FactKind.CALL_BLOCKED and fact.detail.get("by_pathlayer") is True


def ledger_status(fact: OpenClawFact) -> str:
    """The ledger column a fact belongs to: proven, failed or unproven.

    A call Pathlayer's own gate refused never ran: it proves nothing and is no
    failure of the agent, so it is unproven ("not run"). A refusal by OpenClaw
    or another plugin stays a failed call.
    """
    if fact.kind is FactKind.COMMAND_BACKGROUNDED:
        return LEDGER_UNPROVEN
    if is_refused_by_pathlayer(fact):
        return LEDGER_UNPROVEN
    if fact.kind in {
        FactKind.COMMAND_SUCCEEDED,
        FactKind.FILE_WRITTEN,
        FactKind.FILE_EDITED,
        FactKind.FILE_READ,
    }:
        return LEDGER_PROVEN
    return LEDGER_FAILED


def _identity(fact: OpenClawFact) -> tuple[Any, ...]:
    """What makes two facts the same fact: never the clipped text alone."""
    detail = fact.detail
    return (
        fact.kind,
        fact.tool,
        detail.get("command_sha256"),
        detail.get("cwd"),
        detail.get("exit_code"),
        detail.get("failure_kind"),
        detail.get("path"),
        detail.get("content_sha256"),
        detail.get("reported_size"),
        detail.get("blocks"),
        detail.get("chars"),
        detail.get("error"),
        detail.get("denied_reason"),
        detail.get("by_pathlayer"),
        detail.get("attribution_gap"),
    )


def _inline(value: Any) -> str:
    """Agent-controlled text on one line: control characters escaped, never interpreted."""
    text = str(value)
    return "".join(
        char
        if char.isprintable()
        else {"\n": "\\n", "\r": "\\r", "\t": "\\t"}.get(char, f"\\x{ord(char):02x}")
        if ord(char) < 0x100
        else f"\\u{ord(char):04x}"
        for char in text
    )


def _statement(fact: OpenClawFact, usual_cwd: str | None = None) -> str:
    detail = fact.detail
    command = f"`{_inline(detail['command'])}`" if detail.get("command") else "a command"
    cwd = detail.get("cwd")
    where = f" in {_inline(cwd)}" if isinstance(cwd, str) and cwd != usual_cwd else ""
    if fact.kind is FactKind.COMMAND_BACKGROUNDED:
        return f"{command}{where} started in the background: whether it ran is not observed"
    if fact.kind is FactKind.COMMAND_SUCCEEDED:
        return f"{command}{where} exited 0"
    if fact.kind is FactKind.COMMAND_FAILED:
        kind = f", {_inline(detail['failure_kind'])}" if detail.get("failure_kind") else ""
        return f"{command}{where} exited {detail.get('exit_code')}{kind}"
    if fact.kind is FactKind.COMMAND_TIMED_OUT:
        return f"{command}{where} timed out"
    if fact.kind is FactKind.FILE_WRITTEN:
        return f"wrote {_inline(detail.get('path'))} (reported size {detail.get('reported_size')})"
    if fact.kind is FactKind.FILE_EDITED:
        return f"edited {_inline(detail.get('path'))} ({detail.get('blocks')} block(s) replaced)"
    if fact.kind is FactKind.FILE_READ:
        return f"read {_inline(detail.get('path'))} back ({detail.get('chars')} characters)"
    tool = _inline(fact.tool)
    if fact.kind is FactKind.CALL_BLOCKED:
        what = command if detail.get("command") else f"{tool} call"
        if detail.get("by_pathlayer"):
            return f"{what}{NOT_RUN_BY_PATHLAYER}"
        gap = detail.get("attribution_gap")
        if gap:
            return f"{what} denied before running; {gap}"
        denied = _inline(detail.get("denied_reason") or "no reason given")
        return f"{what} denied by OpenClaw ({denied})"
    return f"{tool} failed: {_inline(detail.get('error'))}"
