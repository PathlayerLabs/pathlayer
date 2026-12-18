/**
 * Pathlayer plugin (reference implementation for the OpenClaw adapter).
 *
 * Forwards OpenClaw lifecycle hooks to a local Pathlayer HTTP ingest endpoint,
 * and asks it before each tool call whether the run has been stopped.
 * Translation, recording and decisions live in Python (`pathlayer.adapters.openclaw*`);
 * this file stays as dumb as possible.
 *
 * Required OpenClaw config (conversation hooks need explicit opt-in):
 *
 * {
 *   "plugins": {
 *     "entries": {
 *       "pathlayer-plugin": {
 *         "hooks": {
 *           "allowConversationAccess": true
 *         }
 *       }
 *     }
 *   }
 * }
 *
 * Observation hooks are best-effort: every send is fire-and-forget with a short
 * timeout. The `before_tool_call` gate fails open. OpenClaw blocks a tool call
 * when a `before_tool_call` handler throws or times out, so this handler never
 * throws and bounds its own wait far below its hook timeout: when Pathlayer is
 * down, slow, or answers anything but a block, the tool call runs.
 */

import { createHmac, randomBytes } from "node:crypto";

// Keep in sync with DEFAULT_PORT in pathlayer/adapters/openclaw.py
const DEFAULT_PORT = 8787;
const PATHLAYER_URL = process.env.PATHLAYER_URL ?? `http://127.0.0.1:${DEFAULT_PORT}/ingest`;
const SEND_TIMEOUT_MS = 300;

// Before asking, wait at most this long for the run's previous forward, so the
// event that triggered a STOP has reached Pathlayer before the next tool call.
const ORDERING_WAIT_MS = SEND_TIMEOUT_MS;
// Budget of the decision request itself, response body included.
const DECISION_TIMEOUT_MS = 500;
// OpenClaw's budget for the gate. Expiry would block the tool call, so it stays
// far above the most this handler can wait: ORDERING_WAIT_MS + DECISION_TIMEOUT_MS.
const DECISION_HOOK_TIMEOUT_MS = 5000;

// `llm_output` is required for the model cost estimate. The Python side prices
// the token counters it reports (input, output, cache) or, failing those, a
// non-negative `usage.total`; it never infers a model call from `after_tool_call`.
const FORWARDED_HOOKS = ["before_agent_run", "llm_output", "after_tool_call", "agent_end"];
// Compaction hooks carry the whole session history: only their counters leave
// OpenClaw. They prove a compaction happened; Pathlayer never analyzes them.
const COMPACTION_HOOKS = ["before_compaction", "after_compaction"];
const COMPACTION_FIELDS = [
  "messageCount",
  "compactingCount",
  "tokenCount",
  "compactedCount",
  "previousSessionId",
];
const DECISION_HOOK = "before_tool_call";

// The next-turn note reaches OpenClaw at the earliest moment Pathlayer can
// hand it over, because OpenClaw does NOT await `agent_end`: the next turn's
// prompt may be built before that answer is processed.
//  1. The gate: the first `before_tool_call` of a stopped run that Pathlayer
//     blocks is answered with the note. OpenClaw awaits that hook, so the note
//     is queued before the turn can end, hence before any next turn exists.
//  2. `agent_end`, the fallback (a gate answer that was lost or carried no
//     note): the listener answers it with the same note, same key. The forward
//     is fire-and-forget for OpenClaw, but this plugin awaits its own request,
//     so the budget is larger than SEND_TIMEOUT_MS (the listener has just
//     finalized the run's files). It delays nothing: nobody waits for it but
//     the gate, which stops waiting after ORDERING_WAIT_MS.
// Either way the note is enqueued at most once per run by this plugin: OpenClaw
// dedupes an idempotencyKey only among PENDING injections, so a note a turn has
// already consumed would otherwise be queued again for the turn after.
const END_HOOK = "agent_end";
const END_TIMEOUT_MS = 2000;
// The most the gate waits for OpenClaw to accept the note, before answering the
// block. Far below DECISION_HOOK_TIMEOUT_MS together with the other waits.
const ENQUEUE_WAIT_MS = 1000;
// Used when the listener's note carries no usable ttlMs: one hour.
const NOTE_TTL_MS = 3_600_000;

// The latest in-flight forward of each run.
const inflight = new Map();

// Notes this plugin has handed (or is handing) to OpenClaw, by idempotency key:
// at most one enqueue per run. Bounded: the oldest keys are forgotten first.
const MAX_NOTED_RUNS = 512;
const noted = new Set();

function claimNote(key) {
  if (noted.has(key)) {
    return false;
  }
  noted.add(key);
  if (noted.size > MAX_NOTED_RUNS) {
    noted.delete(noted.values().next().value);
  }
  return true;
}

function log(api, level, message) {
  try {
    api.logger[level](message);
  } catch {
    // A logging failure must never turn into a blocked tool call.
  }
}

// Reachability of the listener, as last observed: undefined (unknown), true or
// false. Only a network error (fetch rejects or aborts) makes it unreachable;
// an HTTP answer, whatever its status, proves the listener is up.
let reachable;

function noteReachable(api) {
  const wasUnreachable = reachable === false;
  reachable = true;
  if (wasUnreachable) {
    log(api, "info", `[pathlayer] listener reachable again at ${PATHLAYER_URL}`);
  }
}

function noteUnreachable(api) {
  const wasUnreachable = reachable === false;
  reachable = false;
  if (!wasUnreachable) {
    log(
      api,
      "error",
      `[pathlayer] listener unreachable at ${PATHLAYER_URL}: tool calls are NOT checked ` +
        "(STOP not enforced) and runs are NOT recorded until it answers again",
    );
  }
}

// Per-call detail: debug when the logger has it, warn otherwise.
function logDetail(api, message) {
  log(api, typeof api?.logger?.debug === "function" ? "debug" : "warn", message);
}

function runIdOf(event, ctx) {
  const runId = ctx?.runId ?? event?.runId;
  return typeof runId === "string" && runId.trim() ? runId : undefined;
}

async function post(api, payload, timeoutMs) {
  let response;
  try {
    response = await fetch(PATHLAYER_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "openclaw", payload }),
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (err) {
    noteUnreachable(api);
    throw err;
  }
  noteReachable(api);
  return response;
}

// Resolves, never rejects. With `wantNote`, resolves to the next-turn note the
// listener attached to its answer, if any.
async function forward(api, hook, event, ctx, { timeoutMs = SEND_TIMEOUT_MS, wantNote = false } = {}) {
  let stage = "request";
  try {
    const response = await post(api, { hook, event, ctx }, timeoutMs);
    if (!response.ok) {
      log(api, "warn", `[pathlayer] ${hook} rejected by Pathlayer: HTTP ${response.status}`);
      return undefined;
    }
    log(api, "info", `[pathlayer] forwarded ${hook}`);
    if (wantNote) {
      stage = "answer";
      return (await response.json())?.decision?.next_turn_note;
    }
  } catch (err) {
    logDetail(api, `[pathlayer] failed to forward ${hook}: ${err}`);
    if (wantNote) {
      // A note could have been expected: say once that it is lost.
      const reason = stage === "answer" ? "answer is not valid JSON" : `no answer: ${err?.name ?? err}`;
      log(api, "warn", `[pathlayer] next-turn note not received for run ${runIdOf(event, ctx) ?? "unknown"} (${reason})`);
    }
  }
  return undefined;
}

// OpenClaw's `enqueueNextTurnInjection`: the workflow facade, else the
// deprecated flat alias. Returns [function, owner] or undefined.
function injectionApi(api) {
  const workflow = api?.session?.workflow;
  if (typeof workflow?.enqueueNextTurnInjection === "function") {
    return [workflow.enqueueNextTurnInjection, workflow];
  }
  if (typeof api?.enqueueNextTurnInjection === "function") {
    return [api.enqueueNextTurnInjection, api];
  }
  return undefined;
}

// Hands the listener's note to OpenClaw for the session's next turn. Fail
// open: nothing here throws, and OpenClaw rejects silently (`enqueued: false`
// for a policy refusal, a duplicate, a limit), so the result is logged.
async function enqueueNote(api, note, ctx) {
  const key = typeof note?.idempotencyKey === "string" && note.idempotencyKey ? note.idempotencyKey : undefined;
  if (key !== undefined && !claimNote(key)) {
    logDetail(api, `[pathlayer] next-turn note ${key} already handed to OpenClaw`);
    return;
  }
  let handed = false;
  try {
    const sessionKey = ctx?.sessionKey;
    if (typeof note?.text !== "string" || !note.text.trim()) {
      return;
    }
    if (typeof sessionKey !== "string" || !sessionKey) {
      logDetail(api, "[pathlayer] next-turn note skipped: agent_end carries no sessionKey");
      return;
    }
    const target = injectionApi(api);
    if (target === undefined) {
      logDetail(api, "[pathlayer] next-turn note skipped: this OpenClaw has no enqueueNextTurnInjection");
      return;
    }
    const [enqueue, owner] = target;
    const ttlMs = Number.isFinite(note.ttlMs) && note.ttlMs > 0 ? note.ttlMs : NOTE_TTL_MS;
    const injection = { sessionKey, text: note.text, ttlMs };
    if (typeof ctx?.agentId === "string" && ctx.agentId) {
      injection.agentId = ctx.agentId;
    }
    if (typeof note.idempotencyKey === "string" && note.idempotencyKey) {
      injection.idempotencyKey = note.idempotencyKey;
    }
    const result = await enqueue.call(owner, injection);
    handed = true;
    log(
      api,
      "info",
      `[pathlayer] next-turn note ${result?.enqueued === true ? "enqueued" : "NOT enqueued (enqueued: false)"}` +
        ` for session ${sessionKey}`,
    );
  } catch (err) {
    log(api, "warn", `[pathlayer] next-turn note failed: ${err}`);
  } finally {
    if (!handed && key !== undefined) {
      // Not accepted (an error, no sessionKey, no API): a later answer may try.
      noted.delete(key);
    }
  }
}

function track(runId, sending) {
  if (runId === undefined) {
    return;
  }
  inflight.set(runId, sending);
  // forward() never rejects, so this chain cannot either.
  sending.finally(() => {
    if (inflight.get(runId) === sending) {
      inflight.delete(runId);
    }
  });
}

function registerHook(api, hook, project = (event) => event) {
  api.on(
    hook,
    (event, ctx) => {
      track(runIdOf(event, ctx), forward(api, hook, project(event), ctx));
    },
    { timeoutMs: SEND_TIMEOUT_MS },
  );
}

// Like registerHook, then enqueues the note the listener answers with. The
// handler returns at once (OpenClaw does not wait for `agent_end`), and the
// enqueue is chained apart from the tracked forward.
function registerEndHook(api) {
  api.on(
    END_HOOK,
    (event, ctx) => {
      const sending = forward(api, END_HOOK, event, ctx, { timeoutMs: END_TIMEOUT_MS, wantNote: true });
      track(runIdOf(event, ctx), sending);
      sending.then((note) => (note === undefined ? undefined : enqueueNote(api, note, ctx)));
    },
    { timeoutMs: SEND_TIMEOUT_MS },
  );
}

function compactionCounters(event) {
  const counters = {};
  for (const field of COMPACTION_FIELDS) {
    if (event?.[field] !== undefined) {
      counters[field] = event[field];
    }
  }
  return counters;
}

function delay(ms) {
  return new Promise((resolve) => {
    setTimeout(resolve, ms).unref?.();
  });
}

// Keyed per plugin process: equal calls get equal fingerprints within one
// gateway process, and a fingerprint in gate.jsonl cannot be confirmed by
// hashing guessed arguments.
const DIGEST_KEY = randomBytes(32);

function canonical(value) {
  if (Array.isArray(value)) {
    return value.map(canonical);
  }
  if (value !== null && typeof value === "object") {
    const sorted = {};
    for (const key of Object.keys(value).sort()) {
      sorted[key] = canonical(value[key]);
    }
    return sorted;
  }
  return value;
}

// Keyed fingerprint of (tool, arguments): equal for identical calls, so
// Pathlayer can cap identical calls in flight without seeing the arguments.
// The JSON round trip first applies toJSON (a Date) and drops what JSON drops,
// so canonical() only ever sees plain JSON values.
function paramsDigest(event) {
  try {
    const params = event?.params === undefined ? null : JSON.parse(JSON.stringify(event.params));
    const identity = JSON.stringify({
      tool: event?.toolName ?? null,
      params: canonical(params ?? null),
    });
    return createHmac("sha256", DIGEST_KEY).update(identity).digest("hex");
  } catch {
    // Unserializable arguments (a cycle, a BigInt): no fingerprint, no cap.
    return undefined;
  }
}

// Identifiers and a keyed fingerprint only: tool arguments never leave
// OpenClaw for a decision.
function decisionQuery(event, ctx) {
  return {
    hook: DECISION_HOOK,
    event: {
      toolName: event?.toolName,
      toolCallId: event?.toolCallId,
      runId: event?.runId,
      paramsDigest: paramsDigest(event),
    },
    ctx: { runId: ctx?.runId, sessionKey: ctx?.sessionKey, agentId: ctx?.agentId },
  };
}

async function decide(api, event, ctx) {
  try {
    const runId = runIdOf(event, ctx);
    const pending = runId === undefined ? undefined : inflight.get(runId);
    if (pending !== undefined) {
      await Promise.race([pending, delay(ORDERING_WAIT_MS)]);
    }
    const response = await post(api, decisionQuery(event, ctx), DECISION_TIMEOUT_MS);
    if (!response.ok) {
      return undefined;
    }
    const decision = (await response.json())?.decision;
    if (decision?.block === true) {
      const reason =
        typeof decision.blockReason === "string" && decision.blockReason
          ? decision.blockReason
          : "Pathlayer stopped this run.";
      log(api, "warn", `[pathlayer] blocked ${event?.toolName}: ${reason}`);
      if (decision.next_turn_note !== undefined) {
        // OpenClaw awaits this hook: queue the note before the block is answered.
        await Promise.race([enqueueNote(api, decision.next_turn_note, ctx), delay(ENQUEUE_WAIT_MS)]);
      }
      return { block: true, blockReason: reason };
    }
  } catch (err) {
    logDetail(api, `[pathlayer] no decision for ${event?.toolName}, allowing it: ${err}`);
  }
  return undefined;
}

const plugin = {
  id: "pathlayer-plugin",
  name: "Pathlayer capture",
  description:
    "Forwards OpenClaw run lifecycle and tool events to a local Pathlayer recorder, " +
    "and blocks the tool calls of a run it stopped when the recorder enforces STOP.",
  register(api) {
    for (const hook of FORWARDED_HOOKS) {
      if (hook === END_HOOK) {
        registerEndHook(api);
      } else {
        registerHook(api, hook);
      }
    }
    for (const hook of COMPACTION_HOOKS) {
      registerHook(api, hook, compactionCounters);
    }
    api.on(DECISION_HOOK, (event, ctx) => decide(api, event, ctx), {
      timeoutMs: DECISION_HOOK_TIMEOUT_MS,
    });
    log(
      api,
      "info",
      `[pathlayer] plugin registered (${[...FORWARDED_HOOKS, ...COMPACTION_HOOKS, DECISION_HOOK].join(", ")}) -> ${PATHLAYER_URL}`,
    );
  },
};

// Read by the plugin's tests only.
export const _internals = {
  COMPACTION_HOOKS,
  compactionCounters,
  paramsDigest,
  DECISION_TIMEOUT_MS,
  DECISION_HOOK_TIMEOUT_MS,
  ORDERING_WAIT_MS,
  SEND_TIMEOUT_MS,
  END_TIMEOUT_MS,
  ENQUEUE_WAIT_MS,
  NOTE_TTL_MS,
  resetNotes: () => noted.clear(),
  resetReachability: () => {
    reachable = undefined;
  },
};

export default plugin;
