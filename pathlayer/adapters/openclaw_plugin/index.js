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

// The latest in-flight forward of each run.
const inflight = new Map();

function log(api, level, message) {
  try {
    api.logger[level](message);
  } catch {
    // A logging failure must never turn into a blocked tool call.
  }
}

// Reachability of the listener, as last observed: undefined (unknown), true or
// false. Only a network error (the connection is refused or dropped) makes it
// unreachable; an HTTP answer, whatever its status, proves the listener is up.
// A timeout proves neither: the listener accepted the request but did not
// answer in time, so it is reported as slow, never as unreachable.
let reachable;

// Slowdown episode: which kinds of request ("forward", "gate") have timed out
// since the listener last answered in time. Each kind is reported once per
// episode, and the end of an episode once, like an outage and its recovery.
const slowSince = { forward: false, gate: false };

function clearSlow() {
  const wasSlow = slowSince.forward || slowSince.gate;
  slowSince.forward = false;
  slowSince.gate = false;
  return wasSlow;
}

function noteReachable(api) {
  const wasUnreachable = reachable === false;
  const wasSlow = clearSlow();
  reachable = true;
  if (wasUnreachable) {
    log(api, "info", `[pathlayer] listener reachable again at ${PATHLAYER_URL}`);
  } else if (wasSlow) {
    log(api, "info", `[pathlayer] listener answering in time again at ${PATHLAYER_URL}`);
  }
}

function noteUnreachable(api) {
  const wasUnreachable = reachable === false;
  clearSlow();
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

function isTimeout(err) {
  return err?.name === "TimeoutError";
}

// A forward the listener did not answer within SEND_TIMEOUT_MS: it reached the
// listener, which may still record it, but nothing confirms it did.
function noteSlowForward(api, hook) {
  if (slowSince.forward) {
    return;
  }
  slowSince.forward = true;
  log(
    api,
    "warn",
    `[pathlayer] listener slow at ${PATHLAYER_URL}: ${hook} not answered within ` +
      `${SEND_TIMEOUT_MS} ms. Until it answers in time again, events it does not ` +
      "answer may not be recorded, and a STOP they trigger may let one or more tool calls run",
  );
}

// A decision the listener did not give within DECISION_TIMEOUT_MS: the gate
// fails open, so this tool call runs unchecked.
function noteSlowGate(api, toolName) {
  if (slowSince.gate) {
    return;
  }
  slowSince.gate = true;
  log(
    api,
    "error",
    `[pathlayer] listener slow at ${PATHLAYER_URL}: no decision for ${toolName} within ` +
      `${DECISION_TIMEOUT_MS} ms, so it runs WITHOUT being checked (STOP not enforced on it). ` +
      "Until it answers in time again, every tool call it does not decide in time runs unchecked",
  );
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
    if (!isTimeout(err)) {
      noteUnreachable(api);
    }
    throw err;
  }
  noteReachable(api);
  return response;
}

async function forward(api, hook, event, ctx) {
  try {
    const response = await post(api, { hook, event, ctx }, SEND_TIMEOUT_MS);
    if (response.ok) {
      log(api, "info", `[pathlayer] forwarded ${hook}`);
    } else {
      log(api, "warn", `[pathlayer] ${hook} rejected by Pathlayer: HTTP ${response.status}`);
    }
  } catch (err) {
    if (isTimeout(err)) {
      noteSlowForward(api, hook);
    }
    logDetail(api, `[pathlayer] failed to forward ${hook}: ${err}`);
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
      return { block: true, blockReason: reason };
    }
  } catch (err) {
    // The decision may also time out while its body is read: same outcome.
    if (isTimeout(err)) {
      noteSlowGate(api, event?.toolName);
    }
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
      registerHook(api, hook);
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
  resetReachability: () => {
    reachable = undefined;
    clearSlow();
  },
};

export default plugin;
