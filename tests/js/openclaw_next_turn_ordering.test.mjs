// Probe of the next-turn note's ORDERING against a fake OpenClaw.
//
// OpenClaw does not await `agent_end`: the next turn's prompt can be built
// before the listener has answered it. So the note must be queued earlier, at a
// point OpenClaw does await: the `before_tool_call` gate answer that blocks a
// call of a stopped run. These tests drive the real plugin `register()` with
// - a fake `api` whose injection queue drains at the next prompt build, exactly
//   once and with OpenClaw's dedupe on `idempotencyKey` among PENDING entries
//   (a drained key can be enqueued again),
// - a stub listener with an injectable delay on its `agent_end` answer.
// Nothing here proves OpenClaw's real behaviour: see examples/openclaw_plugin.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { after, before, beforeEach, test } from "node:test";

const NOTE = {
  text: "Pathlayer stopped your previous run: it kept repeating the same call.",
  idempotencyKey: "pathlayer:run-1",
  ttlMs: 3_600_000,
};

// What the stub listener does, set per test.
const listener = {
  stopped: false,
  // The gate's answer carries the note (the protocol of this PR) or not.
  noteOnGate: true,
  // The note the `agent_end` answer carries, after `endDelayMs`.
  noteOnEnd: true,
  endDelayMs: 0,
};
const received = [];
const server = createServer((req, res) => {
  let body = "";
  req.on("data", (chunk) => {
    body += chunk;
  });
  req.on("end", () => {
    const payload = JSON.parse(body).payload;
    received.push(payload.hook);
    const answer = () => {
      res.setHeader("Content-Type", "application/json");
      if (payload.hook === "before_tool_call" && listener.stopped) {
        const decision = { block: true, blockReason: "Pathlayer stopped this run." };
        if (listener.noteOnGate) {
          decision.next_turn_note = NOTE;
        }
        res.end(JSON.stringify({ ok: true, decision }));
      } else if (payload.hook === "agent_end" && listener.stopped && listener.noteOnEnd) {
        res.end(JSON.stringify({ ok: true, decision: { next_turn_note: NOTE } }));
      } else {
        res.end(JSON.stringify({ ok: true }));
      }
    };
    if (payload.hook === "agent_end" && listener.endDelayMs > 0) {
      setTimeout(answer, listener.endDelayMs);
    } else {
      answer();
    }
  });
});
await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
process.env.PATHLAYER_URL = `http://127.0.0.1:${server.address().port}/ingest`;
await fetch(process.env.PATHLAYER_URL, {
  method: "POST",
  body: JSON.stringify({ payload: { hook: "warm-up" } }),
});
const { default: plugin, _internals } = await import("../../pathlayer/adapters/openclaw_plugin/index.js");

// The fake OpenClaw: hooks, the injection queue and the prompt build.
const hooks = new Map();
const logs = [];
const pending = []; // [{ sessionKey, text, idempotencyKey }]
const enqueueCalls = [];
const api = {
  on(name, handler) {
    hooks.set(name, handler);
  },
  logger: {
    info: (message) => logs.push(message),
    warn: (message) => logs.push(message),
    error: (message) => logs.push(message),
    debug: (message) => logs.push(message),
  },
  session: {
    workflow: {
      async enqueueNextTurnInjection(injection) {
        enqueueCalls.push(injection);
        const duplicate = pending.some(
          (entry) => entry.sessionKey === injection.sessionKey && entry.idempotencyKey === injection.idempotencyKey,
        );
        if (duplicate) {
          return { enqueued: false, id: injection.idempotencyKey };
        }
        pending.push({ ...injection });
        return { enqueued: true, id: injection.idempotencyKey };
      },
    },
  },
};

// OpenClaw's prompt build of a turn: drains what is pending for the session.
function buildPrompt(sessionKey) {
  const drained = pending.filter((entry) => entry.sessionKey === sessionKey);
  for (const entry of drained) {
    pending.splice(pending.indexOf(entry), 1);
  }
  return drained.map((entry) => entry.text);
}

const SESSION = "agent:main:s1";
const ctxOf = (runId) => ({ runId, sessionKey: SESSION, agentId: "main" });
const call = (runId, id) => ({ toolName: "read", toolCallId: id, runId, params: { path: "a" } });

// A run that Pathlayer stopped and whose next tool call is blocked.
async function runStoppedAndBlocked(runId) {
  hooks.get("before_agent_run")({ prompt: "go" }, ctxOf(runId));
  listener.stopped = true;
  const answer = await hooks.get("before_tool_call")(call(runId, "c1"), ctxOf(runId));
  assert.equal(answer?.block, true);
}

// OpenClaw does not await agent_end: call it and move on.
function endWithoutAwaiting(runId) {
  hooks.get("agent_end")({ success: true }, ctxOf(runId));
}

// Lets the plugin's pending continuations run once the stub answered agent_end.
async function untilEndAnswered() {
  const deadline = Date.now() + 5000;
  while (!logs.some((line) => line.includes("forwarded agent_end"))) {
    assert.ok(Date.now() < deadline, "agent_end was never answered");
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  for (let i = 0; i < 20; i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

before(() => plugin.register(api));
beforeEach(() => {
  _internals.resetNotes();
  listener.stopped = false;
  listener.noteOnGate = true;
  listener.noteOnEnd = true;
  listener.endDelayMs = 0;
  received.length = 0;
  logs.length = 0;
  pending.length = 0;
  enqueueCalls.length = 0;
});
after(() => {
  server.closeAllConnections();
  server.close();
});

test("the note is in the first prompt build after a stop, and not in the one after", async () => {
  await runStoppedAndBlocked("run-1");
  endWithoutAwaiting("run-1");
  // Run 2 starts at once: its prompt is built before the listener answered.
  hooks.get("before_agent_run")({ prompt: "again" }, ctxOf("run-2"));
  assert.deepEqual(buildPrompt(SESSION), [NOTE.text]);
  await untilEndAnswered();
  hooks.get("before_agent_run")({ prompt: "third" }, ctxOf("run-3"));
  assert.deepEqual(buildPrompt(SESSION), []);
});

test("a listener slower than the next turn's start still gets the note to the first turn", async () => {
  listener.endDelayMs = 400;
  await runStoppedAndBlocked("run-1");
  endWithoutAwaiting("run-1");
  hooks.get("before_agent_run")({ prompt: "again" }, ctxOf("run-2"));
  assert.deepEqual(buildPrompt(SESSION), [NOTE.text]);
  // The late agent_end answer carries the same note of the same run: it must
  // not be queued again once the first turn consumed it (a drained key is free
  // to be enqueued again in OpenClaw).
  await untilEndAnswered();
  assert.deepEqual(buildPrompt(SESSION), []);
  assert.equal(enqueueCalls.length, 1, JSON.stringify(enqueueCalls));
});

test("the gate enqueues with the run's idempotency key, before it answers", async () => {
  await runStoppedAndBlocked("run-1");
  assert.equal(enqueueCalls.length, 1);
  assert.equal(enqueueCalls[0].idempotencyKey, NOTE.idempotencyKey);
  assert.equal(enqueueCalls[0].sessionKey, SESSION);
  assert.equal(enqueueCalls[0].agentId, "main");
  assert.equal(enqueueCalls[0].text, NOTE.text);
});

test("several blocked calls of one run enqueue the note once", async () => {
  await runStoppedAndBlocked("run-1");
  await hooks.get("before_tool_call")(call("run-1", "c2"), ctxOf("run-1"));
  await hooks.get("before_tool_call")(call("run-1", "c3"), ctxOf("run-1"));
  assert.equal(enqueueCalls.length, 1);
  assert.deepEqual(buildPrompt(SESSION), [NOTE.text]);
  // Even after a turn drained it, further blocks of the same run add nothing.
  await hooks.get("before_tool_call")(call("run-1", "c4"), ctxOf("run-1"));
  assert.deepEqual(buildPrompt(SESSION), []);
});

test("agent_end is the fallback when the gate answer carried no note", async () => {
  listener.noteOnGate = false;
  await runStoppedAndBlocked("run-1");
  assert.equal(enqueueCalls.length, 0);
  endWithoutAwaiting("run-1");
  await untilEndAnswered();
  assert.deepEqual(buildPrompt(SESSION), [NOTE.text]);
  assert.deepEqual(buildPrompt(SESSION), []);
});

test("a gate that could not enqueue leaves the agent_end fallback free to", async () => {
  const original = api.session.workflow.enqueueNextTurnInjection;
  api.session.workflow.enqueueNextTurnInjection = async () => {
    throw new Error("session store busy");
  };
  try {
    await runStoppedAndBlocked("run-1");
  } finally {
    api.session.workflow.enqueueNextTurnInjection = original;
  }
  endWithoutAwaiting("run-1");
  await untilEndAnswered();
  assert.deepEqual(buildPrompt(SESSION), [NOTE.text]);
});

test("a run that is not stopped gets no note at all", async () => {
  hooks.get("before_agent_run")({ prompt: "go" }, ctxOf("run-9"));
  assert.equal(await hooks.get("before_tool_call")(call("run-9", "c1"), ctxOf("run-9")), undefined);
  endWithoutAwaiting("run-9");
  await untilEndAnswered();
  assert.deepEqual(buildPrompt(SESSION), []);
  assert.equal(enqueueCalls.length, 0);
});
