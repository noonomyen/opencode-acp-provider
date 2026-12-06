import { describe, expect, test } from "bun:test"
import { mapStopReason, StreamMapper } from "../src/aisdk/stream-mapper"

describe("StreamMapper", () => {
  test("maps interleaved thought and message chunks with clean block boundaries", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "agent_thought_chunk",
        content: { type: "text", text: "Thinking..." },
      }),
    ).toEqual([
      { type: "reasoning-start", id: "reasoning-0" },
      { type: "reasoning-delta", id: "reasoning-0", delta: "Thinking..." },
    ])

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "Hello " },
      }),
    ).toEqual([
      { type: "reasoning-end", id: "reasoning-0" },
      { type: "text-start", id: "text-0" },
      { type: "text-delta", id: "text-0", delta: "Hello " },
    ])

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "world" },
      }),
    ).toEqual([{ type: "text-delta", id: "text-0", delta: "world" }])

    expect(mapper.finish("end_turn")).toEqual([
      { type: "text-end", id: "text-0" },
      {
        type: "finish",
        finishReason: { unified: "stop", raw: "end_turn" },
        usage: {
          inputTokens: {
            total: undefined,
            noCache: undefined,
            cacheRead: undefined,
            cacheWrite: undefined,
          },
          outputTokens: {
            total: undefined,
            text: undefined,
            reasoning: undefined,
          },
        },
      },
    ])
  })

  test("maps tool call lifecycle with providerExecuted: true and no duplicate starts", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "call-1",
        title: "read_file",
        kind: "read",
        status: "pending",
      }),
    ).toEqual([{ type: "tool-input-start", id: "call-1", toolName: "read_file", providerExecuted: true }])

    expect(
      mapper.push({
        sessionUpdate: "tool_call_update",
        toolCallId: "call-1",
        status: "in_progress",
        rawInput: { path: "README.md" },
      }),
    ).toEqual([
      { type: "tool-input-delta", id: "call-1", delta: '{"path":"README.md"}' },
      { type: "tool-input-end", id: "call-1" },
      {
        type: "tool-call",
        toolCallId: "call-1",
        toolName: "read_file",
        input: '{"path":"README.md"}',
        providerExecuted: true,
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "tool_call_update",
        toolCallId: "call-1",
        status: "completed",
        rawOutput: { content: "# README" },
      }),
    ).toEqual([
      {
        type: "tool-result",
        toolCallId: "call-1",
        toolName: "read_file",
        result: { content: "# README" },
      },
    ])
  })

  test("marks failed tool calls with isError: true and captures usage", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "call-2",
        title: "bash",
        status: "failed",
        rawInput: { command: "false" },
        content: [{ type: "content", content: { type: "text", text: "exit code 1" } }],
      }),
    ).toEqual([
      { type: "tool-input-start", id: "call-2", toolName: "bash", providerExecuted: true },
      { type: "tool-input-delta", id: "call-2", delta: '{"command":"false"}' },
      { type: "tool-input-end", id: "call-2" },
      {
        type: "tool-call",
        toolCallId: "call-2",
        toolName: "bash",
        input: '{"command":"false"}',
        providerExecuted: true,
      },
      {
        type: "tool-result",
        toolCallId: "call-2",
        toolName: "bash",
        result: "exit code 1",
        isError: true,
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "usage_update",
        inputTokens: 100,
        cachedReadTokens: 40,
        cachedWriteTokens: 10,
        outputTokens: 30,
        thoughtTokens: 12,
      }),
    ).toEqual([])

    const finished = mapper.finish("max_tokens")
    expect(finished).toEqual([
      {
        type: "finish",
        finishReason: { unified: "length", raw: "max_tokens" },
        usage: {
          inputTokens: {
            total: 100,
            noCache: 50,
            cacheRead: 40,
            cacheWrite: 10,
          },
          outputTokens: {
            total: 30,
            text: 18,
            reasoning: 12,
          },
        },
      },
    ])
  })

  test("flush closes genuinely open text, reasoning, tool, and subagent blocks idempotently", () => {
    const textMapper = new StreamMapper({ turnPrefix: "t-flush-text" })
    textMapper.push({
      sessionUpdate: "agent_message_chunk",
      content: { type: "text", text: "partial" },
    })
    expect(textMapper.flush()).toEqual([{ type: "text-end", id: "text-0" }])
    expect(textMapper.flush()).toEqual([])
    expect(textMapper.finish("end_turn")).toEqual([])

    const toolAndSubagentMapper = new StreamMapper({ turnPrefix: "t-flush-sub" })
    toolAndSubagentMapper.push({
      sessionUpdate: "subagent_update",
      sessionId: "child-open",
      title: "worker",
      state: { state: "running" },
    })
    toolAndSubagentMapper.push({
      sessionUpdate: "tool_call",
      toolCallId: "call-3",
      title: "grep",
      status: "pending",
    })

    expect(toolAndSubagentMapper.flush()).toEqual([
      { type: "tool-input-end", id: "call-3" },
      {
        type: "tool-result",
        toolCallId: "subagent:t-flush-sub:child-open:0",
        toolName: "subagent:worker",
        result: { sessionId: "child-open", status: "interrupted" },
        isError: true,
      },
    ])
    expect(toolAndSubagentMapper.flush()).toEqual([])
    expect(toolAndSubagentMapper.finish("end_turn")).toEqual([])
  })

  test("maps ACP stop reasons to LanguageModelV3 unified reasons", () => {
    expect(mapStopReason("end_turn")).toEqual({ unified: "stop", raw: "end_turn" })
    expect(mapStopReason("max_tokens")).toEqual({ unified: "length", raw: "max_tokens" })
    expect(mapStopReason("refusal")).toEqual({ unified: "content-filter", raw: "refusal" })
    expect(mapStopReason("cancelled")).toEqual({ unified: "other", raw: "cancelled" })
    expect(mapStopReason("max_turn_requests")).toEqual({
      unified: "other",
      raw: "max_turn_requests",
    })
    expect(mapStopReason(undefined)).toEqual({ unified: "other", raw: undefined })
  })

  test("handles resource_link, embedded resource, diff/terminal tool content, used fallback, and ignores unknown or post-finish updates", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "resource_link", uri: "file:///a.ts", name: "a.ts" },
      }),
    ).toEqual([
      { type: "text-start", id: "text-0" },
      { type: "text-delta", id: "text-0", delta: "a.ts (file:///a.ts)" },
    ])

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "resource", resource: { uri: "file:///b.ts", text: "body" } },
      }),
    ).toEqual([{ type: "text-delta", id: "text-0", delta: "body" }])

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "diff-1",
        title: "edit",
        status: "completed",
        rawInput: '{"path":"a.ts"}',
        content: [
          { type: "diff", path: "a.ts", newText: "+line" },
          { type: "terminal", terminalId: "term-9" },
        ],
      }),
    ).toEqual([
      { type: "text-end", id: "text-0" },
      { type: "tool-input-start", id: "diff-1", toolName: "edit", providerExecuted: true },
      { type: "tool-input-delta", id: "diff-1", delta: '{"path":"a.ts"}' },
      { type: "tool-input-end", id: "diff-1" },
      {
        type: "tool-call",
        toolCallId: "diff-1",
        toolName: "edit",
        input: '{"path":"a.ts"}',
        providerExecuted: true,
      },
      {
        type: "tool-result",
        toolCallId: "diff-1",
        toolName: "edit",
        result: "diff: a.ts\n+line\nterminal: term-9",
      },
    ])

    expect(mapper.push({ sessionUpdate: "unknown_future_event", foo: 1 })).toEqual([])
    expect(mapper.push({ sessionUpdate: "usage_update", used: 42 })).toEqual([])

    const finishParts = mapper.finish("end_turn")
    expect(finishParts).toEqual([
      {
        type: "finish",
        finishReason: { unified: "stop", raw: "end_turn" },
        usage: {
          inputTokens: {
            total: 42,
            noCache: 42,
            cacheRead: undefined,
            cacheWrite: undefined,
          },
          outputTokens: {
            total: undefined,
            text: undefined,
            reasoning: undefined,
          },
        },
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "ignored" },
      }),
    ).toEqual([])
  })

  test("defers tool-call finalization when in_progress has empty {} rawInput and formats diff.oldText", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "late-1",
        title: "write_file",
        status: "in_progress",
        rawInput: {},
      }),
    ).toEqual([{ type: "tool-input-start", id: "late-1", toolName: "write_file", providerExecuted: true }])

    expect(
      mapper.push({
        sessionUpdate: "tool_call_update",
        toolCallId: "late-1",
        status: "in_progress",
        rawInput: { path: "note.txt", content: "hi" },
      }),
    ).toEqual([
      { type: "tool-input-delta", id: "late-1", delta: '{"path":"note.txt","content":"hi"}' },
      { type: "tool-input-end", id: "late-1" },
      {
        type: "tool-call",
        toolCallId: "late-1",
        toolName: "write_file",
        input: '{"path":"note.txt","content":"hi"}',
        providerExecuted: true,
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "late-2",
        title: "patch_file",
        status: "pending",
        rawInput: {},
      }),
    ).toEqual([{ type: "tool-input-start", id: "late-2", toolName: "patch_file", providerExecuted: true }])

    expect(
      mapper.push({
        sessionUpdate: "tool_call_update",
        toolCallId: "late-2",
        status: "completed",
        rawInput: { path: "a.ts" },
        content: [{ type: "diff", path: "a.ts", oldText: "before", newText: "after" }],
      }),
    ).toEqual([
      { type: "tool-input-delta", id: "late-2", delta: '{"path":"a.ts"}' },
      { type: "tool-input-end", id: "late-2" },
      {
        type: "tool-call",
        toolCallId: "late-2",
        toolName: "patch_file",
        input: '{"path":"a.ts"}',
        providerExecuted: true,
      },
      {
        type: "tool-result",
        toolCallId: "late-2",
        toolName: "patch_file",
        result: "diff: a.ts\nold:\nbefore\nnew:\nafter",
      },
    ])
  })

  test("preserves usage_update size as contextSize and merges incremental and null usage fields", () => {
    const mapper = new StreamMapper()

    expect(
      mapper.push({
        sessionUpdate: "usage_update",
        inputTokens: 1500,
        outputTokens: 200,
        cachedReadTokens: 300,
        cachedWriteTokens: 50,
        thoughtTokens: 40,
        totalTokens: 1700,
        size: 131_072,
      }),
    ).toEqual([])
    expect(
      mapper.push({
        sessionUpdate: "usage_update",
        used: 2000,
        size: 131_072,
        outputTokens: null,
        cachedReadTokens: null,
      }),
    ).toEqual([])
    expect(
      mapper.push({
        sessionUpdate: "usage_update",
        used: 2200,
        size: 0,
      }),
    ).toEqual([])

    expect(mapper.observedContextSize).toBe(131_072)
    expect(mapper.latestUsageSnapshot).toEqual({
      inputTokens: 2200,
      outputTokens: 200,
      cachedReadTokens: 300,
      cachedWriteTokens: 50,
      thoughtTokens: 40,
      totalTokens: 1700,
      contextSize: 131_072,
    })

    const finished = mapper.finish("end_turn", { inputTokens: 2080, outputTokens: 120 })
    expect(finished).toEqual([
      {
        type: "finish",
        finishReason: { unified: "stop", raw: "end_turn" },
        usage: {
          inputTokens: {
            total: 2080,
            noCache: 2080,
            cacheRead: undefined,
            cacheWrite: undefined,
          },
          outputTokens: {
            total: 120,
            text: 120,
            reasoning: undefined,
          },
        },
      },
    ])
  })

  test("maps subagent lifecycle, scoped child tools, session references, session messages, and isolates child text", () => {
    const mapper = new StreamMapper({ turnPrefix: "t1" })

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "Starting search. " },
      }),
    ).toEqual([
      { type: "text-start", id: "text-0" },
      { type: "text-delta", id: "text-0", delta: "Starting search. " },
    ])

    const subagentStartParts = mapper.push({
      sessionUpdate: "subagent_update",
      sessionId: "child-1",
      title: "researcher",
      description: "Inspect repository files",
      state: { state: "running" },
    })
    expect(subagentStartParts).toEqual([
      { type: "text-end", id: "text-0" },
      {
        type: "tool-input-start",
        id: "subagent:t1:child-1:0",
        toolName: "subagent:researcher",
        providerExecuted: true,
      },
      {
        type: "tool-input-delta",
        id: "subagent:t1:child-1:0",
        delta: '{"sessionId":"child-1","title":"researcher","description":"Inspect repository files"}',
      },
      { type: "tool-input-end", id: "subagent:t1:child-1:0" },
      {
        type: "tool-call",
        toolCallId: "subagent:t1:child-1:0",
        toolName: "subagent:researcher",
        input: '{"sessionId":"child-1","title":"researcher","description":"Inspect repository files"}',
        providerExecuted: true,
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "tool_call",
        toolCallId: "shared-id",
        title: "delegate",
        status: "completed",
        rawInput: { target: "child-1" },
        content: [{ type: "session", sessionId: "child-1" }],
        _meta: { child_session_id: "child-1" },
      }),
    ).toEqual([
      { type: "tool-input-start", id: "shared-id", toolName: "delegate", providerExecuted: true },
      { type: "tool-input-delta", id: "shared-id", delta: '{"target":"child-1"}' },
      { type: "tool-input-end", id: "shared-id" },
      {
        type: "tool-call",
        toolCallId: "shared-id",
        toolName: "delegate",
        input: '{"target":"child-1"}',
        providerExecuted: true,
      },
      {
        type: "tool-result",
        toolCallId: "shared-id",
        toolName: "delegate",
        result: "subagent: child-1",
      },
    ])

    expect(
      mapper.push(
        {
          sessionUpdate: "tool_call",
          toolCallId: "shared-id",
          title: "read_file",
          status: "completed",
          rawInput: { path: "src/index.ts" },
          rawOutput: "file-body",
        },
        "child-1",
      ),
    ).toEqual([
      {
        type: "tool-input-start",
        id: "child-1:shared-id",
        toolName: "[researcher] read_file",
        providerExecuted: true,
      },
      { type: "tool-input-delta", id: "child-1:shared-id", delta: '{"path":"src/index.ts"}' },
      { type: "tool-input-end", id: "child-1:shared-id" },
      {
        type: "tool-call",
        toolCallId: "child-1:shared-id",
        toolName: "[researcher] read_file",
        input: '{"path":"src/index.ts"}',
        providerExecuted: true,
      },
      {
        type: "tool-result",
        toolCallId: "child-1:shared-id",
        toolName: "[researcher] read_file",
        result: "file-body",
      },
    ])

    expect(
      mapper.push(
        {
          sessionUpdate: "agent_thought_chunk",
          content: { type: "text", text: "child internal thought" },
        },
        "child-1",
      ),
    ).toEqual([])
    expect(
      mapper.push(
        {
          sessionUpdate: "agent_message_chunk",
          content: { type: "text", text: "Found 2 matches." },
        },
        "child-1",
      ),
    ).toEqual([])
    expect(
      mapper.push(
        {
          sessionUpdate: "usage_update",
          used: 999,
          size: 8192,
        },
        "child-1",
      ),
    ).toEqual([])
    expect(mapper.observedContextSize).toBeUndefined()

    expect(
      mapper.push({
        sessionUpdate: "session_message",
        messageId: "msg-1",
        senderSessionId: "child-1",
        recipientSessionId: "parent-1",
        content: [{ type: "text", text: "Summary from child" }],
      }),
    ).toEqual([
      { type: "reasoning-start", id: "reasoning-0" },
      { type: "reasoning-delta", id: "reasoning-0", delta: "[researcher -> parent-1] Summary from child\n" },
    ])

    expect(
      mapper.push({
        sessionUpdate: "subagent_update",
        sessionId: "child-1",
        state: { state: "idle", stopReason: "end_turn" },
      }),
    ).toEqual([
      { type: "reasoning-end", id: "reasoning-0" },
      {
        type: "tool-result",
        toolCallId: "subagent:t1:child-1:0",
        toolName: "subagent:researcher",
        result: "Summary from child",
      },
    ])

    expect(
      mapper.push({
        sessionUpdate: "agent_message_chunk",
        content: { type: "text", text: "Done." },
      }),
    ).toEqual([
      { type: "text-start", id: "text-1" },
      { type: "text-delta", id: "text-1", delta: "Done." },
    ])
  })

  test("closes dangling subagent tool-call on finish and preserves resolved metadata across turns", () => {
    const turn1 = new StreamMapper({ turnPrefix: "turn-a" })
    turn1.push({
      sessionUpdate: "subagent_update",
      sessionId: "child-reuse",
      title: "Planner",
      description: "Plan edits",
      state: { state: "running" },
    })
    const finishParts = turn1.finish("cancelled")
    expect(finishParts).toEqual([
      {
        type: "tool-result",
        toolCallId: "subagent:turn-a:child-reuse:0",
        toolName: "subagent:Planner",
        result: { sessionId: "child-reuse", status: "cancelled", stopReason: "cancelled" },
        isError: true,
      },
      {
        type: "finish",
        finishReason: { unified: "other", raw: "cancelled" },
        usage: {
          inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: undefined, text: undefined, reasoning: undefined },
        },
      },
    ])

    const turn2 = new StreamMapper({
      turnPrefix: "turn-b",
      resolveSubagentMetadata: (id) =>
        id === "child-reuse" ? { title: "Planner", description: "Plan edits" } : undefined,
    })
    const turn2Parts = turn2.push({
      sessionUpdate: "subagent_update",
      sessionId: "child-reuse",
      state: { state: "running" },
    })
    expect(turn2Parts).toContainEqual({
      type: "tool-call",
      toolCallId: "subagent:turn-b:child-reuse:0",
      toolName: "subagent:Planner",
      input: '{"sessionId":"child-reuse","title":"Planner","description":"Plan edits"}',
      providerExecuted: true,
    })
    const turn2Finish = turn2.finish("end_turn")
    expect(turn2Finish[0]).toEqual({
      type: "tool-result",
      toolCallId: "subagent:turn-b:child-reuse:0",
      toolName: "subagent:Planner",
      result: { sessionId: "child-reuse", status: "end_turn", stopReason: "end_turn" },
    })
  })

  test("clamps multi-step cumulative PromptResponse.usage to usage_update.used and handles cache-exclusive agents", () => {
    const multiStep = new StreamMapper({ turnPrefix: "usage-clamp" })
    multiStep.push({ sessionUpdate: "usage_update", used: 0, size: 600_000 })
    multiStep.push({ sessionUpdate: "usage_update", used: 13_120, size: 600_000 })
    multiStep.push({ sessionUpdate: "usage_update", used: 14_066, size: 600_000 })
    const multiFinish = multiStep.finish("end_turn", {
      inputTokens: 40_682,
      cachedReadTokens: 39_552,
      outputTokens: 301,
      totalTokens: 40_983,
    })
    const finishPart = multiFinish[0]
    expect(finishPart?.type).toBe("finish")
    if (finishPart?.type === "finish") {
      const inputTotal = finishPart.usage.inputTokens.total ?? 0
      const outputTotal = finishPart.usage.outputTokens.total ?? 0
      expect(inputTotal + outputTotal).toBe(14_066)
      expect(finishPart.usage.inputTokens.noCache).toBe(inputTotal - (finishPart.usage.inputTokens.cacheRead ?? 0))
      expect((finishPart.usage.inputTokens.cacheRead ?? 0) > 13_000).toBe(true)
    }

    const cacheExclusive = new StreamMapper({ turnPrefix: "usage-excl" })
    cacheExclusive.push({ sessionUpdate: "usage_update", used: 6_496, size: 200_000 })
    const exclFinish = cacheExclusive.finish("end_turn", {
      inputTokens: 3_549,
      cachedReadTokens: 2_944,
      outputTokens: 3,
      totalTokens: 6_496,
    })
    expect(exclFinish[0]).toEqual({
      type: "finish",
      finishReason: { unified: "stop", raw: "end_turn" },
      usage: {
        inputTokens: {
          total: 6_493,
          noCache: 3_549,
          cacheRead: 2_944,
          cacheWrite: undefined,
        },
        outputTokens: {
          total: 3,
          text: 3,
          reasoning: undefined,
        },
      },
    })
  })

  test("defers empty/null rawInput, emits fallback tool-results, scopes toolCallIds, and scales high multi-step output usage", () => {
    const mapper = new StreamMapper({ turnPrefix: "turn-9", scopeToolCallIds: true })

    const deferredParts = mapper.push({
      sessionUpdate: "tool_call",
      toolCallId: "call_1",
      title: "edit",
      status: "in_progress",
      rawInput: null,
    })
    expect(deferredParts).toEqual([
      { type: "tool-input-start", id: "turn-9:call_1", toolName: "edit", providerExecuted: true },
    ])

    const emptyStrParts = mapper.push({
      sessionUpdate: "tool_call_update",
      toolCallId: "call_1",
      rawInput: "",
    })
    expect(emptyStrParts).toEqual([])

    const readyParts = mapper.push({
      sessionUpdate: "tool_call_update",
      toolCallId: "call_1",
      rawInput: { path: "a.ts" },
    })
    expect(readyParts.some((p) => p.type === "tool-call" && p.toolCallId === "turn-9:call_1")).toBe(true)

    const finishParts = mapper.finish("cancelled")
    expect(finishParts).toEqual([
      {
        type: "tool-result",
        toolCallId: "turn-9:call_1",
        toolName: "edit",
        result: { status: "cancelled" },
        isError: true,
      },
      {
        type: "finish",
        finishReason: { unified: "other", raw: "cancelled" },
        usage: {
          inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: undefined, text: undefined, reasoning: undefined },
        },
      },
    ])

    const flushMapper = new StreamMapper({ turnPrefix: "turn-10", scopeToolCallIds: true })
    flushMapper.push({
      sessionUpdate: "tool_call",
      toolCallId: "call_1",
      title: "grep",
      status: "in_progress",
      rawInput: { pattern: "x" },
    })
    expect(flushMapper.flush()).toEqual([
      {
        type: "tool-result",
        toolCallId: "turn-10:call_1",
        toolName: "grep",
        result: { status: "interrupted" },
        isError: true,
      },
    ])

    const usageMapper = new StreamMapper()
    usageMapper.push({ sessionUpdate: "usage_update", used: 10_000, size: 200_000 })
    const usageFinish = usageMapper.finish("end_turn", {
      inputTokens: 40_000,
      cachedReadTokens: 20_000,
      outputTokens: 20_000,
    })
    const last = usageFinish[0]
    expect(last?.type).toBe("finish")
    if (last?.type === "finish") {
      expect((last.usage.inputTokens.total ?? 0) > 0).toBe(true)
      expect((last.usage.inputTokens.total ?? 0) + (last.usage.outputTokens.total ?? 0)).toBe(10_000)
    }

    const exclNoTotalMapper = new StreamMapper()
    exclNoTotalMapper.push({ sessionUpdate: "usage_update", used: 10_000, size: 200_000 })
    const exclFinish = exclNoTotalMapper.finish("end_turn", {
      inputTokens: 6_000,
      cachedReadTokens: 3_500,
      outputTokens: 500,
    })
    const exclPart = exclFinish[0]
    expect(exclPart?.type).toBe("finish")
    if (exclPart?.type === "finish") {
      expect(exclPart.usage.inputTokens.total).toBe(9_500)
      expect(exclPart.usage.inputTokens.noCache).toBe(6_000)
      expect(exclPart.usage.inputTokens.cacheRead).toBe(3_500)
    }

    const overrideMapper = new StreamMapper({ turnPrefix: "turn-11", scopeToolCallIds: true })
    overrideMapper.push({
      sessionUpdate: "tool_call",
      toolCallId: "call_override",
      title: "bash",
      status: "in_progress",
      rawInput: { command: "sleep 10" },
    })
    const overrideParts = overrideMapper.finish("cancelled", undefined, { unified: "stop", raw: "cancelled" })
    expect(overrideParts).toEqual([
      {
        type: "tool-result",
        toolCallId: "turn-11:call_override",
        toolName: "bash",
        result: { status: "cancelled" },
        isError: true,
      },
      {
        type: "finish",
        finishReason: { unified: "stop", raw: "cancelled" },
        usage: {
          inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: undefined, text: undefined, reasoning: undefined },
        },
      },
    ])
  })
})
