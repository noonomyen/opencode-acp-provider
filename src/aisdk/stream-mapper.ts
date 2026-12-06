import type {
  JSONObject,
  JSONValue,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
} from "@ai-sdk/provider"
import { Schema } from "effect"

const TextContentSchema = Schema.Struct({
  type: Schema.Literal("text"),
  text: Schema.String,
})

const ResourceLinkContentSchema = Schema.Struct({
  type: Schema.Literal("resource_link"),
  uri: Schema.String,
  name: Schema.optional(Schema.String),
})

const EmbeddedResourceTextSchema = Schema.Struct({
  type: Schema.Literal("resource"),
  resource: Schema.Struct({
    uri: Schema.optional(Schema.String),
    text: Schema.optional(Schema.String),
  }),
})

const OtherContentSchema = Schema.Struct({
  type: Schema.String,
})

const ContentBlockSchema = Schema.Union([
  TextContentSchema,
  ResourceLinkContentSchema,
  EmbeddedResourceTextSchema,
  OtherContentSchema,
])

const ToolCallContentItemSchema = Schema.Union([
  Schema.Struct({
    type: Schema.Literal("content"),
    content: ContentBlockSchema,
  }),
  Schema.Struct({
    type: Schema.Literal("diff"),
    path: Schema.String,
    newText: Schema.optional(Schema.String),
    oldText: Schema.optional(Schema.NullOr(Schema.String)),
  }),
  Schema.Struct({
    type: Schema.Literal("terminal"),
    terminalId: Schema.String,
  }),
  Schema.Struct({
    type: Schema.Literal("session"),
    sessionId: Schema.String,
  }),
  Schema.Struct({
    type: Schema.String,
  }),
])

const AgentMessageChunkSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("agent_message_chunk"),
  content: ContentBlockSchema,
})

const AgentThoughtChunkSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("agent_thought_chunk"),
  content: ContentBlockSchema,
})

const ToolCallStatusSchema = Schema.Literals(["pending", "in_progress", "completed", "failed"])

const ToolCallUpdateEventSchema = Schema.Struct({
  sessionUpdate: Schema.Union([Schema.Literal("tool_call"), Schema.Literal("tool_call_update")]),
  toolCallId: Schema.String,
  title: Schema.optional(Schema.NullOr(Schema.String)),
  kind: Schema.optional(Schema.NullOr(Schema.String)),
  status: Schema.optional(Schema.NullOr(ToolCallStatusSchema)),
  content: Schema.optional(Schema.NullOr(Schema.Array(ToolCallContentItemSchema))),
  rawInput: Schema.optional(Schema.Unknown),
  rawOutput: Schema.optional(Schema.Unknown),
  _meta: Schema.optional(Schema.NullOr(Schema.Record(Schema.String, Schema.Unknown))),
})

const UsageUpdateSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("usage_update"),
  used: Schema.optional(Schema.NullOr(Schema.Number)),
  size: Schema.optional(Schema.NullOr(Schema.Number)),
  inputTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  outputTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  cachedReadTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  cachedWriteTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  thoughtTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  totalTokens: Schema.optional(Schema.NullOr(Schema.Number)),
})

const SubagentStateSchema = Schema.Struct({
  state: Schema.String,
  stopReason: Schema.optional(Schema.NullOr(Schema.String)),
  error: Schema.optional(
    Schema.NullOr(
      Schema.Struct({
        message: Schema.optional(Schema.String),
      }),
    ),
  ),
})

const SubagentUpdateEventSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("subagent_update"),
  sessionId: Schema.String,
  title: Schema.optional(Schema.NullOr(Schema.String)),
  description: Schema.optional(Schema.NullOr(Schema.String)),
  state: Schema.optional(Schema.NullOr(SubagentStateSchema)),
  cwd: Schema.optional(Schema.NullOr(Schema.String)),
  _meta: Schema.optional(Schema.NullOr(Schema.Record(Schema.String, Schema.Unknown))),
})

const SessionMessageEventSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("session_message"),
  messageId: Schema.String,
  senderSessionId: Schema.optional(Schema.NullOr(Schema.String)),
  recipientSessionId: Schema.optional(Schema.NullOr(Schema.String)),
  content: Schema.optional(Schema.NullOr(Schema.Array(ContentBlockSchema))),
})

const SessionMessageChunkEventSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("session_message_chunk"),
  messageId: Schema.String,
  content: ContentBlockSchema,
})

const OtherUpdateSchema = Schema.Struct({
  sessionUpdate: Schema.String,
})

const SessionUpdateSchema = Schema.Union([
  AgentMessageChunkSchema,
  AgentThoughtChunkSchema,
  ToolCallUpdateEventSchema,
  UsageUpdateSchema,
  SubagentUpdateEventSchema,
  SessionMessageEventSchema,
  SessionMessageChunkEventSchema,
  OtherUpdateSchema,
])

const decodeSessionUpdate = Schema.decodeUnknownOption(SessionUpdateSchema)

export type UsageSnapshot = {
  readonly inputTokens?: number
  readonly outputTokens?: number
  readonly cachedReadTokens?: number
  readonly cachedWriteTokens?: number
  readonly thoughtTokens?: number
  readonly totalTokens?: number
  readonly contextSize?: number
}

export type SubagentDisplayMetadata = {
  readonly title?: string
  readonly description?: string
}

export type StreamMapperOptions = {
  readonly turnPrefix?: string
  readonly scopeToolCallIds?: boolean
  readonly resolveSubagentMetadata?: (sessionId: string) => SubagentDisplayMetadata | undefined
}

type ToolCallState = {
  readonly toolCallId: string
  toolName: string
  startedInput: boolean
  emittedInputDelta: boolean
  endedInput: boolean
  emittedCall: boolean
  emittedResult: boolean
  rawInput: unknown
  rawOutput: unknown
  contentText: string | undefined
  status: "pending" | "in_progress" | "completed" | "failed" | undefined
}

type SubagentTracker = {
  readonly sessionId: string
  title: string | undefined
  description: string | undefined
  stateKind: string | undefined
  stopReason: string | undefined
  errorMessage: string | undefined
  runSeq: number
  activeToolName: string | undefined
  emittedStart: boolean
  emittedCall: boolean
  emittedResult: boolean
  latestMessage: string
}

type SessionMessageState = {
  senderSessionId: string | undefined
  recipientSessionId: string | undefined
  pendingChunks: string[]
  emittedHeader: boolean
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value)
}

function hasRealRawInput(rawInput: unknown): boolean {
  if (rawInput === undefined || rawInput === null) return false
  if (typeof rawInput === "string") {
    return rawInput.trim().length > 0
  }
  if (Array.isArray(rawInput)) {
    return rawInput.length > 0
  }
  if (isPlainRecord(rawInput)) {
    return Object.keys(rawInput).length > 0
  }
  return true
}

function toJsonValueOrNull(value: unknown): JSONValue {
  if (value === null || value === undefined) return null
  if (typeof value === "string" || typeof value === "boolean") return value
  if (typeof value === "number") return Number.isFinite(value) ? value : String(value)
  if (Array.isArray(value)) {
    return value.map((item) => toJsonValueOrNull(item))
  }
  if (isPlainRecord(value)) {
    const out: JSONObject = {}
    for (const [key, entry] of Object.entries(value)) {
      if (entry !== undefined) {
        out[key] = toJsonValueOrNull(entry)
      }
    }
    return out
  }
  return String(value)
}

function toNonNullJsonValue(value: unknown, fallback: string): NonNullable<JSONValue> {
  const converted = toJsonValueOrNull(value)
  return converted === null ? fallback : converted
}

function serializeToolInput(rawInput: unknown): string {
  if (rawInput === undefined || rawInput === null) return "{}"
  if (typeof rawInput === "string") {
    if (rawInput.trim().length === 0) return "{}"
    try {
      JSON.parse(rawInput)
      return rawInput
    } catch {
      return JSON.stringify({ input: rawInput })
    }
  }
  return JSON.stringify(rawInput) ?? "{}"
}

function extractTextFromContent(content: typeof ContentBlockSchema.Type): string {
  if (content.type === "text" && "text" in content) {
    return content.text
  }
  if (content.type === "resource_link" && "uri" in content) {
    return content.name ? `${content.name} (${content.uri})` : content.uri
  }
  if (content.type === "resource" && "resource" in content) {
    return content.resource.text ?? content.resource.uri ?? ""
  }
  return ""
}

function extractToolContentText(
  items: ReadonlyArray<typeof ToolCallContentItemSchema.Type> | null | undefined,
): string | undefined {
  if (!items || items.length === 0) return undefined
  const chunks: string[] = []
  for (const item of items) {
    if (item.type === "content" && "content" in item) {
      const text = extractTextFromContent(item.content)
      if (text.length > 0) chunks.push(text)
    } else if (item.type === "diff" && "path" in item) {
      const sections = [`diff: ${item.path}`]
      if (item.oldText != null) {
        sections.push(`old:\n${item.oldText}`)
        if (item.newText !== undefined) {
          sections.push(`new:\n${item.newText}`)
        }
      } else if (item.newText) {
        sections.push(item.newText)
      }
      chunks.push(sections.join("\n"))
    } else if (item.type === "terminal" && "terminalId" in item) {
      chunks.push(`terminal: ${item.terminalId}`)
    } else if (item.type === "session" && "sessionId" in item) {
      chunks.push(`subagent: ${item.sessionId}`)
    }
  }
  return chunks.length > 0 ? chunks.join("\n") : undefined
}

function extractMetaChildSessionId(meta: Readonly<Record<string, unknown>> | null | undefined): string | undefined {
  if (!meta || !("child_session_id" in meta)) return undefined
  const raw = meta.child_session_id
  return typeof raw === "string" && raw.length > 0 ? raw : undefined
}

function isActiveSubagentState(stateKind: string | undefined): boolean {
  return (
    stateKind === undefined ||
    stateKind === "running" ||
    stateKind === "working" ||
    stateKind === "busy" ||
    stateKind === "requires_action"
  )
}

function isTerminalSubagentState(stateKind: string | undefined): boolean {
  return stateKind === "idle" || stateKind === "completed" || stateKind === "failed" || stateKind === "cancelled"
}

function isErroredSubagentOutcome(stateKind: string | undefined, stopReason: string | undefined): boolean {
  return stateKind === "failed" || stopReason === "error" || stopReason === "refusal"
}

export function mapStopReason(stopReason: string | undefined): LanguageModelV3FinishReason {
  switch (stopReason) {
    case "end_turn":
      return { unified: "stop", raw: stopReason }
    case "max_tokens":
      return { unified: "length", raw: stopReason }
    case "refusal":
      return { unified: "content-filter", raw: stopReason }
    case "cancelled":
    case "max_turn_requests":
      return { unified: "other", raw: stopReason }
    default:
      return { unified: "other", raw: stopReason }
  }
}

function scalePortion(value: number | undefined, targetTotal: number, originalTotal: number): number | undefined {
  if (value === undefined) return undefined
  if (originalTotal <= 0 || targetTotal <= 0) return 0
  return Math.min(targetTotal, Math.round((value * targetTotal) / originalTotal))
}

function toLanguageModelUsage(snapshot: UsageSnapshot | undefined, contextUsed?: number): LanguageModelV3Usage {
  const rawInput = snapshot?.inputTokens
  const rawCacheRead = snapshot?.cachedReadTokens
  const rawCacheWrite = snapshot?.cachedWriteTokens
  const rawReasoning = snapshot?.thoughtTokens
  const rawOutput = snapshot?.outputTokens
  const totalTokens = snapshot?.totalTokens
  const extraCache = (rawCacheRead ?? 0) + (rawCacheWrite ?? 0)

  let inputTotal = rawInput
  let noCache = rawInput !== undefined ? Math.max(0, rawInput - extraCache) : undefined
  let cacheRead = rawCacheRead
  let cacheWrite = rawCacheWrite
  let outputTotal = rawOutput
  let reasoning = rawReasoning
  let text = outputTotal !== undefined ? Math.max(0, outputTotal - (reasoning ?? 0)) : undefined

  if (rawInput !== undefined && extraCache > 0) {
    const outputSum = outputTotal ?? 0
    const exclusiveTotal = rawInput + extraCache + outputSum
    const inclusiveTotal = rawInput + outputSum
    const referenceTotal =
      totalTokens !== undefined ? totalTokens : contextUsed !== undefined && contextUsed > 0 ? contextUsed : undefined
    const isExclusive =
      referenceTotal !== undefined
        ? Math.abs(exclusiveTotal - referenceTotal) < Math.abs(inclusiveTotal - referenceTotal)
        : rawInput < extraCache
    if (isExclusive) {
      inputTotal = rawInput + extraCache
      noCache = rawInput
    }
  }

  const reportedTotal = (inputTotal ?? 0) + (outputTotal ?? 0)
  if (contextUsed !== undefined && contextUsed > 0 && reportedTotal > contextUsed) {
    const cappedOutput = outputTotal !== undefined ? scalePortion(outputTotal, contextUsed, reportedTotal) : undefined
    const targetInput = Math.max(0, contextUsed - (cappedOutput ?? 0))
    const originalInput = inputTotal ?? 0

    const scaledCacheRead = scalePortion(cacheRead, targetInput, originalInput)
    const remainingAfterRead = Math.max(0, targetInput - (scaledCacheRead ?? 0))
    const scaledCacheWrite =
      cacheWrite !== undefined
        ? Math.min(remainingAfterRead, scalePortion(cacheWrite, targetInput, originalInput) ?? 0)
        : undefined

    inputTotal = targetInput
    cacheRead = scaledCacheRead
    cacheWrite = scaledCacheWrite
    noCache = Math.max(0, targetInput - (scaledCacheRead ?? 0) - (scaledCacheWrite ?? 0))

    if (cappedOutput !== undefined) {
      outputTotal = cappedOutput
      reasoning = reasoning !== undefined ? Math.min(reasoning, cappedOutput) : undefined
      text = Math.max(0, cappedOutput - (reasoning ?? 0))
    }
  }

  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  }
}

export class StreamMapper {
  private readonly turnPrefix: string
  private readonly scopeToolCallIds: boolean
  private readonly resolveSubagentMetadata: ((sessionId: string) => SubagentDisplayMetadata | undefined) | undefined
  private openTextId: string | undefined
  private openReasoningId: string | undefined
  private textSeq = 0
  private reasoningSeq = 0
  private readonly toolCalls = new Map<string, ToolCallState>()
  private readonly subagents = new Map<string, SubagentTracker>()
  private readonly sessionMessages = new Map<string, SessionMessageState>()
  private latestUsage: UsageSnapshot | undefined
  private lastContextSize: number | undefined
  private lastContextUsed: number | undefined
  private finished = false

  constructor(options?: StreamMapperOptions) {
    this.turnPrefix = options?.turnPrefix ?? crypto.randomUUID().slice(0, 8)
    this.scopeToolCallIds = options?.scopeToolCallIds ?? false
    this.resolveSubagentMetadata = options?.resolveSubagentMetadata
  }

  get observedContextSize(): number | undefined {
    return this.lastContextSize
  }

  get latestUsageSnapshot(): UsageSnapshot | undefined {
    return this.latestUsage
  }

  push(rawUpdate: unknown, sourceSessionId?: string): LanguageModelV3StreamPart[] {
    if (this.finished) return []
    const decoded = decodeSessionUpdate(rawUpdate)
    if (decoded._tag === "None") return []

    const update = decoded.value
    const parts: LanguageModelV3StreamPart[] = []

    if (update.sessionUpdate === "subagent_update" && "sessionId" in update) {
      this.closeOpenText(parts)
      this.closeOpenReasoning(parts)
      this.applySubagentUpdate(update, parts)
      return parts
    }

    if (update.sessionUpdate === "session_message" && "messageId" in update) {
      this.applySessionMessage(update, sourceSessionId, parts)
      return parts
    }

    if (update.sessionUpdate === "session_message_chunk" && "messageId" in update && "content" in update) {
      this.applySessionMessageChunk(update, sourceSessionId, parts)
      return parts
    }

    if (sourceSessionId !== undefined) {
      if (update.sessionUpdate === "agent_message_chunk" && "content" in update) {
        const text = extractTextFromContent(update.content)
        if (text.length > 0) {
          const tracker = this.ensureSubagentTracker(sourceSessionId)
          tracker.latestMessage += text
        }
        return parts
      }

      if (
        (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") &&
        "toolCallId" in update
      ) {
        this.closeOpenText(parts)
        this.closeOpenReasoning(parts)
        const tracker = this.ensureSubagentTracker(sourceSessionId)
        const scopedId = `${sourceSessionId}:${update.toolCallId}`
        const subagentLabel = tracker.title ?? sourceSessionId
        const rawCandidate = update.title ?? update.kind ?? undefined
        const resolvedName = rawCandidate && rawCandidate.trim().length > 0 ? rawCandidate : "acp_tool"
        this.applyToolUpdate(update, parts, scopedId, `[${subagentLabel}] ${resolvedName}`)
        return parts
      }

      return parts
    }

    if (update.sessionUpdate === "agent_message_chunk" && "content" in update) {
      const text = extractTextFromContent(update.content)
      if (text.length === 0) return parts
      this.closeOpenReasoning(parts)
      if (this.openTextId === undefined) {
        this.openTextId = `text-${this.textSeq++}`
        parts.push({ type: "text-start", id: this.openTextId })
      }
      parts.push({ type: "text-delta", id: this.openTextId, delta: text })
      return parts
    }

    if (update.sessionUpdate === "agent_thought_chunk" && "content" in update) {
      const text = extractTextFromContent(update.content)
      if (text.length === 0) return parts
      this.closeOpenText(parts)
      if (this.openReasoningId === undefined) {
        this.openReasoningId = `reasoning-${this.reasoningSeq++}`
        parts.push({ type: "reasoning-start", id: this.openReasoningId })
      }
      parts.push({ type: "reasoning-delta", id: this.openReasoningId, delta: text })
      return parts
    }

    if (
      (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") &&
      "toolCallId" in update
    ) {
      this.closeOpenText(parts)
      this.closeOpenReasoning(parts)
      const scopedToolId = this.scopeToolCallIds ? `${this.turnPrefix}:${update.toolCallId}` : update.toolCallId
      this.applyToolUpdate(update, parts, scopedToolId, undefined)
      return parts
    }

    if (update.sessionUpdate === "usage_update") {
      const rawSize = "size" in update ? (update.size ?? undefined) : undefined
      const validSize = typeof rawSize === "number" && Number.isFinite(rawSize) && rawSize > 0 ? rawSize : undefined
      if (validSize !== undefined && validSize !== this.lastContextSize) {
        this.lastContextSize = validSize
      }
      const rawUsed = "used" in update ? (update.used ?? undefined) : undefined
      const validUsed = typeof rawUsed === "number" && Number.isFinite(rawUsed) && rawUsed > 0 ? rawUsed : undefined
      if (validUsed !== undefined) {
        this.lastContextUsed = validUsed
      }
      const prev = this.latestUsage
      const contextSize = validSize ?? prev?.contextSize
      const nextInputTokens =
        ("inputTokens" in update ? (update.inputTokens ?? undefined) : undefined) ??
        ("used" in update ? (update.used ?? undefined) : undefined) ??
        prev?.inputTokens
      const nextOutputTokens =
        ("outputTokens" in update ? (update.outputTokens ?? undefined) : undefined) ?? prev?.outputTokens
      const nextCachedReadTokens =
        ("cachedReadTokens" in update ? (update.cachedReadTokens ?? undefined) : undefined) ?? prev?.cachedReadTokens
      const nextCachedWriteTokens =
        ("cachedWriteTokens" in update ? (update.cachedWriteTokens ?? undefined) : undefined) ?? prev?.cachedWriteTokens
      const nextThoughtTokens =
        ("thoughtTokens" in update ? (update.thoughtTokens ?? undefined) : undefined) ?? prev?.thoughtTokens
      const nextTotalTokens =
        ("totalTokens" in update ? (update.totalTokens ?? undefined) : undefined) ?? prev?.totalTokens
      this.latestUsage = {
        inputTokens: nextInputTokens,
        outputTokens: nextOutputTokens,
        cachedReadTokens: nextCachedReadTokens,
        cachedWriteTokens: nextCachedWriteTokens,
        thoughtTokens: nextThoughtTokens,
        totalTokens: nextTotalTokens,
        ...(contextSize !== undefined ? { contextSize } : {}),
      }
      return parts
    }

    return parts
  }

  finish(
    stopReason: string | undefined,
    usageOverride?: UsageSnapshot,
    finishReasonOverride?: LanguageModelV3FinishReason,
  ): LanguageModelV3StreamPart[] {
    if (this.finished) return []
    this.finished = true

    const parts: LanguageModelV3StreamPart[] = []
    this.closeOpenText(parts)
    this.closeOpenReasoning(parts)

    for (const state of this.toolCalls.values()) {
      if (state.startedInput && !state.endedInput && !state.emittedInputDelta && state.rawInput !== undefined) {
        state.emittedInputDelta = true
        parts.push({
          type: "tool-input-delta",
          id: state.toolCallId,
          delta: serializeToolInput(state.rawInput),
        })
      }
      if (state.startedInput && !state.endedInput) {
        state.endedInput = true
        parts.push({ type: "tool-input-end", id: state.toolCallId })
      }
      if (state.startedInput && !state.emittedCall) {
        state.emittedCall = true
        parts.push({
          type: "tool-call",
          toolCallId: state.toolCallId,
          toolName: state.toolName,
          input: serializeToolInput(state.rawInput),
          providerExecuted: true,
        })
      }
      this.emitFallbackToolResult(state, parts, stopReason ?? "interrupted", false)
    }

    for (const tracker of this.subagents.values()) {
      this.emitSubagentResult({
        tracker,
        parts,
        fallbackStatus: stopReason ?? "interrupted",
        ...(stopReason !== undefined ? { stopReason } : {}),
      })
    }

    const resolvedUsage = usageOverride
      ? usageOverride.contextSize === undefined && this.latestUsage?.contextSize !== undefined
        ? { ...usageOverride, contextSize: this.latestUsage.contextSize }
        : usageOverride
      : this.latestUsage

    parts.push({
      type: "finish",
      finishReason: finishReasonOverride ?? mapStopReason(stopReason),
      usage: toLanguageModelUsage(resolvedUsage, this.lastContextUsed),
    })

    return parts
  }

  flush(): LanguageModelV3StreamPart[] {
    if (this.finished) return []
    this.finished = true

    const parts: LanguageModelV3StreamPart[] = []
    this.closeOpenText(parts)
    this.closeOpenReasoning(parts)

    for (const state of this.toolCalls.values()) {
      if (state.startedInput && !state.endedInput) {
        state.endedInput = true
        parts.push({ type: "tool-input-end", id: state.toolCallId })
      }
      this.emitFallbackToolResult(state, parts, "interrupted", true)
    }

    for (const tracker of this.subagents.values()) {
      this.emitSubagentResult({
        tracker,
        parts,
        fallbackStatus: "interrupted",
        forceError: true,
      })
    }

    return parts
  }

  private emitFallbackToolResult(
    state: ToolCallState,
    parts: LanguageModelV3StreamPart[],
    fallbackStatus: string,
    forceError: boolean,
  ): void {
    if (!state.emittedCall || state.emittedResult) return
    state.emittedResult = true
    const rawResult =
      state.rawOutput !== undefined ? state.rawOutput : (state.contentText ?? { status: fallbackStatus })
    const isError =
      forceError ||
      state.status === "failed" ||
      fallbackStatus === "cancelled" ||
      fallbackStatus === "error" ||
      fallbackStatus === "refusal" ||
      fallbackStatus === "interrupted"
    parts.push({
      type: "tool-result",
      toolCallId: state.toolCallId,
      toolName: state.toolName,
      result: toNonNullJsonValue(rawResult, fallbackStatus),
      ...(isError ? { isError: true } : {}),
    })
  }

  private getSubagentCallId(tracker: SubagentTracker): string {
    return `subagent:${this.turnPrefix}:${tracker.sessionId}:${tracker.runSeq}`
  }

  private ensureSubagentTracker(sessionId: string): SubagentTracker {
    const existing = this.subagents.get(sessionId)
    if (existing) return existing
    const known = this.resolveSubagentMetadata?.(sessionId)
    const created: SubagentTracker = {
      sessionId,
      title: known?.title,
      description: known?.description,
      stateKind: undefined,
      stopReason: undefined,
      errorMessage: undefined,
      runSeq: 0,
      activeToolName: undefined,
      emittedStart: false,
      emittedCall: false,
      emittedResult: false,
      latestMessage: "",
    }
    this.subagents.set(sessionId, created)
    return created
  }

  private formatSessionLabel(sessionId: string | undefined): string | undefined {
    if (!sessionId) return undefined
    const tracker = this.subagents.get(sessionId)
    return tracker?.title ?? this.resolveSubagentMetadata?.(sessionId)?.title ?? sessionId
  }

  private emitReasoningDelta(text: string, parts: LanguageModelV3StreamPart[]): void {
    if (text.length === 0) return
    this.closeOpenText(parts)
    if (this.openReasoningId === undefined) {
      this.openReasoningId = `reasoning-${this.reasoningSeq++}`
      parts.push({ type: "reasoning-start", id: this.openReasoningId })
    }
    parts.push({ type: "reasoning-delta", id: this.openReasoningId, delta: text })
  }

  private emitSubagentResult(input: {
    readonly tracker: SubagentTracker
    readonly parts: LanguageModelV3StreamPart[]
    readonly fallbackStatus: string
    readonly stopReason?: string
    readonly forceError?: boolean
  }): void {
    const { tracker, parts, fallbackStatus, stopReason, forceError } = input
    if (!tracker.emittedCall || tracker.emittedResult) return
    tracker.emittedResult = true
    const callId = this.getSubagentCallId(tracker)
    const toolName = tracker.activeToolName ?? `subagent:${tracker.title ?? tracker.sessionId}`
    const summary = tracker.latestMessage.trim()
    const resolvedStatus =
      tracker.stateKind && isTerminalSubagentState(tracker.stateKind) ? tracker.stateKind : fallbackStatus
    const resolvedStopReason = tracker.stopReason ?? stopReason
    const rawResult =
      summary.length > 0
        ? summary
        : {
            sessionId: tracker.sessionId,
            status: resolvedStatus,
            ...(resolvedStopReason !== undefined ? { stopReason: resolvedStopReason } : {}),
            ...(tracker.errorMessage !== undefined ? { error: tracker.errorMessage } : {}),
          }
    const isError =
      Boolean(forceError) ||
      isErroredSubagentOutcome(tracker.stateKind, resolvedStopReason) ||
      resolvedStopReason === "cancelled"
    parts.push({
      type: "tool-result",
      toolCallId: callId,
      toolName,
      result: toNonNullJsonValue(rawResult, resolvedStatus),
      ...(isError ? { isError: true } : {}),
    })
  }

  private applySubagentUpdate(update: typeof SubagentUpdateEventSchema.Type, parts: LanguageModelV3StreamPart[]): void {
    const tracker = this.ensureSubagentTracker(update.sessionId)

    if (update.title != null && update.title.trim().length > 0) {
      tracker.title = update.title
    }
    if (update.description != null && update.description.trim().length > 0) {
      tracker.description = update.description
    }

    if (update.state === null) {
      tracker.stateKind = undefined
      tracker.stopReason = undefined
      tracker.errorMessage = undefined
      return
    }

    if (update.state !== undefined) {
      const nextStateKind = update.state.state
      if (tracker.emittedResult && isActiveSubagentState(nextStateKind)) {
        tracker.runSeq++
        tracker.activeToolName = undefined
        tracker.emittedStart = false
        tracker.emittedCall = false
        tracker.emittedResult = false
        tracker.latestMessage = ""
      }
      tracker.stateKind = nextStateKind
      tracker.stopReason = update.state.stopReason ?? undefined
      tracker.errorMessage = update.state.error?.message ?? undefined
    }

    const callId = this.getSubagentCallId(tracker)
    const toolName = tracker.activeToolName ?? `subagent:${tracker.title ?? tracker.sessionId}`
    const isTerminal = isTerminalSubagentState(tracker.stateKind)
    const shouldEmitStart = isActiveSubagentState(tracker.stateKind) || isTerminal

    if (shouldEmitStart && !tracker.emittedStart) {
      tracker.activeToolName = toolName
      tracker.emittedStart = true
      const inputJson = JSON.stringify({
        sessionId: tracker.sessionId,
        ...(tracker.title !== undefined ? { title: tracker.title } : {}),
        ...(tracker.description !== undefined ? { description: tracker.description } : {}),
      })
      parts.push({
        type: "tool-input-start",
        id: callId,
        toolName,
        providerExecuted: true,
      })
      parts.push({
        type: "tool-input-delta",
        id: callId,
        delta: inputJson,
      })
      parts.push({
        type: "tool-input-end",
        id: callId,
      })
      tracker.emittedCall = true
      parts.push({
        type: "tool-call",
        toolCallId: callId,
        toolName,
        input: inputJson,
        providerExecuted: true,
      })
    }

    if (isTerminal) {
      this.emitSubagentResult({
        tracker,
        parts,
        fallbackStatus: tracker.stateKind ?? "idle",
      })
    }
  }

  private isSubagentMessage(state: SessionMessageState, sourceSessionId: string | undefined): boolean {
    if (sourceSessionId !== undefined) return true
    if (state.senderSessionId && this.subagents.has(state.senderSessionId)) return true
    if (state.recipientSessionId && this.subagents.has(state.recipientSessionId)) return true
    return state.senderSessionId !== undefined && state.recipientSessionId !== undefined
  }

  private formatMessageHeader(state: SessionMessageState, sourceSessionId: string | undefined): string {
    const senderLabel = this.formatSessionLabel(state.senderSessionId ?? sourceSessionId)
    const recipientLabel = this.formatSessionLabel(state.recipientSessionId)
    if (senderLabel && recipientLabel) {
      return `[${senderLabel} -> ${recipientLabel}] `
    }
    if (senderLabel) {
      return `[${senderLabel}] `
    }
    if (recipientLabel) {
      return `[-> ${recipientLabel}] `
    }
    return "[subagent message] "
  }

  private applySessionMessage(
    update: typeof SessionMessageEventSchema.Type,
    sourceSessionId: string | undefined,
    parts: LanguageModelV3StreamPart[],
  ): void {
    const key = `${sourceSessionId ?? "root"}:${update.messageId}`
    const state = this.sessionMessages.get(key) ?? {
      senderSessionId: undefined,
      recipientSessionId: undefined,
      pendingChunks: [],
      emittedHeader: false,
    }
    this.sessionMessages.set(key, state)

    if (update.senderSessionId !== undefined) {
      state.senderSessionId = update.senderSessionId ?? undefined
    }
    if (update.recipientSessionId !== undefined) {
      state.recipientSessionId = update.recipientSessionId ?? undefined
    }

    const contentText = update.content ? update.content.map((block) => extractTextFromContent(block)).join("") : ""

    if (!this.isSubagentMessage(state, sourceSessionId)) {
      return
    }

    const senderSubagentId =
      state.senderSessionId && this.subagents.has(state.senderSessionId) ? state.senderSessionId : undefined
    const buffered = state.pendingChunks.join("")
    state.pendingChunks = []
    const combined = contentText.length > 0 ? contentText : buffered

    if (senderSubagentId && combined.length > 0) {
      const tracker = this.ensureSubagentTracker(senderSubagentId)
      if (contentText.length > 0) {
        tracker.latestMessage = contentText
      } else {
        tracker.latestMessage += buffered
      }
    }

    if (combined.length > 0) {
      const prefix = !state.emittedHeader ? this.formatMessageHeader(state, sourceSessionId) : ""
      state.emittedHeader = true
      this.emitReasoningDelta(`${prefix}${combined}\n`, parts)
    }
  }

  private applySessionMessageChunk(
    update: typeof SessionMessageChunkEventSchema.Type,
    sourceSessionId: string | undefined,
    parts: LanguageModelV3StreamPart[],
  ): void {
    const key = `${sourceSessionId ?? "root"}:${update.messageId}`
    const state = this.sessionMessages.get(key) ?? {
      senderSessionId: undefined,
      recipientSessionId: undefined,
      pendingChunks: [],
      emittedHeader: false,
    }
    this.sessionMessages.set(key, state)

    const text = extractTextFromContent(update.content)
    if (text.length === 0) return

    if (!this.isSubagentMessage(state, sourceSessionId)) {
      state.pendingChunks.push(text)
      return
    }

    if (state.senderSessionId && this.subagents.has(state.senderSessionId)) {
      const tracker = this.ensureSubagentTracker(state.senderSessionId)
      tracker.latestMessage += text
    }

    const prefix = !state.emittedHeader ? this.formatMessageHeader(state, sourceSessionId) : ""
    state.emittedHeader = true
    this.emitReasoningDelta(`${prefix}${text}`, parts)
  }

  private closeOpenText(parts: LanguageModelV3StreamPart[]): void {
    if (this.openTextId !== undefined) {
      parts.push({ type: "text-end", id: this.openTextId })
      this.openTextId = undefined
    }
  }

  private closeOpenReasoning(parts: LanguageModelV3StreamPart[]): void {
    if (this.openReasoningId !== undefined) {
      parts.push({ type: "reasoning-end", id: this.openReasoningId })
      this.openReasoningId = undefined
    }
  }

  private applyToolUpdate(
    update: typeof ToolCallUpdateEventSchema.Type,
    parts: LanguageModelV3StreamPart[],
    toolCallId: string,
    overrideToolName: string | undefined,
  ): void {
    const existing = this.toolCalls.get(toolCallId)
    const candidateName = overrideToolName ?? update.title ?? update.kind ?? undefined
    const state: ToolCallState = existing ?? {
      toolCallId,
      toolName: candidateName && candidateName.trim().length > 0 ? candidateName : "acp_tool",
      startedInput: false,
      emittedInputDelta: false,
      endedInput: false,
      emittedCall: false,
      emittedResult: false,
      rawInput: undefined,
      rawOutput: undefined,
      contentText: undefined,
      status: undefined,
    }

    if (!existing) {
      this.toolCalls.set(toolCallId, state)
    }

    if (update.rawInput !== undefined && (hasRealRawInput(update.rawInput) || state.rawInput === undefined)) {
      state.rawInput = update.rawInput
    }
    if (update.rawOutput !== undefined) {
      state.rawOutput = update.rawOutput
    }
    if (update.content) {
      for (const item of update.content) {
        if (item.type === "session" && "sessionId" in item) {
          this.ensureSubagentTracker(item.sessionId)
        }
      }
    }
    const metaChildId = extractMetaChildSessionId(update._meta)
    if (metaChildId) {
      this.ensureSubagentTracker(metaChildId)
    }

    const baseContentText = extractToolContentText(update.content)
    const metaTag = metaChildId ? `subagent: ${metaChildId}` : undefined
    const contentText =
      baseContentText && metaTag && !baseContentText.includes(metaTag)
        ? `${baseContentText}\n${metaTag}`
        : (baseContentText ?? metaTag)
    if (contentText !== undefined) {
      state.contentText = contentText
    }
    if (update.status != null) {
      state.status = update.status
    }

    if (!state.startedInput) {
      state.startedInput = true
      parts.push({
        type: "tool-input-start",
        id: state.toolCallId,
        toolName: state.toolName,
        providerExecuted: true,
      })
    }

    const isTerminal = state.status === "completed" || state.status === "failed"
    const readyForCall = isTerminal || (hasRealRawInput(state.rawInput) && state.status !== "pending")

    if (readyForCall && !state.emittedCall) {
      if (!state.endedInput && !state.emittedInputDelta && state.rawInput !== undefined) {
        state.emittedInputDelta = true
        parts.push({
          type: "tool-input-delta",
          id: state.toolCallId,
          delta: serializeToolInput(state.rawInput),
        })
      }
      if (!state.endedInput) {
        state.endedInput = true
        parts.push({ type: "tool-input-end", id: state.toolCallId })
      }
      state.emittedCall = true
      parts.push({
        type: "tool-call",
        toolCallId: state.toolCallId,
        toolName: state.toolName,
        input: serializeToolInput(state.rawInput),
        providerExecuted: true,
      })
    }

    if ((state.status === "completed" || state.status === "failed") && !state.emittedResult) {
      state.emittedResult = true
      const rawResult = state.rawOutput !== undefined ? state.rawOutput : (state.contentText ?? state.status)
      parts.push({
        type: "tool-result",
        toolCallId: state.toolCallId,
        toolName: state.toolName,
        result: toNonNullJsonValue(rawResult, state.status),
        ...(state.status === "failed" ? { isError: true } : {}),
      })
    }
  }
}
