import { RequestError } from "@agentclientprotocol/sdk"
import type { LanguageModelV3FilePart, LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider"
import { Schema } from "effect"
import type { AcpServerConfig, ModelConfig } from "../config"
import type { SubagentDisplayMetadata, UsageSnapshot } from "../aisdk/stream-mapper"
import {
  resolveContainedPath,
  type OperationAuthorizeHandler,
  type PermissionDecision,
  type PermissionRequestInput,
} from "./client-handlers"
import { startAcpProcess, type AcpProcessConnection, type AgentCapabilities, type ConnectClientApp } from "./process"

export type AcpContentBlock =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "image"; readonly data: string; readonly mimeType: string }
  | { readonly type: "audio"; readonly data: string; readonly mimeType: string }
  | { readonly type: "resource_link"; readonly uri: string; readonly name: string }
  | {
      readonly type: "resource"
      readonly resource:
        | { readonly uri: string; readonly mimeType: string; readonly text: string }
        | { readonly uri: string; readonly mimeType: string; readonly blob: string }
    }

export type AuthStatusUpdate = { readonly status: "needs_auth"; readonly message: string } | undefined

export type InboxSteerEvent =
  | {
      readonly type: "session.inbox.enqueued"
      readonly sessionID: string
      readonly inboxID: string
      readonly itemType?: string
      readonly delivery?: string
    }
  | {
      readonly type: "session.inbox.delivery.changed"
      readonly sessionID: string
      readonly inboxID: string
      readonly delivery?: string
    }
  | {
      readonly type: "session.inbox.cancelled"
      readonly sessionID: string
      readonly inboxID: string
    }

type ActiveTurnControl = {
  phase: "preparing" | "prompting"
  acceptedUpdate: boolean
  steered: boolean
  readonly deferredSteers: Set<string>
  readonly permissionAbort: AbortController
  acpSessionId?: string
}

export type SessionContextInfo = {
  readonly sessionId: string
  readonly agent: string
  readonly cwd: string
}

export type PromptTurnInput = {
  readonly opencodeSessionId: string
  readonly agent: string
  readonly kind: "primary" | "title" | "compaction" | "generate"
  readonly modelId: string
  readonly thoughtLevel?: string
  readonly cwd?: string
  readonly prompt: LanguageModelV3Prompt
  readonly signal?: AbortSignal
  readonly onUpdate: (update: unknown, sourceSessionId?: string) => void
}

export type PromptTurnResult = {
  readonly stopReason: string
  readonly usage?: UsageSnapshot
  readonly steered?: boolean
}

export type SessionIdCache = {
  readonly get: (opencodeSessionId: string) => Promise<string | undefined>
  readonly set: (opencodeSessionId: string, acpSessionId: string) => Promise<void>
  readonly delete: (opencodeSessionId: string) => Promise<void>
}

export type PersistedSessionState = {
  readonly acpSessionId: string
  readonly sentPromptCount: number
  readonly sentMessageCount: number
  readonly lastUserFingerprint?: string
}

export type SessionStateCache = {
  readonly get: (opencodeSessionId: string) => Promise<PersistedSessionState | undefined>
  readonly set: (opencodeSessionId: string, state: PersistedSessionState) => Promise<void>
  readonly delete: (opencodeSessionId: string) => Promise<void>
}

const SelectOptionValueSchema = Schema.Struct({
  value: Schema.String,
  name: Schema.String,
  description: Schema.optional(Schema.NullOr(Schema.String)),
  _meta: Schema.optional(Schema.NullOr(Schema.Record(Schema.String, Schema.Unknown))),
})

const SelectOptionGroupSchema = Schema.Struct({
  group: Schema.optional(Schema.String),
  groupId: Schema.optional(Schema.String),
  name: Schema.String,
  options: Schema.Array(SelectOptionValueSchema),
})

const SelectConfigOptionSchema = Schema.Struct({
  id: Schema.optional(Schema.String),
  configId: Schema.optional(Schema.String),
  name: Schema.String,
  category: Schema.optional(Schema.NullOr(Schema.String)),
  type: Schema.Literal("select"),
  currentValue: Schema.String,
  options: Schema.Array(Schema.Union([SelectOptionValueSchema, SelectOptionGroupSchema])),
})

const OtherConfigOptionSchema = Schema.Struct({
  id: Schema.optional(Schema.String),
  configId: Schema.optional(Schema.String),
  type: Schema.String,
})

const ConfigOptionSchema = Schema.Union([SelectConfigOptionSchema, OtherConfigOptionSchema])

const LegacyModelInfoSchema = Schema.Struct({
  modelId: Schema.NonEmptyString,
  name: Schema.optional(Schema.NullOr(Schema.String)),
  description: Schema.optional(Schema.NullOr(Schema.String)),
  _meta: Schema.optional(Schema.NullOr(Schema.Record(Schema.String, Schema.Unknown))),
})

const LegacyModelsStateSchema = Schema.Struct({
  currentModelId: Schema.optional(Schema.NullOr(Schema.String)),
  availableModels: Schema.optional(Schema.NullOr(Schema.Array(LegacyModelInfoSchema))),
})

const NewOrLoadSessionResponseSchema = Schema.Struct({
  sessionId: Schema.optional(Schema.String),
  configOptions: Schema.optional(Schema.NullOr(Schema.Array(ConfigOptionSchema))),
  models: Schema.optional(Schema.NullOr(LegacyModelsStateSchema)),
})

const ConfigOptionUpdateSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("config_option_update"),
  configOptions: Schema.Array(ConfigOptionSchema),
})

const UsageSizeUpdateSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("usage_update"),
  size: Schema.optional(Schema.NullOr(Schema.Number)),
})

const SubagentDiscoveryUpdateSchema = Schema.Struct({
  sessionUpdate: Schema.Literal("subagent_update"),
  sessionId: Schema.String,
  title: Schema.optional(Schema.NullOr(Schema.String)),
  description: Schema.optional(Schema.NullOr(Schema.String)),
  cwd: Schema.optional(Schema.NullOr(Schema.String)),
})

const ToolCallSessionContentSchema = Schema.Union([
  Schema.Struct({
    type: Schema.Literal("session"),
    sessionId: Schema.String,
  }),
  Schema.Struct({
    type: Schema.String,
  }),
])

const ToolCallChildDiscoverySchema = Schema.Struct({
  sessionUpdate: Schema.Union([Schema.Literal("tool_call"), Schema.Literal("tool_call_update")]),
  content: Schema.optional(Schema.NullOr(Schema.Array(ToolCallSessionContentSchema))),
  _meta: Schema.optional(Schema.NullOr(Schema.Record(Schema.String, Schema.Unknown))),
})

const PromptResponseUsageSchema = Schema.Struct({
  inputTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  outputTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  cachedReadTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  cachedWriteTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  thoughtTokens: Schema.optional(Schema.NullOr(Schema.Number)),
  totalTokens: Schema.optional(Schema.NullOr(Schema.Number)),
})

const PromptResponseSchema = Schema.Struct({
  stopReason: Schema.String,
  usage: Schema.optional(Schema.NullOr(PromptResponseUsageSchema)),
})

const decodeNewOrLoadSessionResponse = Schema.decodeUnknownSync(NewOrLoadSessionResponseSchema)
const decodeConfigOptionUpdate = Schema.decodeUnknownOption(ConfigOptionUpdateSchema)
const decodeUsageSizeUpdate = Schema.decodeUnknownOption(UsageSizeUpdateSchema)
const decodeSubagentDiscoveryUpdate = Schema.decodeUnknownOption(SubagentDiscoveryUpdateSchema)
const decodeToolCallChildDiscovery = Schema.decodeUnknownOption(ToolCallChildDiscoverySchema)
const decodePromptResponse = Schema.decodeUnknownSync(PromptResponseSchema)

type DecodedSelectOptionValue = typeof SelectOptionValueSchema.Type
type DecodedSelectConfigOption = typeof SelectConfigOptionSchema.Type
type DecodedConfigOption = typeof ConfigOptionSchema.Type
type DecodedLegacyModelInfo = typeof LegacyModelInfoSchema.Type

type InternalSessionContext = SessionContextInfo & {
  readonly blockedCwdReason?: string
}

type EphemeralListenerEntry = {
  readonly onUpdate: (update: unknown, sourceSessionId?: string) => void
  modelId?: string
}

type PrimarySessionState =
  | {
      readonly kind: "idle"
      readonly lastKnownAcpSessionId?: string
      readonly sentPromptCount: number
      readonly sentMessageCount?: number
      readonly lastUserFingerprint?: string
      readonly currentModelId?: string
      readonly currentThoughtLevel?: string
      readonly defaultThoughtLevel?: string
      readonly configOptions: readonly DecodedConfigOption[]
      readonly legacyModels: readonly ModelConfig[]
      readonly usesLegacyModelMethod: boolean
    }
  | {
      readonly kind: "ready"
      readonly acpSessionId: string
      readonly cwd: string
      readonly sentPromptCount: number
      readonly sentMessageCount?: number
      readonly lastUserFingerprint?: string
      readonly currentModelId?: string
      readonly currentThoughtLevel?: string
      readonly defaultThoughtLevel?: string
      readonly configOptions: readonly DecodedConfigOption[]
      readonly legacyModels: readonly ModelConfig[]
      readonly usesLegacyModelMethod: boolean
      readonly pendingModelSelection?: boolean
    }
  | {
      readonly kind: "prompting"
      readonly acpSessionId: string
      readonly cwd: string
      readonly sentPromptCount: number
      readonly sentMessageCount?: number
      readonly lastUserFingerprint?: string
      readonly currentModelId?: string
      readonly requestedModelId?: string
      readonly currentThoughtLevel?: string
      readonly defaultThoughtLevel?: string
      readonly configOptions: readonly DecodedConfigOption[]
      readonly legacyModels: readonly ModelConfig[]
      readonly usesLegacyModelMethod: boolean
      readonly onUpdate: (update: unknown, sourceSessionId?: string) => void
    }

type OpenedPrimarySession = {
  readonly acpSessionId: string
  readonly createdNew: boolean
  readonly sentPromptCount: number
  readonly sentMessageCount?: number
  readonly lastUserFingerprint?: string
  readonly currentModelId?: string
  readonly currentThoughtLevel?: string
  readonly defaultThoughtLevel?: string
  readonly configOptions: readonly DecodedConfigOption[]
  readonly legacyModels: readonly ModelConfig[]
  readonly usesLegacyModelMethod: boolean
  readonly discoveredModels: readonly ModelConfig[]
  readonly observedContextSize?: number
}

const DEFAULT_DISCOVERY_TIMEOUT_MS = 15_000
const DEFAULT_CANCEL_GRACE_MS = 5_000
const EPHEMERAL_CLOSE_TIMEOUT_MS = 500
const MAX_PENDING_OBSERVED_SIZES = 64

class CancelTimeoutError extends Error {
  constructor(message: string) {
    super(message)
    this.name = "CancelTimeoutError"
  }
}

function parsePositiveIntSize(rawSize: number | null | undefined): number | undefined {
  if (rawSize == null || !Number.isFinite(rawSize) || rawSize <= 0) return undefined
  const normalized = Math.floor(rawSize)
  return normalized > 0 ? normalized : undefined
}

function getConfigOptionId(option: DecodedConfigOption): string | undefined {
  return option.id ?? option.configId
}

function isSelectOption(option: DecodedConfigOption): option is DecodedSelectConfigOption {
  return option.type === "select" && "options" in option && getConfigOptionId(option) !== undefined
}

function flattenSelectOptions(option: DecodedSelectConfigOption): DecodedSelectOptionValue[] {
  const flattened: DecodedSelectOptionValue[] = []
  for (const item of option.options) {
    if ("options" in item) {
      flattened.push(...item.options)
    } else {
      flattened.push(item)
    }
  }
  return flattened
}

function extractUniqueOptionValues(option: DecodedSelectConfigOption): string[] {
  const values: string[] = []
  for (const item of flattenSelectOptions(option)) {
    if (item.value.length > 0 && !values.includes(item.value)) {
      values.push(item.value)
    }
  }
  return values
}

function extractThinkingLevelsFromMeta(
  meta: Readonly<Record<string, unknown>> | null | undefined,
): readonly string[] | undefined {
  if (!meta || !("thinking_levels" in meta)) return undefined
  const raw = meta.thinking_levels
  if (!Array.isArray(raw)) return undefined
  const levels: string[] = []
  for (const entry of raw) {
    if (typeof entry === "string" && entry.length > 0 && !levels.includes(entry)) {
      levels.push(entry)
    }
  }
  return levels
}

function resolveModelVariants(
  meta: Readonly<Record<string, unknown>> | null | undefined,
  fallbackVariants: readonly string[] | undefined,
): readonly string[] | undefined {
  const metaLevels = extractThinkingLevelsFromMeta(meta)
  const chosen = metaLevels !== undefined ? metaLevels : fallbackVariants
  if (!chosen || chosen.length === 0) return undefined
  return [...chosen]
}

function findModelConfigOption(
  options: readonly DecodedConfigOption[],
  preferredId: string | undefined,
): DecodedSelectConfigOption | undefined {
  const selects = options.filter(isSelectOption)
  if (preferredId !== undefined) {
    const byPreferred = selects.find((opt) => getConfigOptionId(opt) === preferredId)
    if (byPreferred) return byPreferred
  }
  return selects.find((opt) => opt.category === "model") ?? selects.find((opt) => getConfigOptionId(opt) === "model")
}

function findThoughtConfigOption(options: readonly DecodedConfigOption[]): DecodedSelectConfigOption | undefined {
  const selects = options.filter(isSelectOption)
  return (
    selects.find((opt) => opt.category === "thought_level") ??
    selects.find((opt) => {
      const id = getConfigOptionId(opt)
      return id === "thought_level" || id === "thinking"
    })
  )
}

export function extractModelsFromConfigOptions(
  options: readonly DecodedConfigOption[],
  preferredId?: string,
): ModelConfig[] {
  const modelOption = findModelConfigOption(options, preferredId)
  if (!modelOption) return []

  const thoughtOption = findThoughtConfigOption(options)
  const fallbackVariants = thoughtOption ? extractUniqueOptionValues(thoughtOption) : undefined

  const models: ModelConfig[] = []
  for (const item of flattenSelectOptions(modelOption)) {
    const variants = resolveModelVariants(item._meta, fallbackVariants)
    models.push({
      id: item.value,
      name: item.name,
      ...(variants ? { variants } : {}),
    })
  }
  return models
}

export function extractModelsFromLegacyModels(
  items: readonly DecodedLegacyModelInfo[],
  fallbackVariants?: readonly string[],
): ModelConfig[] {
  const models: ModelConfig[] = []
  for (const item of items) {
    const variants = resolveModelVariants(item._meta, fallbackVariants)
    models.push({
      id: item.modelId,
      name: item.name && item.name.length > 0 ? item.name : item.modelId,
      ...(variants ? { variants } : {}),
    })
  }
  return models
}

function stringArraysEqual(a: readonly string[] | undefined, b: readonly string[] | undefined): boolean {
  if (a === b) return true
  const left = a ?? []
  const right = b ?? []
  if (left.length !== right.length) return false
  for (let i = 0; i < left.length; i++) {
    if (left[i] !== right[i]) return false
  }
  return true
}

function modelsEqual(a: readonly ModelConfig[], b: readonly ModelConfig[]): boolean {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    const left = a[i]
    const right = b[i]
    if (
      !left ||
      !right ||
      left.id !== right.id ||
      left.name !== right.name ||
      left.reasoning !== right.reasoning ||
      left.toolCall !== right.toolCall ||
      left.attachment !== right.attachment ||
      left.contextLimit !== right.contextLimit ||
      !stringArraysEqual(left.variants, right.variants)
    ) {
      return false
    }
  }
  return true
}

const TEXT_MIME_TYPES = new Set([
  "application/json",
  "application/xml",
  "application/javascript",
  "application/typescript",
  "application/x-javascript",
  "application/x-typescript",
  "application/x-sh",
  "application/yaml",
  "application/x-yaml",
  "application/sql",
  "application/graphql",
  "application/xhtml+xml",
  "application/toml",
])

function isTextMediaType(mediaType: string): boolean {
  const mime = (mediaType.split(";")[0] ?? "").trim().toLowerCase()
  if (mime.startsWith("text/")) return true
  if (TEXT_MIME_TYPES.has(mime)) return true
  return mime.endsWith("+json") || mime.endsWith("+xml")
}

function fileDataToBase64(data: LanguageModelV3FilePart["data"]): string | undefined {
  if (data instanceof Uint8Array) {
    return Buffer.from(data).toString("base64")
  }
  if (typeof data === "string") {
    if (data.startsWith("data:")) {
      const comma = data.indexOf(",")
      if (comma < 0) return undefined
      const header = data.slice(5, comma)
      const payload = data.slice(comma + 1)
      if (header.includes(";base64")) {
        return payload
      }
      try {
        return Buffer.from(decodeURIComponent(payload), "utf8").toString("base64")
      } catch {
        return undefined
      }
    }
    return data
  }
  return undefined
}

function fileDataToText(data: LanguageModelV3FilePart["data"]): string | undefined {
  let bytes: Uint8Array | undefined
  if (data instanceof Uint8Array) {
    bytes = data
  } else if (typeof data === "string") {
    if (data.startsWith("data:")) {
      const comma = data.indexOf(",")
      if (comma < 0) return undefined
      const header = data.slice(5, comma)
      const payload = data.slice(comma + 1)
      if (header.includes(";base64")) {
        bytes = Buffer.from(payload, "base64")
      } else {
        try {
          return decodeURIComponent(payload)
        } catch {
          return undefined
        }
      }
    } else {
      const compact = data.replace(/\s+/g, "")
      if (!/^[A-Za-z0-9+/]*={0,2}$/.test(compact) || compact.length % 4 !== 0) {
        return undefined
      }
      bytes = Buffer.from(compact, "base64")
    }
  }
  if (!bytes) return undefined
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(bytes)
  } catch {
    return undefined
  }
}

function buildAttachmentUri(filename: string | undefined): string {
  if (!filename || filename.length === 0) return "attachment://inline"
  const trimmed = filename.replace(/^\/+/, "")
  return trimmed.length > 0 ? `file:///${encodeURI(trimmed)}` : "attachment://inline"
}

function convertFilePart(
  part: LanguageModelV3FilePart,
  capabilities: AgentCapabilities["promptCapabilities"],
): AcpContentBlock {
  if (part.data instanceof URL) {
    return {
      type: "resource_link",
      uri: part.data.href,
      name: part.filename ?? part.data.href,
    }
  }

  if (part.mediaType.startsWith("image/") && capabilities.image) {
    const base64 = fileDataToBase64(part.data)
    if (base64 !== undefined) {
      return {
        type: "image",
        data: base64,
        mimeType: part.mediaType,
      }
    }
  }

  if (part.mediaType.startsWith("audio/") && capabilities.audio) {
    const base64 = fileDataToBase64(part.data)
    if (base64 !== undefined) {
      return {
        type: "audio",
        data: base64,
        mimeType: part.mediaType,
      }
    }
  }

  if (capabilities.embeddedContext) {
    const uri = buildAttachmentUri(part.filename)
    if (isTextMediaType(part.mediaType)) {
      const text = fileDataToText(part.data)
      if (text !== undefined) {
        return {
          type: "resource",
          resource: {
            uri,
            mimeType: part.mediaType,
            text,
          },
        }
      }
    }
    const blob = fileDataToBase64(part.data)
    if (blob !== undefined) {
      return {
        type: "resource",
        resource: {
          uri,
          mimeType: part.mediaType,
          blob,
        },
      }
    }
  }

  const label = part.filename ? `${part.filename} (${part.mediaType})` : part.mediaType
  return { type: "text", text: `[Attachment: ${label}]` }
}

function convertMessageToBlocks(
  message: LanguageModelV3Message,
  capabilities: AgentCapabilities["promptCapabilities"],
  forwardSystemPrompt = false,
): AcpContentBlock[] {
  if (message.role === "system") {
    if (!forwardSystemPrompt) return []
    return message.content.trim().length > 0
      ? [{ type: "text", text: `[System Instructions]\n${message.content}` }]
      : []
  }

  if (message.role === "user") {
    const blocks: AcpContentBlock[] = []
    for (const part of message.content) {
      if (part.type === "text") {
        if (part.text.length > 0) blocks.push({ type: "text", text: part.text })
      } else if (part.type === "file") {
        blocks.push(convertFilePart(part, capabilities))
      }
    }
    return blocks
  }

  if (message.role === "assistant") {
    const chunks: string[] = []
    for (const part of message.content) {
      if (part.type === "text" && part.text.length > 0) {
        chunks.push(part.text)
      } else if (part.type === "tool-call") {
        const serializedInput = part.input !== undefined ? JSON.stringify(part.input) : "{}"
        chunks.push(`[Tool Call (${part.toolName}): ${serializedInput}]`)
      } else if (part.type === "tool-result") {
        const serializedOutput = part.output !== undefined ? JSON.stringify(part.output) : ""
        chunks.push(
          serializedOutput.length > 0
            ? `[Tool Result (${part.toolName}): ${serializedOutput}]`
            : `[Tool Result (${part.toolName})]`,
        )
      }
    }
    return chunks.length > 0 ? [{ type: "text", text: `[Previous Assistant Turn]\n${chunks.join("\n")}` }] : []
  }

  const toolChunks: string[] = []
  for (const part of message.content) {
    if (part.type === "tool-result") {
      toolChunks.push(`[Tool Output (${part.toolName}): ${JSON.stringify(part.output)}]`)
    }
  }
  return toolChunks.length > 0 ? [{ type: "text", text: toolChunks.join("\n") }] : []
}

function prependUserTurnHeader(blocks: AcpContentBlock[]): AcpContentBlock[] {
  if (blocks.length === 0) return blocks
  const first = blocks[0]
  if (first?.type === "text") {
    return [{ type: "text", text: `[User]\n${first.text}` }, ...blocks.slice(1)]
  }
  return [{ type: "text", text: "[User]" }, ...blocks]
}

function countUserMessages(prompt: LanguageModelV3Prompt): number {
  let count = 0
  for (const msg of prompt) {
    if (msg.role === "user") count++
  }
  return count
}

function computeUserFingerprint(prompt: LanguageModelV3Prompt, userLimit: number): string | undefined {
  if (userLimit <= 0) return undefined
  const serialized: unknown[] = []
  for (const msg of prompt) {
    if (msg.role !== "user") continue
    const parts = msg.content.map((part) => {
      if (part.type === "text") {
        return ["t", part.text]
      }
      const dataSummary =
        part.data instanceof URL
          ? part.data.href
          : part.data instanceof Uint8Array
            ? Buffer.from(part.data).toString("base64")
            : part.data
      return ["f", part.mediaType, part.filename ?? "", dataSummary]
    })
    serialized.push(parts)
    if (serialized.length >= userLimit) break
  }
  return serialized.length === userLimit ? JSON.stringify(serialized) : undefined
}

export function buildPromptBlocks(input: {
  readonly prompt: LanguageModelV3Prompt
  readonly sentPromptCount: number
  readonly sentMessageCount?: number
  readonly capabilities: AgentCapabilities["promptCapabilities"]
  readonly forwardSystemPrompt?: boolean
}): { readonly blocks: AcpContentBlock[]; readonly totalUserMessages: number; readonly replayed: boolean } {
  const userIndices: number[] = []
  for (let i = 0; i < input.prompt.length; i++) {
    if (input.prompt[i]?.role === "user") {
      userIndices.push(i)
    }
  }

  const totalUserMessages = userIndices.length
  const blocks: AcpContentBlock[] = []
  const forwardSystemPrompt = input.forwardSystemPrompt ?? false

  if (input.sentPromptCount === 0 || input.sentPromptCount > totalUserMessages) {
    let seenAssistantTurn = false
    for (const msg of input.prompt) {
      const converted = convertMessageToBlocks(msg, input.capabilities, forwardSystemPrompt)
      if (msg.role === "assistant" && converted.length > 0) {
        seenAssistantTurn = true
      }
      if (msg.role === "user" && seenAssistantTurn) {
        blocks.push(...prependUserTurnHeader(converted))
      } else {
        blocks.push(...converted)
      }
    }
    return { blocks, totalUserMessages, replayed: true }
  }

  if (input.sentPromptCount === totalUserMessages) {
    const lastUserIdx = userIndices[input.sentPromptCount - 1] ?? -1
    const startIdx = Math.max(input.sentMessageCount ?? 0, lastUserIdx + 1)
    for (let i = startIdx; i < input.prompt.length; i++) {
      const msg = input.prompt[i]
      if (msg && (msg.role === "tool" || (forwardSystemPrompt && msg.role === "system"))) {
        blocks.push(...convertMessageToBlocks(msg, input.capabilities, forwardSystemPrompt))
      }
    }
    return { blocks, totalUserMessages, replayed: false }
  }

  const startMsgIndex = userIndices[input.sentPromptCount] ?? input.prompt.length
  const startIdx =
    input.sentMessageCount !== undefined ? Math.min(input.sentMessageCount, startMsgIndex) : startMsgIndex
  let seenCrossProviderAssistant = false
  for (let i = startIdx; i < input.prompt.length; i++) {
    const msg = input.prompt[i]
    if (!msg) continue
    if (msg.role === "user" || msg.role === "tool" || (forwardSystemPrompt && msg.role === "system")) {
      const converted = convertMessageToBlocks(msg, input.capabilities, forwardSystemPrompt)
      if (msg.role === "user" && seenCrossProviderAssistant) {
        blocks.push(...prependUserTurnHeader(converted))
      } else {
        blocks.push(...converted)
      }
    } else if (i > startMsgIndex && msg.role === "assistant") {
      const converted = convertMessageToBlocks(msg, input.capabilities, forwardSystemPrompt)
      if (converted.length > 0) {
        seenCrossProviderAssistant = true
        blocks.push(...converted)
      }
    }
  }

  return { blocks, totalUserMessages, replayed: false }
}

function normalizePromptUsage(
  raw: typeof PromptResponseUsageSchema.Type | null | undefined,
): UsageSnapshot | undefined {
  if (!raw) return undefined
  const snapshot: UsageSnapshot = {
    ...(raw.inputTokens != null ? { inputTokens: raw.inputTokens } : {}),
    ...(raw.outputTokens != null ? { outputTokens: raw.outputTokens } : {}),
    ...(raw.cachedReadTokens != null ? { cachedReadTokens: raw.cachedReadTokens } : {}),
    ...(raw.cachedWriteTokens != null ? { cachedWriteTokens: raw.cachedWriteTokens } : {}),
    ...(raw.thoughtTokens != null ? { thoughtTokens: raw.thoughtTokens } : {}),
    ...(raw.totalTokens != null ? { totalTokens: raw.totalTokens } : {}),
  }
  return Object.keys(snapshot).length > 0 ? snapshot : undefined
}

function isMethodNotFoundError(error: unknown): boolean {
  if (typeof error !== "object" || error === null) return false
  const code = "code" in error && typeof error.code === "number" ? error.code : undefined
  const message = "message" in error && typeof error.message === "string" ? error.message.toLowerCase() : ""
  return code === -32601 || message.includes("method not found")
}

function isRequestCancelledError(error: unknown): boolean {
  if (typeof error !== "object" || error === null) return false
  const code = "code" in error && typeof error.code === "number" ? error.code : undefined
  if (code === -32800) return true
  const message = "message" in error && typeof error.message === "string" ? error.message.toLowerCase() : ""
  return code === -32000 && message.includes("cancel")
}

async function enrichProcessCrashError(error: unknown, conn: AcpProcessConnection): Promise<Error> {
  const baseError = error instanceof Error ? error : new Error(String(error))
  if (conn.isAlive() && !baseError.message.toLowerCase().includes("connection closed")) {
    return baseError
  }
  const tail = await conn.drainStderrTail()
  if (tail.length === 0 || baseError.message.includes(tail)) {
    return baseError
  }
  return new Error(`${baseError.message}\nACP agent stderr:\n${tail}`, { cause: baseError })
}

async function raceWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) {
    throw signal.reason instanceof Error ? signal.reason : new Error("Operation aborted")
  }
  let onAbort: (() => void) | undefined
  const abortPromise = new Promise<never>((_resolve, reject) => {
    onAbort = () => {
      reject(signal.reason instanceof Error ? signal.reason : new Error("Operation aborted"))
    }
    signal.addEventListener("abort", onAbort, { once: true })
  })
  try {
    return await Promise.race([promise, abortPromise])
  } finally {
    if (onAbort) {
      signal.removeEventListener("abort", onAbort)
    }
  }
}

function isAuthRequiredError(error: unknown): string | undefined {
  if (typeof error !== "object" || error === null) return undefined
  const code = "code" in error && typeof error.code === "number" ? error.code : undefined
  const message = "message" in error && typeof error.message === "string" ? error.message : ""
  const lower = message.toLowerCase()
  if (
    code === -32000 ||
    lower.includes("auth_required") ||
    lower.includes("authentication required") ||
    lower.includes("unauthorized") ||
    lower.includes("not authenticated") ||
    lower.includes("login required")
  ) {
    return message.length > 0 ? message : "Authentication required for ACP agent"
  }
  return undefined
}

function resolveSessionSelectionState(input: {
  readonly configOptions: readonly DecodedConfigOption[]
  readonly models: typeof LegacyModelsStateSchema.Type | null | undefined
  readonly preferredModelConfigId: string | undefined
  readonly previousModelId?: string
  readonly previousThoughtLevel?: string
  readonly previousLegacyModels?: readonly ModelConfig[]
  readonly previousUsesLegacy?: boolean
}): {
  readonly discoveredModels: ModelConfig[]
  readonly currentModelId?: string
  readonly currentThoughtLevel?: string
  readonly legacyModels: readonly ModelConfig[]
  readonly usesLegacyModelMethod: boolean
} {
  const modelOpt = findModelConfigOption(input.configOptions, input.preferredModelConfigId)
  const thoughtOpt = findThoughtConfigOption(input.configOptions)
  const fallbackVariants = thoughtOpt ? extractUniqueOptionValues(thoughtOpt) : undefined
  const fromConfig = extractModelsFromConfigOptions(input.configOptions, input.preferredModelConfigId)
  const legacyAvailable = input.models?.availableModels ?? undefined
  const fromLegacy = legacyAvailable ? extractModelsFromLegacyModels(legacyAvailable, fallbackVariants) : []
  const discoveredModels = fromConfig.length > 0 ? fromConfig : fromLegacy
  const hasLegacyField = input.models !== undefined && input.models !== null
  const usesLegacyModelMethod = modelOpt === undefined && (hasLegacyField || (input.previousUsesLegacy ?? false))
  const legacyModels =
    modelOpt === undefined ? (fromLegacy.length > 0 ? fromLegacy : (input.previousLegacyModels ?? [])) : []
  const currentModelId = modelOpt?.currentValue ?? input.models?.currentModelId ?? input.previousModelId
  const currentThoughtLevel = thoughtOpt?.currentValue ?? input.previousThoughtLevel
  return {
    discoveredModels,
    currentModelId,
    currentThoughtLevel,
    legacyModels,
    usesLegacyModelMethod,
  }
}

export class AcpSessionStore {
  private readonly primarySessions = new Map<string, PrimarySessionState>()
  private readonly suspendedSessionStates = new Map<string, Extract<PrimarySessionState, { readonly kind: "idle" }>>()
  private readonly ephemeralListeners = new Map<string, EphemeralListenerEntry>()
  private readonly acpContexts = new Map<string, InternalSessionContext>()
  private readonly childToParentSession = new Map<string, string>()
  private readonly subagentMetadata = new Map<string, Map<string, SubagentDisplayMetadata>>()
  private readonly knownContextLimits = new Map<string, number>()
  private readonly pendingObservedSizes = new Map<string, number>()
  private readonly pendingOpenedConfigs = new Map<string, readonly DecodedConfigOption[]>()
  private readonly sessionQueues = new Map<string, Promise<void>>()
  private readonly activeTurnControls = new Map<string, ActiveTurnControl>()
  private readonly ephemeralAcpSessions = new Set<string>()
  private readonly ephemeralAbortSignals = new Map<string, AbortSignal>()
  private readonly servingMessageIds = new Map<string, Set<string>>()
  private readonly servingMessageEpochs = new Map<string, number>()
  private readonly inboxItemTypes = new Map<string, Map<string, string>>()
  private readonly idleTimers = new Map<string, ReturnType<typeof setTimeout>>()
  private connectionIdleTimer: ReturnType<typeof setTimeout> | undefined
  private readonly storeAbort = new AbortController()
  private lifecycleQueue: Promise<void> = Promise.resolve()
  private modelsReportChain: Promise<void> = Promise.resolve()
  private discoveryInFlight: Promise<readonly ModelConfig[]> | undefined
  private activeEphemeralTurns = 0
  private connection: AcpProcessConnection | undefined
  private connectPromise: Promise<AcpProcessConnection> | undefined
  private lastDiscoveredModels: ModelConfig[] = []
  private syncedLiveModels = false
  private closed = false

  constructor(
    private readonly deps: {
      readonly server: AcpServerConfig
      readonly defaultCwd: string
      readonly initialModels?: readonly ModelConfig[]
      readonly onPermissionRequest?: (
        request: PermissionRequestInput,
        context: SessionContextInfo | undefined,
        signal?: AbortSignal,
      ) => Promise<PermissionDecision>
      readonly onAuthorizeOperation?: (
        request: Parameters<OperationAuthorizeHandler>[0],
        context: SessionContextInfo | undefined,
      ) => Promise<void>
      readonly onModelsDiscovered?:
        | ((models: readonly ModelConfig[]) => Promise<readonly ModelConfig[] | undefined>)
        | ((models: readonly ModelConfig[]) => Promise<void> | void)
      readonly onAuthStateChange?: (status: AuthStatusUpdate) => Promise<void> | void
      readonly onSessionSuspended?: (opencodeSessionId: string) => void
      readonly onSessionRetired?: (opencodeSessionId: string) => void
      readonly sessionIdCache?: SessionIdCache
      readonly sessionStateCache?: SessionStateCache
      readonly baseEnv?: Readonly<Record<string, string | undefined>>
      readonly connectClient?: ConnectClientApp
      readonly discoveryTimeoutMs?: number
      readonly cancelGraceMs?: number
    },
  ) {
    if (deps.initialModels && deps.initialModels.length > 0) {
      this.lastDiscoveredModels = [...deps.initialModels]
    }
    for (const model of deps.initialModels ?? deps.server.models) {
      if (model.contextLimit !== undefined && model.contextLimit > 0) {
        this.knownContextLimits.set(model.id, model.contextLimit)
      }
    }
  }

  hasSyncedLiveModels(): boolean {
    return this.syncedLiveModels
  }

  getSubagentMetadata(opencodeSessionId: string, childSessionId: string): SubagentDisplayMetadata | undefined {
    return this.subagentMetadata.get(opencodeSessionId)?.get(childSessionId)
  }

  async discoverModels(options?: {
    readonly force?: boolean
    readonly keepWarm?: boolean
  }): Promise<readonly ModelConfig[]> {
    if (this.closed) {
      throw new Error(`ACP session store for "${this.deps.server.id}" is closed`)
    }
    const force = options?.force === true
    const keepWarm = options?.keepWarm === true
    if (!force && this.syncedLiveModels && (!keepWarm || this.connection?.isAlive())) {
      return [...this.lastDiscoveredModels]
    }
    if (!force && !keepWarm && this.discoveryInFlight) {
      return this.discoveryInFlight
    }
    this.clearConnectionIdleTimer()
    const run = this.enqueueLifecycle(() => this.runModelDiscovery({ force, keepWarm })).finally(() => {
      if (this.discoveryInFlight === run) {
        this.discoveryInFlight = undefined
      }
    })
    this.discoveryInFlight = run
    return run
  }

  async runPromptTurn(input: PromptTurnInput): Promise<PromptTurnResult> {
    if (this.closed) {
      throw new Error(`ACP session store for "${this.deps.server.id}" is closed`)
    }

    this.clearIdleTimer(input.opencodeSessionId)
    this.clearConnectionIdleTimer()

    if (input.kind !== "primary") {
      return this.executeEphemeralTurn(input)
    }

    return this.enqueueForSession(input.opencodeSessionId, () => this.executePrimaryTurn(input))
  }

  scheduleIdleCleanup(opencodeSessionId: string): void {
    if (this.closed) return
    this.clearIdleTimer(opencodeSessionId)
    const timer = setTimeout(() => {
      this.idleTimers.delete(opencodeSessionId)
      void this.suspendIdle(opencodeSessionId).catch(() => {})
    }, this.deps.server.idleTimeoutMs)
    if (typeof timer === "object" && timer !== null && "unref" in timer && typeof timer.unref === "function") {
      timer.unref()
    }
    this.idleTimers.set(opencodeSessionId, timer)
  }

  async suspendIdle(opencodeSessionId: string): Promise<void> {
    this.clearIdleTimer(opencodeSessionId)
    const active = this.primarySessions.get(opencodeSessionId)
    if (active?.kind === "prompting") return
    await this.enqueueForSession(opencodeSessionId, async () => {
      const state = this.primarySessions.get(opencodeSessionId)
      if (!state || state.kind === "prompting") return
      if (state.kind === "ready") {
        this.suspendedSessionStates.set(opencodeSessionId, this.toIdleState(state))
        this.releaseAcpSession(state.acpSessionId)
      } else if (state.kind === "idle") {
        this.suspendedSessionStates.set(opencodeSessionId, state)
      }
      this.primarySessions.delete(opencodeSessionId)
      this.servingMessageIds.delete(opencodeSessionId)
      this.deps.onSessionSuspended?.(opencodeSessionId)
      await this.enqueueLifecycle(async () => {
        if (!this.hasActivePrimarySessions() && this.activeEphemeralTurns === 0) {
          await this.closeConnection()
        }
      })
    })
  }

  isClosed(): boolean {
    return this.closed
  }

  recordServingMessageIds(opencodeSessionId: string, messageIds: readonly string[]): void {
    if (this.closed) return
    const nextEpoch = (this.servingMessageEpochs.get(opencodeSessionId) ?? 0) + 1
    this.servingMessageEpochs.set(opencodeSessionId, nextEpoch)
    const activeTurn = this.activeTurnControls.get(opencodeSessionId)
    if (activeTurn) {
      const existing = this.servingMessageIds.get(opencodeSessionId) ?? new Set<string>()
      for (const id of messageIds) {
        existing.add(id)
      }
      this.servingMessageIds.set(opencodeSessionId, existing)
      return
    }
    this.servingMessageIds.set(opencodeSessionId, new Set(messageIds))
  }

  private recordInboxItemType(sessionID: string, inboxID: string, itemType: string): void {
    let map = this.inboxItemTypes.get(sessionID)
    if (!map) {
      map = new Map()
      this.inboxItemTypes.set(sessionID, map)
    }
    map.set(inboxID, itemType)
    if (map.size > 256) {
      const oldest = map.keys().next().value
      if (oldest !== undefined) map.delete(oldest)
    }
  }

  private markTurnAcceptedAndFlushSteer(opencodeSessionId: string | undefined): void {
    if (!opencodeSessionId) return
    const control = this.activeTurnControls.get(opencodeSessionId)
    if (control?.phase !== "prompting") return
    control.acceptedUpdate = true
    if (control.deferredSteers.size > 0 && !control.steered) {
      this.dispatchSteerCancel(control)
    }
  }

  handleInboxEvent(event: InboxSteerEvent): void {
    if (this.closed) return
    if (event.type === "session.inbox.cancelled") {
      this.activeTurnControls.get(event.sessionID)?.deferredSteers.delete(event.inboxID)
      this.inboxItemTypes.get(event.sessionID)?.delete(event.inboxID)
      return
    }
    if (event.type === "session.inbox.enqueued" && event.itemType !== undefined) {
      this.recordInboxItemType(event.sessionID, event.inboxID, event.itemType)
    }
    const knownType =
      event.type === "session.inbox.enqueued"
        ? event.itemType
        : this.inboxItemTypes.get(event.sessionID)?.get(event.inboxID)
    const isUserSteer =
      event.type === "session.inbox.enqueued"
        ? event.itemType === "user" && event.delivery === "steer"
        : event.delivery === "steer" && (knownType === undefined || knownType === "user")
    if (!isUserSteer) return
    if (this.servingMessageIds.get(event.sessionID)?.has(event.inboxID)) return

    const control = this.activeTurnControls.get(event.sessionID)
    if (!control || control.steered || control.permissionAbort.signal.aborted) return

    if (control.phase === "prompting" && control.acceptedUpdate) {
      this.dispatchSteerCancel(control)
      return
    }
    control.deferredSteers.add(event.inboxID)
  }

  private dispatchSteerCancel(control: ActiveTurnControl): void {
    if (
      control.steered ||
      control.permissionAbort.signal.aborted ||
      control.phase !== "prompting" ||
      !control.acceptedUpdate ||
      !control.acpSessionId
    ) {
      return
    }
    control.steered = true
    control.deferredSteers.clear()
    control.permissionAbort.abort()
  }

  private preparePermissionContext(
    acpSessionId: string,
    requestSignal?: AbortSignal,
  ): { readonly ctxInfo: SessionContextInfo | undefined; readonly combinedSignal: AbortSignal } {
    const rootId = this.resolveRootSessionId(acpSessionId)
    const rawCtx = this.acpContexts.get(acpSessionId) ?? this.acpContexts.get(rootId)
    const ctxInfo: SessionContextInfo | undefined = rawCtx
      ? { sessionId: rawCtx.sessionId, agent: rawCtx.agent, cwd: rawCtx.cwd }
      : undefined
    const isEphemeral = this.ephemeralAcpSessions.has(rootId)
    if (!isEphemeral) {
      this.markTurnAcceptedAndFlushSteer(ctxInfo?.sessionId)
    }
    return {
      ctxInfo,
      combinedSignal: this.combinePermissionSignal(isEphemeral ? undefined : ctxInfo?.sessionId, rootId, requestSignal),
    }
  }

  private combinePermissionSignal(
    opencodeSessionId: string | undefined,
    acpSessionId: string | undefined,
    requestSignal?: AbortSignal,
  ): AbortSignal {
    const turnSignal = opencodeSessionId
      ? this.activeTurnControls.get(opencodeSessionId)?.permissionAbort.signal
      : undefined
    const ephemeralSignal = acpSessionId ? this.ephemeralAbortSignals.get(acpSessionId) : undefined
    const signals: AbortSignal[] = [this.storeAbort.signal]
    if (turnSignal) signals.push(turnSignal)
    if (ephemeralSignal) signals.push(ephemeralSignal)
    if (requestSignal) signals.push(requestSignal)
    return signals.length === 1 ? this.storeAbort.signal : AbortSignal.any(signals)
  }

  async cancelActiveTurn(opencodeSessionId: string): Promise<void> {
    const control = this.activeTurnControls.get(opencodeSessionId)
    if (control) {
      control.deferredSteers.clear()
      control.permissionAbort.abort()
    }
    if (control?.phase === "prompting") return
    const state = this.primarySessions.get(opencodeSessionId)
    if (state?.kind !== "prompting") return
    const conn = this.connection
    if (!conn?.isAlive()) return
    await conn.context.notify("session/cancel", { sessionId: state.acpSessionId }).catch(() => {})
  }

  async retire(opencodeSessionId: string): Promise<void> {
    this.clearIdleTimer(opencodeSessionId)
    const control = this.activeTurnControls.get(opencodeSessionId)
    if (control) {
      control.deferredSteers.clear()
      control.permissionAbort.abort()
    }
    this.servingMessageIds.delete(opencodeSessionId)
    this.servingMessageEpochs.delete(opencodeSessionId)
    this.inboxItemTypes.delete(opencodeSessionId)
    const active = this.primarySessions.get(opencodeSessionId)
    if (active?.kind === "prompting" && this.connection?.isAlive()) {
      await this.connection.context.notify("session/cancel", { sessionId: active.acpSessionId }).catch(() => {})
    }
    await this.enqueueForSession(opencodeSessionId, async () => {
      const state = this.primarySessions.get(opencodeSessionId)
      if (state) {
        if (state.kind === "ready" || state.kind === "prompting") {
          if (state.kind === "prompting" && this.connection?.isAlive()) {
            await this.connection.context.notify("session/cancel", { sessionId: state.acpSessionId }).catch(() => {})
          }
          this.releaseAcpSession(state.acpSessionId)
        }
        this.primarySessions.delete(opencodeSessionId)
      }
      this.suspendedSessionStates.delete(opencodeSessionId)
      this.subagentMetadata.delete(opencodeSessionId)
      await this.deps.sessionIdCache?.delete(opencodeSessionId)
      await this.deps.sessionStateCache?.delete(opencodeSessionId)
      this.deps.onSessionRetired?.(opencodeSessionId)
      await this.enqueueLifecycle(async () => {
        if (!this.hasActivePrimarySessions() && this.activeEphemeralTurns === 0) {
          await this.closeConnection()
        }
      })
    })
  }

  async closeAll(): Promise<void> {
    this.closed = true
    this.storeAbort.abort()
    this.clearConnectionIdleTimer()
    for (const timer of this.idleTimers.values()) {
      clearTimeout(timer)
    }
    this.idleTimers.clear()
    for (const control of this.activeTurnControls.values()) {
      control.deferredSteers.clear()
      control.permissionAbort.abort()
    }
    this.activeTurnControls.clear()
    this.ephemeralAcpSessions.clear()
    this.ephemeralAbortSignals.clear()
    this.servingMessageIds.clear()
    this.servingMessageEpochs.clear()
    this.inboxItemTypes.clear()

    const retiredIds: string[] = []
    for (const [sessionId, state] of this.primarySessions.entries()) {
      if (state.kind === "prompting" && this.connection?.isAlive()) {
        await this.connection.context.notify("session/cancel", { sessionId: state.acpSessionId }).catch(() => {})
      }
      retiredIds.push(sessionId)
    }
    this.primarySessions.clear()
    this.suspendedSessionStates.clear()
    for (const sessionId of retiredIds) {
      this.deps.onSessionRetired?.(sessionId)
    }

    this.ephemeralListeners.clear()
    this.acpContexts.clear()
    this.childToParentSession.clear()
    this.subagentMetadata.clear()
    this.pendingObservedSizes.clear()
    this.pendingOpenedConfigs.clear()
    await this.closeConnection()
  }

  private toIdleState(
    state: Extract<PrimarySessionState, { readonly kind: "ready" | "prompting" }>,
  ): Extract<PrimarySessionState, { readonly kind: "idle" }> {
    return {
      kind: "idle",
      lastKnownAcpSessionId: state.acpSessionId,
      sentPromptCount: state.sentPromptCount,
      sentMessageCount: state.sentMessageCount,
      ...(state.lastUserFingerprint !== undefined ? { lastUserFingerprint: state.lastUserFingerprint } : {}),
      currentModelId: state.currentModelId,
      currentThoughtLevel: state.currentThoughtLevel,
      ...(state.defaultThoughtLevel !== undefined ? { defaultThoughtLevel: state.defaultThoughtLevel } : {}),
      configOptions: state.configOptions,
      legacyModels: state.legacyModels,
      usesLegacyModelMethod: state.usesLegacyModelMethod,
    }
  }

  private hasActivePrimarySessions(): boolean {
    for (const state of this.primarySessions.values()) {
      if (state.kind === "ready" || state.kind === "prompting") {
        return true
      }
    }
    return false
  }

  private hasInFlightTurns(): boolean {
    if (this.activeEphemeralTurns > 0) return true
    for (const state of this.primarySessions.values()) {
      if (state.kind === "prompting" || (state.kind === "ready" && state.pendingModelSelection)) {
        return true
      }
    }
    return false
  }

  private clearIdleTimer(opencodeSessionId: string): void {
    const existing = this.idleTimers.get(opencodeSessionId)
    if (existing !== undefined) {
      clearTimeout(existing)
      this.idleTimers.delete(opencodeSessionId)
    }
  }

  private clearConnectionIdleTimer(): void {
    if (this.connectionIdleTimer !== undefined) {
      clearTimeout(this.connectionIdleTimer)
      this.connectionIdleTimer = undefined
    }
  }

  private armConnectionIdleTimer(): void {
    if (this.closed || this.hasInFlightTurns() || !this.connection?.isAlive()) return
    this.clearConnectionIdleTimer()
    const timer = setTimeout(() => {
      this.connectionIdleTimer = undefined
      void this.suspendConnectionWhenIdle().catch(() => {})
    }, this.deps.server.idleTimeoutMs)
    if (typeof timer === "object" && timer !== null && "unref" in timer && typeof timer.unref === "function") {
      timer.unref()
    }
    this.connectionIdleTimer = timer
  }

  private async suspendConnectionWhenIdle(): Promise<void> {
    if (this.closed || this.hasInFlightTurns()) return
    const readySessionIds: string[] = []
    for (const [id, state] of this.primarySessions.entries()) {
      if (state.kind === "ready" && !state.pendingModelSelection) {
        readySessionIds.push(id)
      }
    }
    for (const id of readySessionIds) {
      await this.suspendIdle(id)
    }
    await this.enqueueLifecycle(async () => {
      if (!this.hasInFlightTurns() && !this.hasActivePrimarySessions()) {
        await this.closeConnection()
      }
    })
  }

  private enqueueLifecycle<T>(task: () => Promise<T>): Promise<T> {
    const run = this.lifecycleQueue.then(task)
    this.lifecycleQueue = run.then(
      () => undefined,
      () => undefined,
    )
    return run
  }

  private enqueueForSession<T>(opencodeSessionId: string, task: () => Promise<T>): Promise<T> {
    const previous = this.sessionQueues.get(opencodeSessionId) ?? Promise.resolve()
    const run = previous.then(task)
    const settled = run.then(
      () => undefined,
      () => undefined,
    )
    const tracked = settled.finally(() => {
      if (this.sessionQueues.get(opencodeSessionId) === tracked) {
        this.sessionQueues.delete(opencodeSessionId)
      }
    })
    this.sessionQueues.set(opencodeSessionId, tracked)
    return run
  }

  private async ensureConnection(signal?: AbortSignal): Promise<AcpProcessConnection> {
    if (this.closed) {
      throw new Error(`ACP session store for "${this.deps.server.id}" is closed`)
    }
    if (this.connection?.isAlive()) {
      return this.connection
    }
    if (this.connectPromise) {
      return this.connectPromise
    }

    this.connectPromise = startAcpProcess({
      server: this.deps.server,
      defaultCwd: this.deps.defaultCwd,
      baseEnv: this.deps.baseEnv,
      connectClient: this.deps.connectClient,
      ...(signal ? { signal } : {}),
      resolveCwd: (acpSessionId) => {
        const ctxInfo = this.acpContexts.get(acpSessionId)
        if (ctxInfo?.blockedCwdReason !== undefined) {
          throw new RequestError(-32602, ctxInfo.blockedCwdReason)
        }
        const rootId = this.resolveRootSessionId(acpSessionId)
        const rootInfo = this.acpContexts.get(rootId)
        if (rootInfo?.blockedCwdReason !== undefined) {
          throw new RequestError(-32602, rootInfo.blockedCwdReason)
        }
        return ctxInfo?.cwd ?? rootInfo?.cwd ?? this.deps.server.cwd ?? this.deps.defaultCwd
      },
      resolveQueueKey: (acpSessionId, update) => {
        if (update !== undefined) {
          this.registerDiscoveredChildSessions(acpSessionId, update)
        }
        return this.resolveRootSessionId(acpSessionId)
      },
      onPermissionRequest: async (request, signal) => {
        if (!this.deps.onPermissionRequest) return "reject"
        const { ctxInfo, combinedSignal } = this.preparePermissionContext(request.sessionId, signal)
        return this.deps.onPermissionRequest(request, ctxInfo, combinedSignal)
      },
      ...(this.deps.onAuthorizeOperation
        ? {
            onAuthorizeOperation: async (request) => {
              const { ctxInfo, combinedSignal } = this.preparePermissionContext(request.sessionId, request.signal)
              await this.deps.onAuthorizeOperation?.({ ...request, signal: combinedSignal }, ctxInfo)
            },
          }
        : {}),
      onSessionUpdate: async (acpSessionId, update) => {
        await this.routeSessionUpdate(acpSessionId, update)
      },
      onDisconnect: () => {
        this.handleProcessDisconnect()
      },
    })
      .then((conn) => {
        this.connection = conn
        return conn
      })
      .finally(() => {
        this.connectPromise = undefined
      })

    return this.connectPromise
  }

  private handleProcessDisconnect(): void {
    this.connection = undefined
    this.clearConnectionIdleTimer()
    for (const [opencodeId, state] of this.primarySessions.entries()) {
      if (state.kind === "ready" || state.kind === "prompting") {
        this.releaseAcpSession(state.acpSessionId)
        this.primarySessions.set(opencodeId, this.toIdleState(state))
      }
    }
  }

  private async closeConnection(): Promise<void> {
    this.clearConnectionIdleTimer()
    const pending = this.connectPromise
    const conn = this.connection
    this.connection = undefined
    this.pendingObservedSizes.clear()
    this.pendingOpenedConfigs.clear()
    if (pending) {
      const resolved = await pending.catch(() => undefined)
      if (resolved) {
        await resolved.close().catch(() => {})
      }
    }
    if (conn) {
      await conn.close().catch(() => {})
    }
  }

  private async runModelDiscovery(options: {
    readonly force: boolean
    readonly keepWarm: boolean
  }): Promise<readonly ModelConfig[]> {
    if (this.closed) {
      throw new Error(`ACP session store for "${this.deps.server.id}" is closed`)
    }
    if (!options.force && this.syncedLiveModels && (!options.keepWarm || this.connection?.isAlive())) {
      return [...this.lastDiscoveredModels]
    }

    const timeoutMs = this.deps.discoveryTimeoutMs ?? DEFAULT_DISCOVERY_TIMEOUT_MS
    const discoveryAbort = new AbortController()
    const combinedSignal = AbortSignal.any([this.storeAbort.signal, discoveryAbort.signal])
    let rejectListener: (() => void) | undefined

    const abortPromise = new Promise<never>((_resolve, reject) => {
      const onAbort = () => {
        reject(
          combinedSignal.reason instanceof Error
            ? combinedSignal.reason
            : new Error(`ACP model discovery timed out after ${timeoutMs}ms`),
        )
      }
      if (combinedSignal.aborted) {
        onAbort()
        return
      }
      rejectListener = onAbort
      combinedSignal.addEventListener("abort", onAbort, { once: true })
    })

    const timer = setTimeout(() => {
      discoveryAbort.abort(new Error(`ACP model discovery timed out after ${timeoutMs}ms`))
    }, timeoutMs)
    if (typeof timer === "object" && timer !== null && "unref" in timer && typeof timer.unref === "function") {
      timer.unref()
    }

    try {
      const conn = await Promise.race([this.ensureConnection(combinedSignal), abortPromise])
      const cwd = this.deps.server.cwd ?? this.deps.defaultCwd
      const rawNew = await Promise.race([conn.context.request("session/new", { cwd, mcpServers: [] }), abortPromise])
      const created = decodeNewOrLoadSessionResponse(rawNew)
      if (created.sessionId) {
        await Promise.race([conn.drainUpdates(created.sessionId), abortPromise])
      }
      const pendingSize = this.takePendingObservedSize(created.sessionId)
      const drainedConfigs = this.takePendingOpenedConfigs(created.sessionId)
      const selection = resolveSessionSelectionState({
        configOptions: drainedConfigs ?? created.configOptions ?? [],
        models: created.models,
        preferredModelConfigId: this.deps.server.modelConfigOptionId,
      })
      await this.deps.onAuthStateChange?.(undefined)
      await this.reportDiscoveredModels(selection.discoveredModels, {
        ...(selection.currentModelId !== undefined ? { modelId: selection.currentModelId } : {}),
        ...(pendingSize !== undefined ? { size: pendingSize } : {}),
      })
      this.syncedLiveModels = true
      if (created.sessionId) {
        await Promise.race([
          conn.context.request("session/close", { sessionId: created.sessionId }).catch(() => {}),
          abortPromise,
        ]).catch(() => {})
      }
      return this.lastDiscoveredModels.length > 0 ? [...this.lastDiscoveredModels] : selection.discoveredModels
    } catch (error) {
      const authMessage = isAuthRequiredError(error)
      if (authMessage !== undefined) {
        await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
      }
      throw error
    } finally {
      clearTimeout(timer)
      if (rejectListener) {
        combinedSignal.removeEventListener("abort", rejectListener)
      }
      if (!this.hasActivePrimarySessions() && this.activeEphemeralTurns === 0) {
        if (options.keepWarm && this.connection?.isAlive() && !this.closed) {
          this.armConnectionIdleTimer()
        } else {
          await this.closeConnection()
        }
      }
    }
  }

  private resolveRootSessionId(acpSessionId: string): string {
    let current = acpSessionId
    const visited = new Set<string>([current])
    while (true) {
      const parent = this.childToParentSession.get(current)
      if (!parent || visited.has(parent)) {
        return current
      }
      visited.add(parent)
      current = parent
    }
  }

  private isSessionDescendant(candidateId: string, ancestorId: string): boolean {
    let current = candidateId
    const visited = new Set<string>([current])
    while (true) {
      const parent = this.childToParentSession.get(current)
      if (!parent) return false
      if (parent === ancestorId) return true
      if (visited.has(parent)) return false
      visited.add(parent)
      current = parent
    }
  }

  private releaseAcpSession(acpSessionId: string): void {
    this.acpContexts.delete(acpSessionId)
    this.pendingObservedSizes.delete(acpSessionId)
    this.pendingOpenedConfigs.delete(acpSessionId)
    this.connection?.releaseSessionTerminals(acpSessionId)
    const descendants: string[] = []
    for (const childId of this.childToParentSession.keys()) {
      if (this.isSessionDescendant(childId, acpSessionId)) {
        descendants.push(childId)
      }
    }
    for (const childId of descendants) {
      this.childToParentSession.delete(childId)
      this.acpContexts.delete(childId)
      this.connection?.releaseSessionTerminals(childId)
    }
  }

  private recordSubagentMetadata(
    opencodeSessionId: string,
    childId: string,
    metadata?: { readonly title?: string | null; readonly description?: string | null },
  ): void {
    if (!metadata) return
    const nextTitle = metadata.title != null && metadata.title.trim().length > 0 ? metadata.title : undefined
    const nextDescription =
      metadata.description != null && metadata.description.trim().length > 0 ? metadata.description : undefined
    if (nextTitle === undefined && nextDescription === undefined) return

    let byChild = this.subagentMetadata.get(opencodeSessionId)
    if (!byChild) {
      byChild = new Map()
      this.subagentMetadata.set(opencodeSessionId, byChild)
    }
    const prev = byChild.get(childId)
    byChild.set(childId, {
      ...(nextTitle !== undefined ? { title: nextTitle } : prev?.title !== undefined ? { title: prev.title } : {}),
      ...(nextDescription !== undefined
        ? { description: nextDescription }
        : prev?.description !== undefined
          ? { description: prev.description }
          : {}),
    })
  }

  private linkChildSession(
    parentAcpSessionId: string,
    childId: string,
    childCwd?: string | null,
    metadata?: { readonly title?: string | null; readonly description?: string | null },
  ): void {
    if (childId.length === 0 || childId === parentAcpSessionId) return
    if (this.isSessionDescendant(parentAcpSessionId, childId)) return

    const existingParent = this.childToParentSession.get(childId)
    if (!existingParent) {
      this.childToParentSession.set(childId, parentAcpSessionId)
    }

    const rootId = this.resolveRootSessionId(parentAcpSessionId)
    const parentContext = this.acpContexts.get(parentAcpSessionId) ?? this.acpContexts.get(rootId)
    if (!parentContext) return

    this.recordSubagentMetadata(parentContext.sessionId, childId, metadata)

    const prevChildContext = this.acpContexts.get(childId)
    let resolvedCwd = prevChildContext?.cwd ?? parentContext.cwd
    let blockedCwdReason = prevChildContext?.blockedCwdReason

    if (childCwd === null) {
      resolvedCwd = parentContext.cwd
      blockedCwdReason = parentContext.blockedCwdReason
    } else if (childCwd !== undefined && childCwd.length > 0) {
      try {
        resolvedCwd = resolveContainedPath({
          rootCwd: parentContext.cwd,
          requestedPath: childCwd,
          allowOutsideCwd: this.deps.server.allowOutsideCwd,
        })
        blockedCwdReason = parentContext.blockedCwdReason
      } catch (error) {
        resolvedCwd = parentContext.cwd
        blockedCwdReason =
          error instanceof Error
            ? error.message
            : `Subagent cwd "${childCwd}" escapes workspace root "${parentContext.cwd}"`
      }
    } else if (!prevChildContext) {
      blockedCwdReason = parentContext.blockedCwdReason
    }

    this.acpContexts.set(childId, {
      sessionId: parentContext.sessionId,
      agent: parentContext.agent,
      cwd: resolvedCwd,
      ...(blockedCwdReason !== undefined ? { blockedCwdReason } : {}),
    })
  }

  private registerDiscoveredChildSessions(parentAcpSessionId: string, update: unknown): void {
    const subagentUpdate = decodeSubagentDiscoveryUpdate(update)
    if (subagentUpdate._tag === "Some") {
      this.linkChildSession(parentAcpSessionId, subagentUpdate.value.sessionId, subagentUpdate.value.cwd, {
        title: subagentUpdate.value.title,
        description: subagentUpdate.value.description,
      })
      return
    }

    const toolUpdate = decodeToolCallChildDiscovery(update)
    if (toolUpdate._tag === "Some") {
      if (toolUpdate.value.content) {
        for (const item of toolUpdate.value.content) {
          if (item.type === "session" && "sessionId" in item && typeof item.sessionId === "string") {
            this.linkChildSession(parentAcpSessionId, item.sessionId)
          }
        }
      }
      const meta = toolUpdate.value._meta
      if (meta && "child_session_id" in meta && typeof meta.child_session_id === "string") {
        this.linkChildSession(parentAcpSessionId, meta.child_session_id)
      }
    }
  }

  private enqueueModelsReport(task: () => Promise<void>): Promise<void> {
    const run = this.modelsReportChain.then(task)
    this.modelsReportChain = run.then(
      () => undefined,
      () => undefined,
    )
    return run
  }

  private recordPendingObservedSize(acpSessionId: string, rawSize: number | null | undefined): void {
    const observedSize = parsePositiveIntSize(rawSize)
    if (observedSize === undefined) return
    if (!this.pendingObservedSizes.has(acpSessionId) && this.pendingObservedSizes.size >= MAX_PENDING_OBSERVED_SIZES) {
      const oldestKey = this.pendingObservedSizes.keys().next().value
      if (oldestKey !== undefined) {
        this.pendingObservedSizes.delete(oldestKey)
      }
    }
    this.pendingObservedSizes.set(acpSessionId, observedSize)
  }

  private takePendingObservedSize(acpSessionId: string | undefined): number | undefined {
    if (!acpSessionId) return undefined
    const size = this.pendingObservedSizes.get(acpSessionId)
    this.pendingObservedSizes.delete(acpSessionId)
    return size
  }

  private recordPendingOpenedConfigs(acpSessionId: string, options: readonly DecodedConfigOption[]): void {
    if (!this.pendingOpenedConfigs.has(acpSessionId) && this.pendingOpenedConfigs.size >= MAX_PENDING_OBSERVED_SIZES) {
      const oldestKey = this.pendingOpenedConfigs.keys().next().value
      if (oldestKey !== undefined) {
        this.pendingOpenedConfigs.delete(oldestKey)
      }
    }
    this.pendingOpenedConfigs.set(acpSessionId, options)
  }

  private takePendingOpenedConfigs(acpSessionId: string | undefined): readonly DecodedConfigOption[] | undefined {
    if (!acpSessionId) return undefined
    const options = this.pendingOpenedConfigs.get(acpSessionId)
    this.pendingOpenedConfigs.delete(acpSessionId)
    return options
  }

  private async commitDiscoveredModels(nextModels: readonly ModelConfig[]): Promise<void> {
    if (modelsEqual(this.lastDiscoveredModels, nextModels)) return
    const persisted = await this.deps.onModelsDiscovered?.(nextModels)
    const effective = persisted && persisted.length > 0 ? persisted : nextModels
    for (const model of effective) {
      if (model.contextLimit !== undefined && model.contextLimit > 0) {
        this.knownContextLimits.set(model.id, model.contextLimit)
      }
    }
    this.lastDiscoveredModels = [...effective]
  }

  private async applyObservedUsageSize(targetModelId: string, observedSize: number): Promise<void> {
    if (targetModelId === "default" && !this.lastDiscoveredModels.some((model) => model.id === "default")) {
      return
    }

    const baseModels: readonly ModelConfig[] =
      this.lastDiscoveredModels.length > 0
        ? this.lastDiscoveredModels
        : this.deps.server.models.every((model) => model.id === "default")
          ? []
          : this.deps.server.models
    const matchIndex = baseModels.findIndex((model) => model.id === targetModelId)

    if (
      matchIndex >= 0 &&
      baseModels[matchIndex]?.contextLimit === observedSize &&
      this.lastDiscoveredModels.length > 0
    ) {
      return
    }

    this.knownContextLimits.set(targetModelId, observedSize)
    const updatedModels: ModelConfig[] =
      matchIndex >= 0
        ? baseModels.map((model, index) => (index === matchIndex ? { ...model, contextLimit: observedSize } : model))
        : [...baseModels, { id: targetModelId, name: targetModelId, contextLimit: observedSize }]

    await this.commitDiscoveredModels(updatedModels)
  }

  private handleUsageSizeUpdate(modelId: string | undefined, rawSize: number | null | undefined): Promise<void> {
    const observedSize = parsePositiveIntSize(rawSize)
    if (observedSize === undefined) return Promise.resolve()
    const targetModelId = modelId && modelId.length > 0 ? modelId : undefined
    if (!targetModelId) return Promise.resolve()

    return this.enqueueModelsReport(() => this.applyObservedUsageSize(targetModelId, observedSize))
  }

  private async routeSessionUpdate(acpSessionId: string, update: unknown): Promise<void> {
    this.registerDiscoveredChildSessions(acpSessionId, update)
    const rootAcpSessionId = this.resolveRootSessionId(acpSessionId)
    const sourceSessionId = acpSessionId !== rootAcpSessionId ? acpSessionId : undefined

    const configUpdate = sourceSessionId === undefined ? decodeConfigOptionUpdate(update) : { _tag: "None" as const }
    const usageSizeUpdate = sourceSessionId === undefined ? decodeUsageSizeUpdate(update) : { _tag: "None" as const }

    const ephemeral = this.ephemeralListeners.get(rootAcpSessionId)
    if (ephemeral) {
      if (configUpdate._tag === "Some") {
        const nextModel = findModelConfigOption(configUpdate.value.configOptions, this.deps.server.modelConfigOptionId)
        if (nextModel?.currentValue) {
          ephemeral.modelId = nextModel.currentValue
        }
      }
      ephemeral.onUpdate(update, sourceSessionId)
      if (configUpdate._tag === "Some") {
        await this.handleDiscoveredConfigOptions(configUpdate.value.configOptions)
      }
      if (usageSizeUpdate._tag === "Some") {
        await this.handleUsageSizeUpdate(ephemeral.modelId, usageSizeUpdate.value.size)
      }
      return
    }

    for (const [opencodeId, state] of this.primarySessions.entries()) {
      if (state.kind === "prompting" && state.acpSessionId === rootAcpSessionId) {
        this.markTurnAcceptedAndFlushSteer(opencodeId)
        let updatedModelId = state.currentModelId
        if (configUpdate._tag === "Some") {
          const nextModel = findModelConfigOption(
            configUpdate.value.configOptions,
            this.deps.server.modelConfigOptionId,
          )
          const nextThought = findThoughtConfigOption(configUpdate.value.configOptions)
          updatedModelId = nextModel?.currentValue ?? state.currentModelId
          this.primarySessions.set(opencodeId, {
            ...state,
            configOptions: configUpdate.value.configOptions,
            currentModelId: updatedModelId,
            currentThoughtLevel: nextThought?.currentValue ?? state.currentThoughtLevel,
          })
        }
        state.onUpdate(update, sourceSessionId)
        if (configUpdate._tag === "Some") {
          await this.handleDiscoveredConfigOptions(configUpdate.value.configOptions)
        }
        if (usageSizeUpdate._tag === "Some") {
          await this.handleUsageSizeUpdate(updatedModelId ?? state.requestedModelId, usageSizeUpdate.value.size)
        }
        return
      }
      if (state.kind === "ready" && state.acpSessionId === rootAcpSessionId && sourceSessionId === undefined) {
        let updatedModelId = state.currentModelId
        if (configUpdate._tag === "Some") {
          const nextModel = findModelConfigOption(
            configUpdate.value.configOptions,
            this.deps.server.modelConfigOptionId,
          )
          const nextThought = findThoughtConfigOption(configUpdate.value.configOptions)
          updatedModelId = nextModel?.currentValue ?? state.currentModelId
          this.primarySessions.set(opencodeId, {
            ...state,
            configOptions: configUpdate.value.configOptions,
            currentModelId: updatedModelId,
            currentThoughtLevel: nextThought?.currentValue ?? state.currentThoughtLevel,
          })
          await this.handleDiscoveredConfigOptions(configUpdate.value.configOptions)
        }
        if (usageSizeUpdate._tag === "Some") {
          if (state.pendingModelSelection) {
            this.recordPendingObservedSize(rootAcpSessionId, usageSizeUpdate.value.size)
          } else {
            await this.handleUsageSizeUpdate(updatedModelId, usageSizeUpdate.value.size)
          }
        }
        if (configUpdate._tag === "Some" || usageSizeUpdate._tag === "Some") {
          return
        }
      }
    }

    if (usageSizeUpdate._tag === "Some" && sourceSessionId === undefined) {
      this.recordPendingObservedSize(rootAcpSessionId, usageSizeUpdate.value.size)
    }
    if (configUpdate._tag === "Some") {
      this.recordPendingOpenedConfigs(rootAcpSessionId, configUpdate.value.configOptions)
      await this.handleDiscoveredConfigOptions(configUpdate.value.configOptions)
    }
  }

  private reportDiscoveredModels(
    discovered: readonly ModelConfig[],
    observedLimit?: { readonly modelId?: string; readonly size?: number },
  ): Promise<void> {
    const validObservedSize = parsePositiveIntSize(observedLimit?.size)
    const observedModelId =
      validObservedSize !== undefined && observedLimit?.modelId && observedLimit.modelId.length > 0
        ? observedLimit.modelId
        : undefined

    if (discovered.length === 0 && observedModelId === undefined) return Promise.resolve()

    return this.enqueueModelsReport(async () => {
      if (discovered.length === 0) {
        if (observedModelId && validObservedSize !== undefined) {
          await this.applyObservedUsageSize(observedModelId, validObservedSize)
        }
        return
      }

      if (
        observedModelId &&
        validObservedSize !== undefined &&
        (observedModelId !== "default" || discovered.some((model) => model.id === "default"))
      ) {
        this.knownContextLimits.set(observedModelId, validObservedSize)
      }

      const merged: ModelConfig[] = discovered.map((model) => {
        if (model.contextLimit !== undefined && model.contextLimit > 0) {
          this.knownContextLimits.set(model.id, model.contextLimit)
          return model
        }
        const knownLimit = this.knownContextLimits.get(model.id)
        return knownLimit !== undefined && knownLimit > 0 ? { ...model, contextLimit: knownLimit } : model
      })
      await this.commitDiscoveredModels(merged)
    })
  }

  private async handleDiscoveredConfigOptions(options: readonly DecodedConfigOption[]): Promise<void> {
    const discovered = extractModelsFromConfigOptions(options, this.deps.server.modelConfigOptionId)
    await this.reportDiscoveredModels(discovered)
  }

  private async openOrResumePrimarySession(input: {
    readonly conn: AcpProcessConnection
    readonly opencodeSessionId: string
    readonly cwd: string
    readonly agent: string
    readonly prompt: LanguageModelV3Prompt
    readonly totalUserMessages: number
    readonly signal?: AbortSignal
  }): Promise<OpenedPrimarySession> {
    let existing = this.primarySessions.get(input.opencodeSessionId)
    if (!existing) {
      const suspended = this.suspendedSessionStates.get(input.opencodeSessionId)
      if (suspended) {
        existing = suspended
        this.primarySessions.set(input.opencodeSessionId, existing)
      } else {
        const persistedState = await raceWithAbort(
          this.deps.sessionStateCache?.get(input.opencodeSessionId) ?? Promise.resolve(undefined),
          input.signal,
        )
        const cachedAcpId =
          persistedState?.acpSessionId ??
          (await raceWithAbort(
            this.deps.sessionIdCache?.get(input.opencodeSessionId) ?? Promise.resolve(undefined),
            input.signal,
          ))
        existing = {
          kind: "idle",
          ...(cachedAcpId !== undefined ? { lastKnownAcpSessionId: cachedAcpId } : {}),
          sentPromptCount: persistedState?.sentPromptCount ?? 0,
          ...(persistedState !== undefined ? { sentMessageCount: persistedState.sentMessageCount } : {}),
          ...(persistedState?.lastUserFingerprint !== undefined
            ? { lastUserFingerprint: persistedState.lastUserFingerprint }
            : {}),
          configOptions: [],
          legacyModels: [],
          usesLegacyModelMethod: false,
        }
        this.primarySessions.set(input.opencodeSessionId, existing)
      }
    }

    const currentFingerprint = computeUserFingerprint(input.prompt, existing.sentPromptCount)
    const historyRewound =
      existing.sentPromptCount > 0 &&
      (input.totalUserMessages < existing.sentPromptCount ||
        (existing.lastUserFingerprint !== undefined && currentFingerprint !== existing.lastUserFingerprint))
    const cwdChanged = existing.kind === "ready" && existing.cwd !== input.cwd

    if (existing.kind === "ready" && !historyRewound && !cwdChanged) {
      return {
        acpSessionId: existing.acpSessionId,
        createdNew: false,
        sentPromptCount: existing.sentPromptCount,
        ...(existing.sentMessageCount !== undefined ? { sentMessageCount: existing.sentMessageCount } : {}),
        ...(existing.lastUserFingerprint !== undefined ? { lastUserFingerprint: existing.lastUserFingerprint } : {}),
        currentModelId: existing.currentModelId,
        currentThoughtLevel: existing.currentThoughtLevel,
        ...(existing.defaultThoughtLevel !== undefined ? { defaultThoughtLevel: existing.defaultThoughtLevel } : {}),
        configOptions: existing.configOptions,
        legacyModels: existing.legacyModels,
        usesLegacyModelMethod: existing.usesLegacyModelMethod,
        discoveredModels: [],
      }
    }

    if (existing.kind === "ready" && (historyRewound || cwdChanged)) {
      this.releaseAcpSession(existing.acpSessionId)
    }

    if (
      !historyRewound &&
      existing.kind === "idle" &&
      existing.lastKnownAcpSessionId &&
      input.conn.agentCapabilities.loadSession
    ) {
      try {
        const rawLoad = await raceWithAbort(
          input.conn.context.request("session/load", {
            sessionId: existing.lastKnownAcpSessionId,
            cwd: input.cwd,
            mcpServers: [],
          }),
          input.signal,
        )
        const loaded = decodeNewOrLoadSessionResponse(rawLoad)
        const acpSessionId = loaded.sessionId ?? existing.lastKnownAcpSessionId
        if (acpSessionId) {
          await raceWithAbort(input.conn.drainUpdates(acpSessionId), input.signal)
        }
        const observedContextSize = this.takePendingObservedSize(acpSessionId)
        const drainedConfigs = this.takePendingOpenedConfigs(acpSessionId)
        const configOptions =
          drainedConfigs ??
          (loaded.configOptions && loaded.configOptions.length > 0 ? loaded.configOptions : existing.configOptions)
        const selection = resolveSessionSelectionState({
          configOptions,
          models: loaded.models,
          preferredModelConfigId: this.deps.server.modelConfigOptionId,
          previousModelId: existing.currentModelId,
          previousThoughtLevel: existing.currentThoughtLevel,
          previousLegacyModels: existing.legacyModels,
          previousUsesLegacy: existing.usesLegacyModelMethod,
        })
        const hasExactCounts = existing.sentPromptCount > 0 || existing.sentMessageCount !== undefined
        const restoredPromptCount = hasExactCounts
          ? existing.sentPromptCount
          : input.totalUserMessages > 0
            ? Math.max(0, input.totalUserMessages - 1)
            : 0
        const restoredFingerprint =
          existing.lastUserFingerprint ?? computeUserFingerprint(input.prompt, restoredPromptCount)
        const defaultThoughtLevel =
          existing.defaultThoughtLevel ??
          findThoughtConfigOption(configOptions)?.currentValue ??
          selection.currentThoughtLevel
        return {
          acpSessionId,
          createdNew: false,
          sentPromptCount: restoredPromptCount,
          ...(hasExactCounts && existing.sentMessageCount !== undefined
            ? { sentMessageCount: existing.sentMessageCount }
            : {}),
          ...(restoredFingerprint !== undefined ? { lastUserFingerprint: restoredFingerprint } : {}),
          currentModelId: selection.currentModelId,
          currentThoughtLevel: selection.currentThoughtLevel,
          ...(defaultThoughtLevel !== undefined ? { defaultThoughtLevel } : {}),
          configOptions,
          legacyModels: selection.legacyModels,
          usesLegacyModelMethod: selection.usesLegacyModelMethod,
          discoveredModels: selection.discoveredModels,
          ...(observedContextSize !== undefined ? { observedContextSize } : {}),
        }
      } catch (error) {
        if (input.signal?.aborted) {
          throw error
        }
        const authMessage = isAuthRequiredError(error)
        if (authMessage !== undefined) {
          await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
          throw error
        }
      }
    }

    const sessionNewPromise = input.conn.context.request("session/new", {
      cwd: input.cwd,
      mcpServers: [],
    })
    let abortedDuringNew = false
    void sessionNewPromise
      .then((raw) => {
        if (!abortedDuringNew) return
        const lateCreated = decodeNewOrLoadSessionResponse(raw)
        if (lateCreated.sessionId && input.conn.isAlive() && !this.closed) {
          void input.conn.context.request("session/close", { sessionId: lateCreated.sessionId }).catch(() => {})
        }
      })
      .catch(() => {})

    let rawNew: unknown
    try {
      rawNew = await raceWithAbort(sessionNewPromise, input.signal)
    } catch (error) {
      abortedDuringNew = true
      throw error
    }

    const created = decodeNewOrLoadSessionResponse(rawNew)
    if (!created.sessionId) {
      throw new Error("ACP session/new response did not include sessionId")
    }
    await raceWithAbort(input.conn.drainUpdates(created.sessionId), input.signal)
    const observedContextSize = this.takePendingObservedSize(created.sessionId)
    const drainedConfigs = this.takePendingOpenedConfigs(created.sessionId)
    const configOptions = drainedConfigs ?? created.configOptions ?? []
    const selection = resolveSessionSelectionState({
      configOptions,
      models: created.models,
      preferredModelConfigId: this.deps.server.modelConfigOptionId,
    })
    return {
      acpSessionId: created.sessionId,
      createdNew: true,
      sentPromptCount: 0,
      sentMessageCount: 0,
      currentModelId: selection.currentModelId,
      currentThoughtLevel: selection.currentThoughtLevel,
      ...(selection.currentThoughtLevel !== undefined ? { defaultThoughtLevel: selection.currentThoughtLevel } : {}),
      configOptions,
      legacyModels: selection.legacyModels,
      usesLegacyModelMethod: selection.usesLegacyModelMethod,
      discoveredModels: selection.discoveredModels,
      ...(observedContextSize !== undefined ? { observedContextSize } : {}),
    }
  }

  private async setSessionConfigValue(input: {
    readonly conn: AcpProcessConnection
    readonly acpSessionId: string
    readonly configId: string
    readonly value: string
    readonly configOptions: readonly DecodedConfigOption[]
  }): Promise<readonly DecodedConfigOption[] | undefined> {
    const updated = await input.conn.context.request("session/set_config_option", {
      sessionId: input.acpSessionId,
      configId: input.configId,
      value: input.value,
    })
    if (typeof updated === "object" && updated !== null && "configOptions" in updated) {
      const parsed = Schema.decodeUnknownOption(Schema.Array(ConfigOptionSchema))(updated.configOptions)
      if (parsed._tag === "Some") {
        await this.handleDiscoveredConfigOptions(parsed.value)
        return parsed.value
      }
    }
    return undefined
  }

  private async applyModelSelection(input: {
    readonly conn: AcpProcessConnection
    readonly acpSessionId: string
    readonly modelId: string
    readonly thoughtLevel?: string
    readonly currentModelId?: string
    readonly currentThoughtLevel?: string
    readonly defaultThoughtLevel?: string
    readonly configOptions: readonly DecodedConfigOption[]
    readonly usesLegacyModelMethod: boolean
    readonly getLatestConfigOptions?: () => readonly DecodedConfigOption[] | undefined
  }): Promise<{
    readonly currentModelId?: string
    readonly currentThoughtLevel?: string
    readonly defaultThoughtLevel?: string
    readonly configOptions: readonly DecodedConfigOption[]
  }> {
    let activeConfigOptions = input.configOptions
    let modelOption = findModelConfigOption(activeConfigOptions, this.deps.server.modelConfigOptionId)
    let thoughtOption = findThoughtConfigOption(activeConfigOptions)
    let activeModelId = input.currentModelId ?? modelOption?.currentValue
    let activeThoughtLevel = input.currentThoughtLevel ?? thoughtOption?.currentValue
    let baselineThoughtLevel = input.defaultThoughtLevel ?? thoughtOption?.currentValue

    const syncAfterDrain = async (
      preDrainConfig: readonly DecodedConfigOption[] | undefined,
      fallbackConfig?: readonly DecodedConfigOption[],
    ) => {
      await input.conn.drainUpdates(input.acpSessionId)
      const postDrainConfig = input.getLatestConfigOptions?.()
      const notifiedEphemeral = this.takePendingOpenedConfigs(input.acpSessionId)
      const notifiedConfig = notifiedEphemeral ?? (postDrainConfig !== preDrainConfig ? postDrainConfig : undefined)
      const validFallback = fallbackConfig && fallbackConfig.length > 0 ? fallbackConfig : undefined
      const latestConfig = notifiedConfig ?? validFallback ?? postDrainConfig
      if (latestConfig && latestConfig.length > 0) {
        activeConfigOptions = latestConfig
        modelOption = findModelConfigOption(activeConfigOptions, this.deps.server.modelConfigOptionId)
        thoughtOption = findThoughtConfigOption(activeConfigOptions)
      }
    }

    if (input.modelId && input.modelId !== "default" && input.modelId !== activeModelId) {
      const modelConfigId = modelOption ? getConfigOptionId(modelOption) : undefined
      if (modelOption && modelConfigId) {
        if (modelOption.currentValue !== input.modelId) {
          try {
            const preDrain = input.getLatestConfigOptions?.()
            const nextConfig = await this.setSessionConfigValue({
              conn: input.conn,
              acpSessionId: input.acpSessionId,
              configId: modelConfigId,
              value: input.modelId,
              configOptions: activeConfigOptions,
            })
            await syncAfterDrain(preDrain, nextConfig)
            activeModelId = modelOption?.currentValue ?? input.modelId
            activeThoughtLevel = thoughtOption?.currentValue ?? activeThoughtLevel
            baselineThoughtLevel = thoughtOption?.currentValue ?? baselineThoughtLevel
          } catch (error) {
            if (isAuthRequiredError(error) !== undefined || !isMethodNotFoundError(error)) {
              throw error
            }
          }
        } else {
          activeModelId = modelOption.currentValue
        }
      } else if (input.usesLegacyModelMethod) {
        try {
          const preDrain = input.getLatestConfigOptions?.()
          await input.conn.context.request("session/set_model", {
            sessionId: input.acpSessionId,
            modelId: input.modelId,
          })
          await syncAfterDrain(preDrain)
          activeModelId = input.modelId
          activeThoughtLevel = thoughtOption?.currentValue ?? activeThoughtLevel
          baselineThoughtLevel = thoughtOption?.currentValue ?? baselineThoughtLevel
        } catch (error) {
          if (isAuthRequiredError(error) !== undefined || !isMethodNotFoundError(error)) {
            throw error
          }
        }
      }
    }

    const thoughtConfigId = thoughtOption ? getConfigOptionId(thoughtOption) : undefined
    const desiredThoughtLevel =
      input.thoughtLevel !== undefined && input.thoughtLevel.length > 0 ? input.thoughtLevel : baselineThoughtLevel
    if (
      thoughtOption &&
      thoughtConfigId &&
      desiredThoughtLevel !== undefined &&
      desiredThoughtLevel !== activeThoughtLevel
    ) {
      const validLevels = extractUniqueOptionValues(thoughtOption)
      if (validLevels.includes(desiredThoughtLevel)) {
        try {
          const preDrain = input.getLatestConfigOptions?.()
          const nextConfig = await this.setSessionConfigValue({
            conn: input.conn,
            acpSessionId: input.acpSessionId,
            configId: thoughtConfigId,
            value: desiredThoughtLevel,
            configOptions: activeConfigOptions,
          })
          await syncAfterDrain(preDrain, nextConfig)
          activeThoughtLevel = thoughtOption?.currentValue ?? desiredThoughtLevel
        } catch (error) {
          if (isAuthRequiredError(error) !== undefined) {
            throw error
          }
        }
      }
    }

    return {
      currentModelId: activeModelId,
      currentThoughtLevel: activeThoughtLevel,
      ...(baselineThoughtLevel !== undefined ? { defaultThoughtLevel: baselineThoughtLevel } : {}),
      configOptions: activeConfigOptions,
    }
  }

  private async requestPromptWithCancelGrace(input: {
    readonly conn: AcpProcessConnection
    readonly acpSessionId: string
    readonly blocks: readonly AcpContentBlock[]
    readonly signal?: AbortSignal
  }): Promise<PromptTurnResult> {
    const graceMs = this.deps.cancelGraceMs ?? DEFAULT_CANCEL_GRACE_MS
    let graceTimer: ReturnType<typeof setTimeout> | undefined
    let onAbort: (() => void) | undefined

    const promptPromise = input.conn.context.request("session/prompt", {
      sessionId: input.acpSessionId,
      prompt: input.blocks,
    })
    void promptPromise.catch(() => {})

    const timeoutPromise = new Promise<never>((_resolve, reject) => {
      const startGrace = () => {
        void input.conn.context.notify("session/cancel", { sessionId: input.acpSessionId }).catch(() => {})
        if (graceTimer !== undefined) return
        graceTimer = setTimeout(() => {
          reject(new CancelTimeoutError(`ACP session "${input.acpSessionId}" did not finish after cancel`))
        }, graceMs)
        if (
          typeof graceTimer === "object" &&
          graceTimer !== null &&
          "unref" in graceTimer &&
          typeof graceTimer.unref === "function"
        ) {
          graceTimer.unref()
        }
      }

      if (input.signal?.aborted) {
        startGrace()
        return
      }
      if (input.signal) {
        onAbort = startGrace
        input.signal.addEventListener("abort", onAbort, { once: true })
      }
    })

    try {
      const raw = await (input.signal ? Promise.race([promptPromise, timeoutPromise]) : promptPromise)
      await input.conn.drainUpdates(input.acpSessionId)
      const decoded = decodePromptResponse(raw)
      const usage = normalizePromptUsage(decoded.usage)
      return {
        stopReason: decoded.stopReason,
        ...(usage !== undefined ? { usage } : {}),
      }
    } catch (error) {
      if (input.signal?.aborted && !(error instanceof CancelTimeoutError) && isRequestCancelledError(error)) {
        await input.conn.drainUpdates(input.acpSessionId).catch(() => {})
        return { stopReason: "cancelled" }
      }
      throw error
    } finally {
      if (graceTimer !== undefined) {
        clearTimeout(graceTimer)
      }
      if (onAbort && input.signal) {
        input.signal.removeEventListener("abort", onAbort)
      }
    }
  }

  private async discardPrimarySession(
    conn: AcpProcessConnection,
    opencodeSessionId: string,
    acpSessionId: string,
  ): Promise<void> {
    this.primarySessions.delete(opencodeSessionId)
    this.suspendedSessionStates.delete(opencodeSessionId)
    this.releaseAcpSession(acpSessionId)
    this.subagentMetadata.delete(opencodeSessionId)
    await this.deps.sessionIdCache?.delete(opencodeSessionId)
    await this.deps.sessionStateCache?.delete(opencodeSessionId)
    this.deps.onSessionRetired?.(opencodeSessionId)
    if (conn.isAlive()) {
      void conn.context.request("session/close", { sessionId: acpSessionId }).catch(() => {})
    }
  }

  private async executePrimaryTurn(input: PromptTurnInput): Promise<PromptTurnResult> {
    if (input.signal?.aborted) {
      return { stopReason: "cancelled" }
    }
    const startServingEpoch = this.servingMessageEpochs.get(input.opencodeSessionId)
    const turnControl: ActiveTurnControl = {
      phase: "preparing",
      acceptedUpdate: false,
      steered: false,
      deferredSteers: new Set(),
      permissionAbort: new AbortController(),
    }
    this.activeTurnControls.set(input.opencodeSessionId, turnControl)
    const turnSignal = turnControl.permissionAbort.signal
    const onInputAbort = () => {
      turnControl.deferredSteers.clear()
      turnControl.permissionAbort.abort()
    }
    input.signal?.addEventListener("abort", onInputAbort, { once: true })
    try {
      const cwd = this.deps.server.cwd ?? input.cwd ?? this.deps.defaultCwd
      const totalUserMessages = countUserMessages(input.prompt)
      let conn: AcpProcessConnection
      let session: OpenedPrimarySession

      try {
        const opened = await raceWithAbort(
          this.enqueueLifecycle(async () => {
            if (turnSignal.aborted || this.closed) {
              throw new Error("Operation aborted")
            }
            const currentConn = await raceWithAbort(this.ensureConnection(this.storeAbort.signal), turnSignal)
            const openedSession = await this.openOrResumePrimarySession({
              conn: currentConn,
              opencodeSessionId: input.opencodeSessionId,
              cwd,
              agent: input.agent,
              prompt: input.prompt,
              totalUserMessages,
              signal: turnSignal,
            })
            if (turnSignal.aborted || this.closed) {
              if (openedSession.createdNew && currentConn.isAlive() && !this.closed) {
                void currentConn.context
                  .request("session/close", { sessionId: openedSession.acpSessionId })
                  .catch(() => {})
              }
              throw new Error("Operation aborted")
            }
            if (openedSession.createdNew) {
              this.subagentMetadata.delete(input.opencodeSessionId)
            }
            this.acpContexts.set(openedSession.acpSessionId, {
              sessionId: input.opencodeSessionId,
              agent: input.agent,
              cwd,
            })
            this.primarySessions.set(input.opencodeSessionId, {
              kind: "ready",
              acpSessionId: openedSession.acpSessionId,
              cwd,
              sentPromptCount: openedSession.sentPromptCount,
              ...(openedSession.sentMessageCount !== undefined
                ? { sentMessageCount: openedSession.sentMessageCount }
                : {}),
              ...(openedSession.lastUserFingerprint !== undefined
                ? { lastUserFingerprint: openedSession.lastUserFingerprint }
                : {}),
              currentModelId: openedSession.currentModelId,
              currentThoughtLevel: openedSession.currentThoughtLevel,
              ...(openedSession.defaultThoughtLevel !== undefined
                ? { defaultThoughtLevel: openedSession.defaultThoughtLevel }
                : {}),
              configOptions: openedSession.configOptions,
              legacyModels: openedSession.legacyModels,
              usesLegacyModelMethod: openedSession.usesLegacyModelMethod,
            })
            return { conn: currentConn, session: openedSession }
          }),
          turnSignal,
        )
        conn = opened.conn
        session = opened.session
      } catch (error) {
        if (turnSignal.aborted && !this.closed) {
          return { stopReason: "cancelled" }
        }
        const authMessage = isAuthRequiredError(error)
        if (authMessage !== undefined) {
          await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
        }
        if (this.connection && !this.connection.isAlive()) {
          throw await enrichProcessCrashError(error, this.connection)
        }
        throw error
      }

      const effectiveOpenedModelId =
        session.currentModelId ?? (input.modelId && input.modelId !== "default" ? input.modelId : undefined)
      await this.reportDiscoveredModels(session.discoveredModels, {
        ...(effectiveOpenedModelId !== undefined ? { modelId: effectiveOpenedModelId } : {}),
        ...(session.observedContextSize !== undefined ? { size: session.observedContextSize } : {}),
      })
      this.syncedLiveModels = true

      if (turnSignal.aborted) {
        return { stopReason: "cancelled" }
      }

      const preSelectionState = this.primarySessions.get(input.opencodeSessionId)
      if (preSelectionState?.kind === "ready" && !preSelectionState.pendingModelSelection) {
        this.primarySessions.set(input.opencodeSessionId, {
          ...preSelectionState,
          pendingModelSelection: true,
        })
      }
      this.pendingObservedSizes.delete(session.acpSessionId)

      let selected: Awaited<ReturnType<AcpSessionStore["applyModelSelection"]>>
      try {
        selected = await raceWithAbort(
          this.applyModelSelection({
            conn,
            acpSessionId: session.acpSessionId,
            modelId: input.modelId,
            thoughtLevel: input.thoughtLevel,
            currentModelId: session.currentModelId,
            currentThoughtLevel: session.currentThoughtLevel,
            defaultThoughtLevel: session.defaultThoughtLevel,
            configOptions: session.configOptions,
            usesLegacyModelMethod: session.usesLegacyModelMethod,
            getLatestConfigOptions: () => {
              const latest = this.primarySessions.get(input.opencodeSessionId)
              return latest && (latest.kind === "ready" || latest.kind === "prompting")
                ? latest.configOptions
                : undefined
            },
          }),
          turnSignal,
        )
        await raceWithAbort(conn.drainUpdates(session.acpSessionId), turnSignal)
      } catch (error) {
        const currentState = this.primarySessions.get(input.opencodeSessionId)
        if (currentState?.kind === "ready" && currentState.pendingModelSelection) {
          const { pendingModelSelection: _, ...cleared } = currentState
          this.primarySessions.set(input.opencodeSessionId, cleared)
        }
        this.pendingObservedSizes.delete(session.acpSessionId)
        if (turnSignal.aborted && !this.closed) {
          return { stopReason: "cancelled" }
        }
        const authMessage = isAuthRequiredError(error)
        if (authMessage !== undefined) {
          await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
        }
        if (!conn.isAlive()) {
          this.handleProcessDisconnect()
        }
        throw await enrichProcessCrashError(error, conn)
      }
      const currentState = this.primarySessions.get(input.opencodeSessionId)
      const activeConfigOptions =
        selected.configOptions.length > 0
          ? selected.configOptions
          : currentState && (currentState.kind === "ready" || currentState.kind === "prompting")
            ? currentState.configOptions
            : session.configOptions
      const activeModelId =
        selected.currentModelId ??
        (currentState && (currentState.kind === "ready" || currentState.kind === "prompting")
          ? currentState.currentModelId
          : undefined)
      const activeThoughtLevel =
        selected.currentThoughtLevel ??
        (currentState && (currentState.kind === "ready" || currentState.kind === "prompting")
          ? currentState.currentThoughtLevel
          : undefined)
      const activeDefaultThoughtLevel = selected.defaultThoughtLevel ?? session.defaultThoughtLevel

      if (currentState?.kind === "ready") {
        this.primarySessions.set(input.opencodeSessionId, {
          kind: "ready",
          acpSessionId: currentState.acpSessionId,
          cwd: currentState.cwd,
          sentPromptCount: currentState.sentPromptCount,
          ...(currentState.sentMessageCount !== undefined ? { sentMessageCount: currentState.sentMessageCount } : {}),
          ...(currentState.lastUserFingerprint !== undefined
            ? { lastUserFingerprint: currentState.lastUserFingerprint }
            : {}),
          currentModelId: activeModelId,
          currentThoughtLevel: activeThoughtLevel,
          ...(activeDefaultThoughtLevel !== undefined ? { defaultThoughtLevel: activeDefaultThoughtLevel } : {}),
          configOptions: activeConfigOptions,
          legacyModels: currentState.legacyModels,
          usesLegacyModelMethod: currentState.usesLegacyModelMethod,
        })
      }
      const selectionObservedSize = this.takePendingObservedSize(session.acpSessionId)
      const effectiveSelectedModelId =
        activeModelId ?? (input.modelId && input.modelId !== "default" ? input.modelId : undefined)
      if (selectionObservedSize !== undefined && effectiveSelectedModelId) {
        await this.handleUsageSizeUpdate(effectiveSelectedModelId, selectionObservedSize)
      }

      const built = buildPromptBlocks({
        prompt: input.prompt,
        sentPromptCount: session.sentPromptCount,
        ...(session.sentMessageCount !== undefined ? { sentMessageCount: session.sentMessageCount } : {}),
        capabilities: conn.agentCapabilities.promptCapabilities,
        forwardSystemPrompt: this.deps.server.forwardSystemPrompt ?? false,
      })

      if (turnSignal.aborted && !this.closed) {
        return { stopReason: "cancelled" }
      }

      if (built.blocks.length === 0) {
        const nextReady = {
          kind: "ready" as const,
          acpSessionId: session.acpSessionId,
          cwd,
          sentPromptCount: session.sentPromptCount,
          sentMessageCount: input.prompt.length,
          ...(session.lastUserFingerprint !== undefined ? { lastUserFingerprint: session.lastUserFingerprint } : {}),
          currentModelId: activeModelId,
          currentThoughtLevel: activeThoughtLevel,
          ...(activeDefaultThoughtLevel !== undefined ? { defaultThoughtLevel: activeDefaultThoughtLevel } : {}),
          configOptions: activeConfigOptions,
          legacyModels: session.legacyModels,
          usesLegacyModelMethod: session.usesLegacyModelMethod,
        }
        this.primarySessions.set(input.opencodeSessionId, nextReady)
        this.suspendedSessionStates.set(input.opencodeSessionId, this.toIdleState(nextReady))
        await this.deps.sessionIdCache?.set(input.opencodeSessionId, session.acpSessionId)
        await this.deps.sessionStateCache?.set(input.opencodeSessionId, {
          acpSessionId: session.acpSessionId,
          sentPromptCount: session.sentPromptCount,
          sentMessageCount: input.prompt.length,
          ...(session.lastUserFingerprint !== undefined ? { lastUserFingerprint: session.lastUserFingerprint } : {}),
        })
        return { stopReason: "end_turn" }
      }

      if (turnSignal.aborted && !this.closed) {
        return { stopReason: "cancelled" }
      }

      this.primarySessions.set(input.opencodeSessionId, {
        kind: "prompting",
        acpSessionId: session.acpSessionId,
        cwd,
        sentPromptCount: session.sentPromptCount,
        ...(session.sentMessageCount !== undefined ? { sentMessageCount: session.sentMessageCount } : {}),
        ...(session.lastUserFingerprint !== undefined ? { lastUserFingerprint: session.lastUserFingerprint } : {}),
        currentModelId: activeModelId,
        requestedModelId: input.modelId,
        currentThoughtLevel: activeThoughtLevel,
        ...(activeDefaultThoughtLevel !== undefined ? { defaultThoughtLevel: activeDefaultThoughtLevel } : {}),
        configOptions: activeConfigOptions,
        legacyModels: session.legacyModels,
        usesLegacyModelMethod: session.usesLegacyModelMethod,
        onUpdate: input.onUpdate,
      })

      turnControl.phase = "prompting"
      turnControl.acpSessionId = session.acpSessionId
      try {
        const response = await this.requestPromptWithCancelGrace({
          conn,
          acpSessionId: session.acpSessionId,
          blocks: built.blocks,
          signal: turnControl.permissionAbort.signal,
        })
        await this.deps.onAuthStateChange?.(undefined)

        const latest = this.primarySessions.get(input.opencodeSessionId)
        const latestConfig =
          latest && (latest.kind === "prompting" || latest.kind === "ready")
            ? latest.configOptions
            : activeConfigOptions
        const latestModelId =
          latest && (latest.kind === "prompting" || latest.kind === "ready") ? latest.currentModelId : activeModelId
        const latestThoughtLevel =
          latest && (latest.kind === "prompting" || latest.kind === "ready")
            ? latest.currentThoughtLevel
            : activeThoughtLevel

        const nextFingerprint = computeUserFingerprint(input.prompt, built.totalUserMessages)
        if (
          !this.closed &&
          latest &&
          (latest.kind === "prompting" || latest.kind === "ready") &&
          latest.acpSessionId === session.acpSessionId
        ) {
          const completedReady = {
            kind: "ready" as const,
            acpSessionId: session.acpSessionId,
            cwd,
            sentPromptCount: built.totalUserMessages,
            sentMessageCount: input.prompt.length,
            ...(nextFingerprint !== undefined ? { lastUserFingerprint: nextFingerprint } : {}),
            currentModelId: latestModelId,
            currentThoughtLevel: latestThoughtLevel,
            ...(activeDefaultThoughtLevel !== undefined ? { defaultThoughtLevel: activeDefaultThoughtLevel } : {}),
            configOptions: latestConfig,
            legacyModels: session.legacyModels,
            usesLegacyModelMethod: session.usesLegacyModelMethod,
          }
          this.primarySessions.set(input.opencodeSessionId, completedReady)
          this.suspendedSessionStates.set(input.opencodeSessionId, this.toIdleState(completedReady))
          await this.deps.sessionIdCache?.set(input.opencodeSessionId, session.acpSessionId)
          await this.deps.sessionStateCache?.set(input.opencodeSessionId, {
            acpSessionId: session.acpSessionId,
            sentPromptCount: built.totalUserMessages,
            sentMessageCount: input.prompt.length,
            ...(nextFingerprint !== undefined ? { lastUserFingerprint: nextFingerprint } : {}),
          })
        }

        return turnControl.steered ? { ...response, steered: true } : response
      } catch (error) {
        const authMessage = isAuthRequiredError(error)
        if (authMessage !== undefined) {
          await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
        }
        if (error instanceof CancelTimeoutError) {
          await this.discardPrimarySession(conn, input.opencodeSessionId, session.acpSessionId)
        } else if (!conn.isAlive()) {
          this.handleProcessDisconnect()
        } else if (!this.closed) {
          const current = this.primarySessions.get(input.opencodeSessionId)
          if (current && current.kind === "prompting" && current.acpSessionId === session.acpSessionId) {
            if (turnSignal.aborted && authMessage === undefined && !this.closed) {
              await this.discardPrimarySession(conn, input.opencodeSessionId, session.acpSessionId)
              return turnControl.steered ? { stopReason: "cancelled", steered: true } : { stopReason: "cancelled" }
            }

            this.primarySessions.set(input.opencodeSessionId, {
              kind: "ready",
              acpSessionId: session.acpSessionId,
              cwd,
              sentPromptCount: session.sentPromptCount,
              ...(session.sentMessageCount !== undefined ? { sentMessageCount: session.sentMessageCount } : {}),
              ...(session.lastUserFingerprint !== undefined
                ? { lastUserFingerprint: session.lastUserFingerprint }
                : {}),
              currentModelId: activeModelId,
              currentThoughtLevel: activeThoughtLevel,
              ...(activeDefaultThoughtLevel !== undefined ? { defaultThoughtLevel: activeDefaultThoughtLevel } : {}),
              configOptions: activeConfigOptions,
              legacyModels: session.legacyModels,
              usesLegacyModelMethod: session.usesLegacyModelMethod,
            })
          }
        }
        throw await enrichProcessCrashError(error, conn)
      }
    } finally {
      input.signal?.removeEventListener("abort", onInputAbort)
      turnControl.permissionAbort.abort()
      if (this.activeTurnControls.get(input.opencodeSessionId) === turnControl) {
        this.activeTurnControls.delete(input.opencodeSessionId)
      }
      if (this.servingMessageEpochs.get(input.opencodeSessionId) === startServingEpoch) {
        this.servingMessageIds.delete(input.opencodeSessionId)
      }
      this.armConnectionIdleTimer()
    }
  }

  private async executeEphemeralTurn(input: PromptTurnInput): Promise<PromptTurnResult> {
    if (input.signal?.aborted) {
      return { stopReason: "cancelled" }
    }
    const cwd = this.deps.server.cwd ?? input.cwd ?? this.deps.defaultCwd
    let conn: AcpProcessConnection
    try {
      conn = await raceWithAbort(
        this.enqueueLifecycle(async () => {
          if (input.signal?.aborted || this.closed) {
            throw new Error("Operation aborted")
          }
          return raceWithAbort(this.ensureConnection(this.storeAbort.signal), input.signal)
        }),
        input.signal,
      )
    } catch (error) {
      if (input.signal?.aborted && !this.closed) {
        return { stopReason: "cancelled" }
      }
      const authMessage = isAuthRequiredError(error)
      if (authMessage !== undefined) {
        await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
      }
      throw error
    }

    if (this.closed) {
      throw new Error(`ACP session store for "${this.deps.server.id}" is closed`)
    }
    if (input.signal?.aborted) {
      this.armConnectionIdleTimer()
      return { stopReason: "cancelled" }
    }

    let acpSessionId: string | undefined
    let cancelTimedOut = false
    this.activeEphemeralTurns++
    try {
      const sessionNewPromise = conn.context.request("session/new", {
        cwd,
        mcpServers: [],
      })
      let abortedDuringNew = false
      void sessionNewPromise
        .then((raw) => {
          if (!abortedDuringNew) return
          const lateCreated = decodeNewOrLoadSessionResponse(raw)
          if (lateCreated.sessionId && conn.isAlive() && !this.closed) {
            void conn.context.request("session/close", { sessionId: lateCreated.sessionId }).catch(() => {})
          }
        })
        .catch(() => {})

      let rawNew: unknown
      try {
        rawNew = await raceWithAbort(sessionNewPromise, input.signal)
      } catch (error) {
        abortedDuringNew = true
        throw error
      }

      const created = decodeNewOrLoadSessionResponse(rawNew)
      if (!created.sessionId) {
        throw new Error("ACP session/new response did not include sessionId")
      }
      acpSessionId = created.sessionId
      this.ephemeralAcpSessions.add(acpSessionId)
      if (input.signal) {
        this.ephemeralAbortSignals.set(acpSessionId, input.signal)
      }
      await raceWithAbort(conn.drainUpdates(acpSessionId), input.signal)
      const pendingSize = this.takePendingObservedSize(acpSessionId)
      const drainedConfigs = this.takePendingOpenedConfigs(acpSessionId)
      const configOptions = drainedConfigs ?? created.configOptions ?? []
      const selection = resolveSessionSelectionState({
        configOptions,
        models: created.models,
        preferredModelConfigId: this.deps.server.modelConfigOptionId,
      })
      const effectiveOpenedModelId =
        selection.currentModelId ?? (input.modelId && input.modelId !== "default" ? input.modelId : undefined)
      await this.reportDiscoveredModels(selection.discoveredModels, {
        ...(effectiveOpenedModelId !== undefined ? { modelId: effectiveOpenedModelId } : {}),
        ...(pendingSize !== undefined ? { size: pendingSize } : {}),
      })
      this.syncedLiveModels = true

      this.acpContexts.set(acpSessionId, {
        sessionId: input.opencodeSessionId,
        agent: input.agent,
        cwd,
      })

      if (input.signal?.aborted) {
        return { stopReason: "cancelled" }
      }

      this.pendingObservedSizes.delete(acpSessionId)
      const selected = await raceWithAbort(
        this.applyModelSelection({
          conn,
          acpSessionId,
          modelId: input.modelId,
          thoughtLevel: input.thoughtLevel,
          currentModelId: selection.currentModelId,
          currentThoughtLevel: selection.currentThoughtLevel,
          defaultThoughtLevel: selection.currentThoughtLevel,
          configOptions,
          usesLegacyModelMethod: selection.usesLegacyModelMethod,
        }),
        input.signal,
      )
      await raceWithAbort(conn.drainUpdates(acpSessionId), input.signal)
      const effectiveModelId =
        selected.currentModelId ?? (input.modelId && input.modelId !== "default" ? input.modelId : undefined)
      const selectionObservedSize = this.takePendingObservedSize(acpSessionId)
      if (selectionObservedSize !== undefined && effectiveModelId) {
        await this.handleUsageSizeUpdate(effectiveModelId, selectionObservedSize)
      }

      if (input.signal?.aborted) {
        return { stopReason: "cancelled" }
      }

      const built = buildPromptBlocks({
        prompt: input.prompt,
        sentPromptCount: 0,
        sentMessageCount: 0,
        capabilities: conn.agentCapabilities.promptCapabilities,
        forwardSystemPrompt: true,
      })

      if (built.blocks.length === 0) {
        return { stopReason: "end_turn" }
      }

      this.ephemeralListeners.set(acpSessionId, {
        onUpdate: input.onUpdate,
        ...(effectiveModelId ? { modelId: effectiveModelId } : {}),
      })
      try {
        const response = await this.requestPromptWithCancelGrace({
          conn,
          acpSessionId,
          blocks: built.blocks,
          signal: input.signal,
        })
        await this.deps.onAuthStateChange?.(undefined)
        return response
      } finally {
        this.ephemeralListeners.delete(acpSessionId)
      }
    } catch (error) {
      if (error instanceof CancelTimeoutError) {
        cancelTimedOut = true
      }
      if (input.signal?.aborted && !this.closed && !(error instanceof CancelTimeoutError)) {
        return { stopReason: "cancelled" }
      }
      const authMessage = isAuthRequiredError(error)
      if (authMessage !== undefined) {
        await this.deps.onAuthStateChange?.({ status: "needs_auth", message: authMessage })
      }
      if (!conn.isAlive()) {
        this.handleProcessDisconnect()
      }
      throw await enrichProcessCrashError(error, conn)
    } finally {
      if (acpSessionId) {
        this.ephemeralAcpSessions.delete(acpSessionId)
        this.ephemeralAbortSignals.delete(acpSessionId)
        this.releaseAcpSession(acpSessionId)
        if (conn.isAlive() && !cancelTimedOut) {
          let closeTimer: ReturnType<typeof setTimeout> | undefined
          await Promise.race([
            conn.context.request("session/close", { sessionId: acpSessionId }).catch(() => {}),
            new Promise<void>((resolve) => {
              closeTimer = setTimeout(resolve, EPHEMERAL_CLOSE_TIMEOUT_MS)
              if (
                typeof closeTimer === "object" &&
                closeTimer !== null &&
                "unref" in closeTimer &&
                typeof closeTimer.unref === "function"
              ) {
                closeTimer.unref()
              }
            }),
          ])
          if (closeTimer !== undefined) {
            clearTimeout(closeTimer)
          }
        }
      }
      this.activeEphemeralTurns = Math.max(0, this.activeEphemeralTurns - 1)
      this.armConnectionIdleTimer()
    }
  }
}
