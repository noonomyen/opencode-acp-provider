import { Schema } from "effect"

export type ServerId = string & { readonly __brand: "ServerId" }
export type ProviderId = string & { readonly __brand: "ProviderId" }

export type ModelConfig = {
  readonly id: string
  readonly name: string
  readonly reasoning?: boolean
  readonly toolCall?: boolean
  readonly attachment?: boolean
  readonly variants?: readonly string[]
  readonly contextLimit?: number
}

export type NonEmptyModels = readonly [ModelConfig, ...ModelConfig[]]

export type AcpServerConfig = {
  readonly id: ServerId
  readonly providerId: ProviderId
  readonly name: string
  readonly command: string
  readonly args: readonly string[]
  readonly cwd?: string
  readonly env: Readonly<Record<string, string>>
  readonly stripEnv: readonly string[]
  readonly models: NonEmptyModels
  readonly modelConfigOptionId?: string
  readonly idleTimeoutMs: number
  readonly capabilities: {
    readonly fs: boolean
    readonly terminal: boolean
  }
  readonly allowOutsideCwd: boolean
  readonly forwardSystemPrompt?: boolean
}

export type PluginConfig = {
  readonly defaultStripEnv: readonly string[]
  readonly servers: readonly AcpServerConfig[]
}

export const DEFAULT_IDLE_TIMEOUT_MS = 300_000
export const MAX_IDLE_TIMEOUT_MS = 2_147_483_647

const DEFAULT_MODELS: NonEmptyModels = [{ id: "default", name: "Default" }]
const SERVER_ID_PATTERN = /^[a-zA-Z0-9._-]+$/

export function isServerId(value: string): value is ServerId {
  return value.length > 0 && SERVER_ID_PATTERN.test(value)
}

export function parseServerId(value: string): ServerId {
  if (!isServerId(value)) {
    throw new Error(`Invalid ACP server id "${value}": must match /^[a-zA-Z0-9._-]+$/`)
  }
  return value
}

export function isProviderId(value: string): value is ProviderId {
  return value.length > 0 && !/\s/.test(value) && value.trim() === value && !value.includes("/") && !value.includes("#")
}

export function parseProviderId(value: string): ProviderId {
  if (!isProviderId(value)) {
    throw new Error(`Invalid ACP provider id "${value}": must be non-empty without whitespace, "/", or "#"`)
  }
  return value
}

const ModelObjectSchema = Schema.Struct({
  id: Schema.NonEmptyString,
  name: Schema.optional(Schema.NonEmptyString),
  reasoning: Schema.optional(Schema.Boolean),
  toolCall: Schema.optional(Schema.Boolean),
  attachment: Schema.optional(Schema.Boolean),
  variants: Schema.optionalKey(Schema.Array(Schema.String)),
  contextLimit: Schema.optionalKey(Schema.Int),
})

const ModelEntrySchema = Schema.Union([Schema.NonEmptyString, ModelObjectSchema])

const CapabilitiesSchema = Schema.Struct({
  fs: Schema.optional(Schema.Boolean),
  terminal: Schema.optional(Schema.Boolean),
})

const ServerObjectSchema = Schema.Struct({
  command: Schema.NonEmptyString,
  args: Schema.optional(Schema.Array(Schema.String)),
  name: Schema.optional(Schema.NonEmptyString),
  providerId: Schema.optional(Schema.NonEmptyString),
  cwd: Schema.optional(Schema.NonEmptyString),
  env: Schema.optional(Schema.Record(Schema.String, Schema.String)),
  stripEnv: Schema.optional(Schema.Array(Schema.NonEmptyString)),
  models: Schema.optional(Schema.NonEmptyArray(ModelEntrySchema)),
  modelConfigOptionId: Schema.optional(Schema.NonEmptyString),
  idleTimeoutMs: Schema.optional(Schema.Number),
  capabilities: Schema.optional(CapabilitiesSchema),
  allowOutsideCwd: Schema.optional(Schema.Boolean),
  forwardSystemPrompt: Schema.optional(Schema.Boolean),
})

const ServerEntrySchema = Schema.Union([
  Schema.NonEmptyString,
  Schema.NonEmptyArray(Schema.NonEmptyString),
  ServerObjectSchema,
])

const PluginOptionsSchema = Schema.Struct({
  defaultStripEnv: Schema.optional(Schema.Array(Schema.NonEmptyString)),
  servers: Schema.optional(Schema.Record(Schema.String, ServerEntrySchema)),
})

const decodePluginOptions = Schema.decodeUnknownSync(PluginOptionsSchema)

type DecodedServerEntry = typeof ServerEntrySchema.Type
type DecodedModelEntry = typeof ModelEntrySchema.Type

function normalizeModel(entry: DecodedModelEntry): ModelConfig {
  if (typeof entry === "string") {
    return { id: entry, name: entry }
  }
  if (entry.contextLimit !== undefined && entry.contextLimit <= 0) {
    throw new Error(`Invalid ACP model "${entry.id}": contextLimit must be a positive integer`)
  }
  const variants = entry.variants ? [...new Set(entry.variants.filter((v) => v.length > 0))] : undefined
  return {
    id: entry.id,
    name: entry.name ?? entry.id,
    ...(entry.reasoning !== undefined ? { reasoning: entry.reasoning } : {}),
    ...(entry.toolCall !== undefined ? { toolCall: entry.toolCall } : {}),
    ...(entry.attachment !== undefined ? { attachment: entry.attachment } : {}),
    ...(variants && variants.length > 0 ? { variants } : {}),
    ...(entry.contextLimit !== undefined ? { contextLimit: entry.contextLimit } : {}),
  }
}

function normalizeModels(entries: readonly [DecodedModelEntry, ...DecodedModelEntry[]] | undefined): NonEmptyModels {
  if (!entries) return DEFAULT_MODELS
  const [first, ...rest] = entries
  return [normalizeModel(first), ...rest.map(normalizeModel)]
}

function isCommandTuple(entry: DecodedServerEntry): entry is readonly [string, ...string[]] {
  return Array.isArray(entry)
}

const ACP_NAME_PREFIX = "ACP: "

export function formatProviderName(raw: string, fallbackId?: string): string {
  const trimmed = raw.trim()
  if (trimmed.length === 0) {
    return fallbackId !== undefined ? formatProviderName(fallbackId) : "ACP:"
  }
  if (/^acp:/i.test(trimmed)) {
    const rest = trimmed.slice(4).trimStart()
    if (rest.length > 0) {
      return `${ACP_NAME_PREFIX}${rest}`
    }
    return fallbackId !== undefined ? formatProviderName(fallbackId) : "ACP:"
  }
  return `${ACP_NAME_PREFIX}${trimmed}`
}

function normalizeServer(
  rawId: string,
  entry: DecodedServerEntry,
  defaultStripEnv: readonly string[],
): AcpServerConfig {
  const id = parseServerId(rawId)
  if (typeof entry === "string") {
    if (entry.trim().length === 0) {
      throw new Error(`Invalid ACP server "${id}": command must not be blank`)
    }
    return {
      id,
      providerId: parseProviderId(`acp:${id}`),
      name: formatProviderName(id),
      command: entry,
      args: [],
      env: {},
      stripEnv: [...new Set(defaultStripEnv)],
      models: DEFAULT_MODELS,
      idleTimeoutMs: DEFAULT_IDLE_TIMEOUT_MS,
      capabilities: { fs: true, terminal: true },
      allowOutsideCwd: false,
      forwardSystemPrompt: false,
    }
  }

  if (isCommandTuple(entry)) {
    const [command, ...args] = entry
    if (command.trim().length === 0) {
      throw new Error(`Invalid ACP server "${id}": command must not be blank`)
    }
    return {
      id,
      providerId: parseProviderId(`acp:${id}`),
      name: formatProviderName(id),
      command,
      args,
      env: {},
      stripEnv: [...new Set(defaultStripEnv)],
      models: DEFAULT_MODELS,
      idleTimeoutMs: DEFAULT_IDLE_TIMEOUT_MS,
      capabilities: { fs: true, terminal: true },
      allowOutsideCwd: false,
      forwardSystemPrompt: false,
    }
  }

  if (entry.command.trim().length === 0) {
    throw new Error(`Invalid ACP server "${id}": command must not be blank`)
  }
  if (
    entry.idleTimeoutMs !== undefined &&
    (!Number.isFinite(entry.idleTimeoutMs) || entry.idleTimeoutMs <= 0 || entry.idleTimeoutMs > MAX_IDLE_TIMEOUT_MS)
  ) {
    throw new Error(
      `Invalid ACP server "${id}": idleTimeoutMs must be a positive finite number <= ${MAX_IDLE_TIMEOUT_MS}`,
    )
  }

  return {
    id,
    providerId: parseProviderId(entry.providerId ?? `acp:${id}`),
    name: formatProviderName(entry.name ?? id, id),
    command: entry.command,
    args: entry.args ?? [],
    ...(entry.cwd !== undefined ? { cwd: entry.cwd } : {}),
    env: entry.env ?? {},
    stripEnv: [...new Set([...defaultStripEnv, ...(entry.stripEnv ?? [])])],
    models: normalizeModels(entry.models),
    ...(entry.modelConfigOptionId !== undefined ? { modelConfigOptionId: entry.modelConfigOptionId } : {}),
    idleTimeoutMs: entry.idleTimeoutMs ?? DEFAULT_IDLE_TIMEOUT_MS,
    capabilities: {
      fs: entry.capabilities?.fs ?? true,
      terminal: entry.capabilities?.terminal ?? true,
    },
    allowOutsideCwd: entry.allowOutsideCwd ?? false,
    forwardSystemPrompt: entry.forwardSystemPrompt ?? false,
  }
}

export function parsePluginConfig(raw: unknown): PluginConfig {
  if (raw === undefined || raw === null) {
    return { defaultStripEnv: [], servers: [] }
  }

  const decoded = decodePluginOptions(raw)
  const defaultStripEnv = [...new Set(decoded.defaultStripEnv ?? [])]
  const rawServers = decoded.servers ?? {}
  const servers: AcpServerConfig[] = []
  const seenProviders = new Set<string>()

  for (const [rawId, entry] of Object.entries(rawServers)) {
    const server = normalizeServer(rawId, entry, defaultStripEnv)
    if (seenProviders.has(server.providerId)) {
      throw new Error(`Duplicate ACP providerId "${server.providerId}" configured for server "${server.id}"`)
    }
    seenProviders.add(server.providerId)
    servers.push(server)
  }

  return { defaultStripEnv, servers }
}
