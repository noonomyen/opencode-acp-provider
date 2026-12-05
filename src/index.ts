import { RequestError } from "@agentclientprotocol/sdk"
import { Model, Plugin, Provider } from "@opencode/plugin/effect"
import type { AISDKHooks } from "@opencode/plugin/promise/aisdk"
import type { Cleanup, Context as PluginContext } from "@opencode/plugin/promise/plugin"
import type {
  SessionContext,
  SessionIdle,
  SessionModelRequest,
  SessionPrompt,
  SessionRetry,
} from "@opencode/plugin/promise/session"
import type { Context as EffectPluginContext } from "@opencode/plugin/effect/plugin"
import { Cause, type Context as EffectContext, Effect, Exit, Fiber, Schema, type Scope, Stream } from "effect"
import { resolve } from "node:path"
import type { PermissionDecision, PermissionRequestInput } from "./acp/client-handlers"
import type { ConnectClientApp } from "./acp/process"
import {
  AcpSessionStore,
  type AuthStatusUpdate,
  type InboxSteerEvent,
  type SessionContextInfo,
} from "./acp/session-store"
import { AcpLanguageModel } from "./aisdk/language-model"
import { type AcpServerConfig, parsePluginConfig, type ModelConfig } from "./config"
import { registerGeneration, resolveGenerationStore, resolveLatestStore, retireGeneration } from "./generation-router"

type PermissionAssertInput = Parameters<PluginContext["permission"]["assert"]>[0]
type EffectPermissionAssertInput = Parameters<EffectPluginContext["permission"]["assert"]>[0]

export type PluginRuntimeContext = {
  readonly location: Pick<PluginContext["location"], "directory">
  readonly options: PluginContext["options"]
  readonly storage: Pick<PluginContext["storage"], "get" | "set" | "remove">
  readonly model?: {
    readonly default: () => Promise<{ readonly data?: { readonly providerID: string } | null }>
  }
  readonly provider: {
    readonly transform: (callback: Parameters<PluginContext["provider"]["transform"]>[0]) => Promise<unknown>
    readonly reload: PluginContext["provider"]["reload"]
  }
  readonly integration: {
    readonly transform: (callback: Parameters<PluginContext["integration"]["transform"]>[0]) => Promise<unknown>
    readonly connection: PluginContext["integration"]["connection"]
  }
  readonly aisdk: {
    readonly hook: {
      (
        name: "sdk",
        callback: (input: AISDKHooks["sdk"]) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<unknown>
      (
        name: "language",
        callback: (input: AISDKHooks["language"]) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<unknown>
    }
  }
  readonly session: {
    readonly get: (input: { readonly sessionID: SessionModelRequest["sessionID"] }) => Promise<{
      readonly model?: {
        readonly providerID: string
        readonly id: string
      }
    }>
    readonly hook: {
      (name: "prompt", callback: (input: Pick<SessionPrompt, "sessionID">) => Promise<void> | void): Promise<unknown>
      (
        name: "context",
        callback: (
          input: Pick<SessionContext, "sessionID" | "model"> & {
            readonly messages: ReadonlyArray<{ readonly id?: string }>
          },
        ) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<unknown>
      (
        name: "model.request",
        callback: (input: SessionModelRequest) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<unknown>
      (
        name: "retry",
        callback: (input: SessionRetry) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<unknown>
      (name: "experimental.idle", callback: (input: SessionIdle) => Promise<void> | void): Promise<unknown>
    }
  }
  readonly permission: Pick<PluginContext["permission"], "assert"> & {
    readonly assertEffect?: (input: PermissionAssertInput) => Effect.Effect<void, unknown>
    readonly runFork?: <A, E>(effect: Effect.Effect<A, E>) => Fiber.Fiber<A, E>
  }
  readonly event: Pick<PluginContext["event"], "subscribe">
}

const CachedModelSchema = Schema.Struct({
  id: Schema.NonEmptyString,
  name: Schema.NonEmptyString,
  reasoning: Schema.optional(Schema.Boolean),
  toolCall: Schema.optional(Schema.Boolean),
  attachment: Schema.optional(Schema.Boolean),
  variants: Schema.optionalKey(Schema.Array(Schema.String)),
  contextLimit: Schema.optionalKey(Schema.Int),
})

const CachedModelsSchema = Schema.Array(CachedModelSchema)
const decodeCachedModels = Schema.decodeUnknownOption(CachedModelsSchema)
const decodeString = Schema.decodeUnknownOption(Schema.NonEmptyString)

const PersistedSessionStateSchema = Schema.Struct({
  acpSessionId: Schema.NonEmptyString,
  sentPromptCount: Schema.Int,
  sentMessageCount: Schema.Int,
  lastUserFingerprint: Schema.optionalKey(Schema.String),
})
const decodePersistedSessionState = Schema.decodeUnknownOption(PersistedSessionStateSchema)

const InboxItemSchema = Schema.Struct({
  type: Schema.optional(Schema.String),
  delivery: Schema.optional(Schema.String),
})

const EventEnvelopeSchema = Schema.Struct({
  type: Schema.String,
  properties: Schema.optional(
    Schema.Struct({
      sessionID: Schema.optional(Schema.String),
      integrationID: Schema.optional(Schema.String),
      info: Schema.optional(
        Schema.Struct({
          id: Schema.optional(Schema.String),
        }),
      ),
    }),
  ),
  data: Schema.optional(
    Schema.Struct({
      sessionID: Schema.optional(Schema.String),
      integrationID: Schema.optional(Schema.String),
      id: Schema.optional(Schema.String),
      inboxID: Schema.optional(Schema.String),
      delivery: Schema.optional(Schema.String),
      item: Schema.optional(InboxItemSchema),
    }),
  ),
})

const decodeEventEnvelope = Schema.decodeUnknownOption(EventEnvelopeSchema)

function toInboxSteerEvent(event: typeof EventEnvelopeSchema.Type): InboxSteerEvent | undefined {
  const sessionID = event.data?.sessionID ?? event.properties?.sessionID
  const inboxID = event.data?.inboxID
  if (!sessionID || !inboxID) return undefined

  if (event.type === "session.inbox.enqueued") {
    return {
      type: "session.inbox.enqueued",
      sessionID,
      inboxID,
      ...(event.data?.item?.type !== undefined ? { itemType: event.data.item.type } : {}),
      ...(event.data?.item?.delivery !== undefined ? { delivery: event.data.item.delivery } : {}),
    }
  }
  if (event.type === "session.inbox.delivery.changed") {
    return {
      type: "session.inbox.delivery.changed",
      sessionID,
      inboxID,
      ...(event.data?.delivery !== undefined ? { delivery: event.data.delivery } : {}),
    }
  }
  if (event.type === "session.inbox.cancelled") {
    return {
      type: "session.inbox.cancelled",
      sessionID,
      inboxID,
    }
  }
  return undefined
}

class PermissionInterruptedError extends Error {
  constructor() {
    super("Permission assertion interrupted")
  }
}

async function racePromiseWithAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) {
    throw new PermissionInterruptedError()
  }
  let onAbort: (() => void) | undefined
  const abortPromise = new Promise<never>((_resolve, reject) => {
    onAbort = () => reject(new PermissionInterruptedError())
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

async function assertPermissionWithFiber(input: {
  readonly ctx: PluginRuntimeContext
  readonly assertInput: PermissionAssertInput
  readonly activeFibers: Set<Fiber.Fiber<void, unknown>>
  readonly signal?: AbortSignal
}): Promise<void> {
  if (input.signal?.aborted) {
    throw new PermissionInterruptedError()
  }
  const assertEffect = input.ctx.permission.assertEffect
  if (!assertEffect) {
    await racePromiseWithAbort(input.ctx.permission.assert(input.assertInput), input.signal)
    return
  }

  const runFork = input.ctx.permission.runFork ?? Effect.runFork
  const fiber = runFork(assertEffect(input.assertInput))
  input.activeFibers.add(fiber)
  const onAbort = () => {
    void Effect.runPromise(Fiber.interrupt(fiber)).catch(() => {})
  }
  input.signal?.addEventListener("abort", onAbort, { once: true })
  try {
    const exit = await Effect.runPromise(Fiber.await(fiber))
    if (Exit.isSuccess(exit)) return
    if (Cause.hasInterrupts(exit.cause)) {
      throw new PermissionInterruptedError()
    }
    throw Cause.squash(exit.cause)
  } finally {
    input.signal?.removeEventListener("abort", onAbort)
    input.activeFibers.delete(fiber)
  }
}

function extractEventSessionId(event: typeof EventEnvelopeSchema.Type): string | undefined {
  return event.properties?.sessionID ?? event.properties?.info?.id ?? event.data?.sessionID ?? event.data?.id
}

function extractEventIntegrationId(event: typeof EventEnvelopeSchema.Type): string | undefined {
  return event.data?.integrationID ?? event.properties?.integrationID
}

function extractDefaultThoughtLevel(rawOptions: unknown): string | undefined {
  if (typeof rawOptions !== "object" || rawOptions === null || !("thoughtLevel" in rawOptions)) {
    return undefined
  }
  const rawThought = rawOptions.thoughtLevel
  return typeof rawThought === "string" && rawThought.length > 0 ? rawThought : undefined
}

function mapPermissionAction(kind: string | undefined): string {
  switch (kind) {
    case "read":
      return "read"
    case "edit":
    case "delete":
    case "move":
      return "edit"
    case "execute":
      return "bash"
    case "fetch":
    case "search":
      return "webfetch"
    default:
      return kind && kind.length > 0 ? kind : "acp_tool"
  }
}

function extractCommandResource(rawInput: unknown): string | undefined {
  if (typeof rawInput !== "object" || rawInput === null) return undefined
  if ("command" in rawInput && typeof rawInput.command === "string" && rawInput.command.trim().length > 0) {
    const base = rawInput.command.trim()
    if ("args" in rawInput && Array.isArray(rawInput.args)) {
      const args = rawInput.args.filter((item): item is string => typeof item === "string" && item.length > 0)
      if (args.length > 0) return `${base} ${args.join(" ")}`
    }
    return base
  }
  return undefined
}

function extractPermissionResources(request: PermissionRequestInput, action: string): string[] {
  if (action === "bash") {
    const commandResource = extractCommandResource(request.toolCall.rawInput)
    if (commandResource !== undefined) return [commandResource]
  }
  const paths = request.toolCall.locations?.map((loc) => loc.path).filter((p) => p.length > 0) ?? []
  if (paths.length > 0) return paths
  if (request.toolCall.title && request.toolCall.title.length > 0) return [request.toolCall.title]
  return [action]
}

type BrandedSessionRef = {
  readonly sessionID: SessionModelRequest["sessionID"]
  readonly agent: SessionModelRequest["agent"]
}

function toStorageModelsJson(models: readonly ModelConfig[]): Schema.Json {
  return models.map((model) => ({
    id: model.id,
    name: model.name,
    ...(model.reasoning !== undefined ? { reasoning: model.reasoning } : {}),
    ...(model.toolCall !== undefined ? { toolCall: model.toolCall } : {}),
    ...(model.attachment !== undefined ? { attachment: model.attachment } : {}),
    ...(model.variants !== undefined && model.variants.length > 0 ? { variants: [...model.variants] } : {}),
    ...(model.contextLimit !== undefined && model.contextLimit > 0 ? { contextLimit: model.contextLimit } : {}),
  }))
}

function toProviderModel(pid: Provider.ID, model: ModelConfig): Model.Info {
  const base = Model.Info.default(pid, Model.ID.make(model.id))
  const variants: Model.Variant[] = (model.variants ?? []).map((level) => ({
    id: Model.VariantID.make(level),
    settings: { thoughtLevel: level },
  }))
  return {
    ...base,
    name: model.name,
    limit: {
      ...base.limit,
      // WORKAROUND: Skip OpenCode auto-compact (limit.context <= 0) because OpenCode lacks a per-provider toggle.
      context: 0,
    },
    ...(model.reasoning !== undefined
      ? {
          compatibility: {
            requireReasoning: model.reasoning,
          },
        }
      : {}),
    capabilities: {
      ...base.capabilities,
      tools: model.toolCall ?? true,
      input: model.attachment === false ? ["text"] : base.capabilities.input,
    },
    variants,
  }
}

function mergeConfiguredAndCachedModels(
  discovered: readonly ModelConfig[],
  configuredModels: readonly ModelConfig[],
  fallbackLists: ReadonlyArray<readonly ModelConfig[]>,
): ModelConfig[] {
  const configuredById = new Map<string, ModelConfig>()
  for (const model of configuredModels) {
    if (!configuredById.has(model.id)) {
      configuredById.set(model.id, model)
    }
  }
  const knownLimits = new Map<string, number>()
  const knownMeta = new Map<string, ModelConfig>()
  for (const list of [...fallbackLists, configuredModels]) {
    for (const model of list) {
      if (model.contextLimit !== undefined && model.contextLimit > 0 && !knownLimits.has(model.id)) {
        knownLimits.set(model.id, model.contextLimit)
      }
      if (!knownMeta.has(model.id)) {
        knownMeta.set(model.id, model)
      }
    }
  }
  return discovered.map((model) => {
    const configured = configuredById.get(model.id)
    const fallbackMeta = knownMeta.get(model.id)
    const contextLimit =
      model.contextLimit !== undefined && model.contextLimit > 0 ? model.contextLimit : knownLimits.get(model.id)
    const reasoning = model.reasoning ?? configured?.reasoning ?? fallbackMeta?.reasoning
    const toolCall = model.toolCall ?? configured?.toolCall ?? fallbackMeta?.toolCall
    const attachment = model.attachment ?? configured?.attachment ?? fallbackMeta?.attachment
    const name = configured && configured.name !== configured.id ? configured.name : model.name
    return {
      ...model,
      name,
      ...(reasoning !== undefined ? { reasoning } : {}),
      ...(toolCall !== undefined ? { toolCall } : {}),
      ...(attachment !== undefined ? { attachment } : {}),
      ...(contextLimit !== undefined ? { contextLimit } : {}),
    }
  })
}

type ServerStoreState = {
  currentModels: readonly ModelConfig[]
  storageHydrated: boolean
}

type ServerStoreEntry = {
  readonly server: AcpServerConfig
  readonly providerId: string
  readonly pkgName: string
  readonly modelsCacheKey: string
  readonly state: ServerStoreState
  readonly store: AcpSessionStore
}

export async function setupAcpProvider(
  ctx: PluginRuntimeContext,
  testDeps?: { readonly connectClient?: ConnectClientApp },
): Promise<Cleanup | undefined> {
  const config = parsePluginConfig(ctx.options)
  if (config.servers.length === 0) return

  const generationId = crypto.randomUUID()
  const stores = new Map<string, ServerStoreEntry>()
  const storesByProviderId = new Map<string, ServerStoreEntry>()
  const generationStores = new Map<string, AcpSessionStore>()
  const sessionRefs = new Map<string, BrandedSessionRef>()
  const activePermissionFibers = new Set<Fiber.Fiber<void, unknown>>()
  const makeSessionRefKey = (serverId: string, opencodeSessionId: string): string => `${serverId}:${opencodeSessionId}`
  const abortController = new AbortController()

  const recentPermissionGrants = new Map<string, number>()
  const GRANT_TTL_MS = 60_000
  const makeGrantKey = (sessionId: string, action: string, resource: string) => `${sessionId}\0${action}\0${resource}`
  const recordGrants = (sessionId: string, cwd: string, action: string, resources: readonly string[]) => {
    const expiresAt = Date.now() + GRANT_TTL_MS
    if (recentPermissionGrants.size > 256) {
      const now = Date.now()
      for (const [k, exp] of recentPermissionGrants.entries()) {
        if (exp <= now) recentPermissionGrants.delete(k)
      }
    }
    for (const resource of resources) {
      recentPermissionGrants.set(makeGrantKey(sessionId, action, resource), expiresAt)
      if (action === "read" || action === "edit") {
        recentPermissionGrants.set(makeGrantKey(sessionId, action, resolve(cwd, resource)), expiresAt)
      }
    }
  }
  const consumeGrant = (sessionId: string, cwd: string, action: string, resources: readonly string[]): boolean => {
    const now = Date.now()
    for (const resource of resources) {
      for (const candidate of [resource, resolve(cwd, resource)]) {
        const key = makeGrantKey(sessionId, action, candidate)
        const expiresAt = recentPermissionGrants.get(key)
        if (expiresAt !== undefined && expiresAt > now) {
          recentPermissionGrants.delete(key)
          return true
        }
      }
    }
    return false
  }

  const hydratedServers = await Promise.all(
    config.servers.map(async (server) => {
      const modelsCacheKey = `models:v2:${server.id}`
      try {
        const cachedRaw = await ctx.storage.get(modelsCacheKey)
        const cached = decodeCachedModels(cachedRaw)
        if (cached._tag === "Some" && cached.value.length > 0) {
          return {
            server,
            modelsCacheKey,
            initialModels: mergeConfiguredAndCachedModels(cached.value, server.models, []),
            hasCachedModels: true,
            storageHydrated: true,
          }
        }
        return {
          server,
          modelsCacheKey,
          initialModels: server.models,
          hasCachedModels: false,
          storageHydrated: true,
        }
      } catch {
        return {
          server,
          modelsCacheKey,
          initialModels: server.models,
          hasCachedModels: false,
          storageHydrated: false,
        }
      }
    }),
  )

  const serversToDiscover: AcpSessionStore[] = []

  for (const hydrated of hydratedServers) {
    const { server, modelsCacheKey } = hydrated
    const pkgName = `opencode-acp-provider:${server.id}`
    const state: ServerStoreState = {
      currentModels: hydrated.initialModels,
      storageHydrated: hydrated.storageHydrated,
    }

    const store = new AcpSessionStore({
      server,
      defaultCwd: ctx.location.directory,
      ...(hydrated.hasCachedModels ? { initialModels: hydrated.initialModels } : {}),
      ...(testDeps?.connectClient ? { connectClient: testDeps.connectClient } : {}),
      sessionIdCache: {
        get: async (opencodeSessionId) => {
          try {
            const raw = await ctx.storage.get(`session:${server.id}:${opencodeSessionId}`)
            const decoded = decodeString(raw)
            return decoded._tag === "Some" ? decoded.value : undefined
          } catch {
            return undefined
          }
        },
        set: async (opencodeSessionId, acpSessionId) => {
          await ctx.storage.set(`session:${server.id}:${opencodeSessionId}`, acpSessionId).catch(() => {})
        },
        delete: async (opencodeSessionId) => {
          await ctx.storage.remove(`session:${server.id}:${opencodeSessionId}`).catch(() => {})
        },
      },
      sessionStateCache: {
        get: async (opencodeSessionId) => {
          try {
            const raw = await ctx.storage.get(`session-state:${server.id}:${opencodeSessionId}`)
            const decoded = decodePersistedSessionState(raw)
            return decoded._tag === "Some" ? decoded.value : undefined
          } catch {
            return undefined
          }
        },
        set: async (opencodeSessionId, sessionState) => {
          await ctx.storage
            .set(`session-state:${server.id}:${opencodeSessionId}`, {
              acpSessionId: sessionState.acpSessionId,
              sentPromptCount: sessionState.sentPromptCount,
              sentMessageCount: sessionState.sentMessageCount,
              ...(sessionState.lastUserFingerprint !== undefined
                ? { lastUserFingerprint: sessionState.lastUserFingerprint }
                : {}),
            })
            .catch(() => {})
        },
        delete: async (opencodeSessionId) => {
          await ctx.storage.remove(`session-state:${server.id}:${opencodeSessionId}`).catch(() => {})
        },
      },
      onModelsDiscovered: async (discovered) => {
        if (abortController.signal.aborted) return
        let persistedFallback: readonly ModelConfig[] = []
        if (!state.storageHydrated) {
          try {
            const existingRaw = await ctx.storage.get(modelsCacheKey)
            state.storageHydrated = true
            const decoded = decodeCachedModels(existingRaw)
            if (decoded._tag === "Some") {
              persistedFallback = decoded.value
            }
          } catch {}
        }
        const merged = mergeConfiguredAndCachedModels(discovered, server.models, [
          state.currentModels,
          persistedFallback,
        ])
        state.currentModels = merged
        if (state.storageHydrated) {
          await ctx.storage.set(modelsCacheKey, toStorageModelsJson(merged)).catch(() => {})
        }
        if (!abortController.signal.aborted) {
          await ctx.provider.reload().catch(() => {})
        }
        return merged
      },
      onSessionSuspended: (opencodeSessionId) => {
        sessionRefs.delete(makeSessionRefKey(server.id, opencodeSessionId))
      },
      onSessionRetired: (opencodeSessionId) => {
        sessionRefs.delete(makeSessionRefKey(server.id, opencodeSessionId))
      },
      onAuthStateChange: async (status: AuthStatusUpdate) => {
        if (abortController.signal.aborted) return
        const connection = await ctx.integration.connection.active(server.providerId).catch(() => undefined)
        if (!connection) return
        await ctx.integration.connection
          .status({
            integrationID: server.providerId,
            connection,
            status,
          })
          .catch(() => {})
      },
      onPermissionRequest: async (
        request: PermissionRequestInput,
        sessionContext: SessionContextInfo | undefined,
        signal?: AbortSignal,
      ): Promise<PermissionDecision> => {
        if (signal?.aborted) return "cancelled"
        if (!sessionContext) return "reject"
        const branded = sessionRefs.get(makeSessionRefKey(server.id, sessionContext.sessionId))
        if (!branded) return "reject"
        const action = mapPermissionAction(request.toolCall.kind)
        const resources = extractPermissionResources(request, action)
        try {
          await assertPermissionWithFiber({
            ctx,
            assertInput: {
              sessionID: branded.sessionID,
              agent: branded.agent,
              action,
              resources,
              metadata: {
                toolCallId: request.toolCall.toolCallId,
                title: request.toolCall.title,
                kind: request.toolCall.kind,
                rawInput: request.toolCall.rawInput,
              },
            },
            activeFibers: activePermissionFibers,
            signal,
          })
          if (signal?.aborted) return "cancelled"
          recordGrants(sessionContext.sessionId, sessionContext.cwd, action, resources)
          return "allow"
        } catch (error) {
          return signal?.aborted || error instanceof PermissionInterruptedError ? "cancelled" : "reject"
        }
      },
      onAuthorizeOperation: async (request, sessionContext) => {
        if (!sessionContext) {
          throw new RequestError(-32000, "Missing OpenCode session permission context")
        }
        const branded = sessionRefs.get(makeSessionRefKey(server.id, sessionContext.sessionId))
        if (!branded) {
          throw new RequestError(-32000, "Permission denied: inactive OpenCode session")
        }
        if (consumeGrant(sessionContext.sessionId, sessionContext.cwd, request.action, request.resources)) {
          return
        }
        try {
          await assertPermissionWithFiber({
            ctx,
            assertInput: {
              sessionID: branded.sessionID,
              agent: branded.agent,
              action: request.action,
              resources: [...request.resources],
              metadata: {
                title: request.title,
                ...(request.rawInput !== undefined ? { rawInput: request.rawInput } : {}),
              },
            },
            activeFibers: activePermissionFibers,
            signal: request.signal,
          })
        } catch (error) {
          if (request.signal?.aborted || error instanceof PermissionInterruptedError) {
            throw new RequestError(-32000, `Permission interrupted for ${request.action}`)
          }
          throw new RequestError(-32000, `Permission denied by OpenCode for ${request.action}`)
        }
      },
    })

    const entry: ServerStoreEntry = {
      server,
      providerId: server.providerId,
      pkgName,
      modelsCacheKey,
      state,
      store,
    }
    stores.set(server.id, entry)
    storesByProviderId.set(server.providerId, entry)
    generationStores.set(server.providerId, store)
    if (!hydrated.hasCachedModels) {
      serversToDiscover.push(store)
    }
  }

  const cleanup = async () => {
    abortController.abort()
    retireGeneration(generationId, generationStores)
    await Promise.all([
      Promise.all([...stores.values()].map((entry) => entry.store.closeAll())),
      Effect.runPromise(Effect.forEach([...activePermissionFibers], Fiber.interrupt, { discard: true })).catch(
        () => {},
      ),
    ])
  }

  registerGeneration(generationId, generationStores, ctx.location.directory)

  try {
    await ctx.provider.transform((editor) => {
      for (const entry of stores.values()) {
        const pid = Provider.ID.make(entry.providerId)
        const models = entry.state.currentModels.map((model) => toProviderModel(pid, model))
        editor.add({
          info: {
            id: pid,
            name: entry.server.name,
            activation: "enabled",
            package: `aisdk:${entry.pkgName}`,
          },
          models,
        })
      }
    })

    await ctx.integration.transform((editor) => {
      for (const entry of stores.values()) {
        editor.update(entry.providerId, (integration) => {
          integration.name = entry.server.name
        })
        editor.method.update({
          integrationID: entry.providerId,
          method: {
            id: "external",
            type: "external",
            label: `${entry.server.name} (ACP CLI)`,
          },
        })
      }
    })

    await Promise.all(
      [...stores.values()].flatMap((entry) => [
        ctx.aisdk.hook(
          "sdk",
          (event) => {
            if (event.package !== entry.pkgName) return
            const defaultThoughtLevel = extractDefaultThoughtLevel(event.options)
            event.sdk = {
              languageModel: (modelId: string) =>
                new AcpLanguageModel({
                  providerId: entry.providerId,
                  modelId,
                  directory: ctx.location.directory,
                  store: entry.store,
                  resolveStore: resolveGenerationStore,
                  resolveLatestStore,
                  ...(defaultThoughtLevel !== undefined ? { defaultThoughtLevel } : {}),
                }),
            }
          },
          { providerID: entry.providerId },
        ),
        ctx.aisdk.hook(
          "language",
          (event) => {
            if (String(event.model.providerID) !== String(entry.providerId)) return
            const defaultThoughtLevel = extractDefaultThoughtLevel(event.options)
            event.language = new AcpLanguageModel({
              providerId: entry.providerId,
              modelId: String(event.model.modelID || event.model.id),
              directory: ctx.location.directory,
              store: entry.store,
              resolveStore: resolveGenerationStore,
              resolveLatestStore,
              ...(defaultThoughtLevel !== undefined ? { defaultThoughtLevel } : {}),
            })
          },
          { providerID: entry.providerId },
        ),
        ctx.session.hook(
          "context",
          (event) => {
            const messageIds = event.messages
              .map((message) => message.id)
              .filter((id): id is string => typeof id === "string" && id.length > 0)
            entry.store.recordServingMessageIds(String(event.sessionID), messageIds)
          },
          { providerID: entry.providerId },
        ),
        ctx.session.hook(
          "model.request",
          (event) => {
            sessionRefs.set(makeSessionRefKey(entry.server.id, String(event.sessionID)), {
              sessionID: event.sessionID,
              agent: event.agent,
            })
            event.headers["x-acp-generation"] = generationId
            event.headers["x-opencode-session-id"] = String(event.sessionID)
            event.headers["x-opencode-agent"] = String(event.agent)
            event.headers["x-opencode-cwd"] = ctx.location.directory
            if (event.kind) {
              event.headers["x-opencode-kind"] = event.kind
            }
            if (event.model.variant) {
              event.headers["x-opencode-variant"] = String(event.model.variant)
            }
          },
          { providerID: entry.providerId },
        ),
        ctx.session.hook(
          "retry",
          (event) => {
            event.decision = { retry: false }
          },
          { providerID: entry.providerId },
        ),
      ]),
    )

    await ctx.session.hook("prompt", async (event) => {
      if (abortController.signal.aborted) return
      let sessionInfo = await ctx.session.get({ sessionID: event.sessionID }).catch(() => undefined)
      if (sessionInfo === undefined && !abortController.signal.aborted) {
        sessionInfo = await ctx.session.get({ sessionID: event.sessionID }).catch(() => undefined)
      }
      let targetProviderId = sessionInfo?.model ? String(sessionInfo.model.providerID) : undefined
      if (!targetProviderId && ctx.model && !abortController.signal.aborted) {
        const defaultModel = await ctx.model.default().catch(() => undefined)
        targetProviderId = defaultModel?.data?.providerID ? String(defaultModel.data.providerID) : undefined
      }
      if (!targetProviderId) return
      const entry = storesByProviderId.get(targetProviderId)
      if (!entry || entry.store.hasSyncedLiveModels()) return
      try {
        await entry.store.discoverModels({ keepWarm: true })
      } catch {}
    })

    await ctx.session.hook("experimental.idle", async (event) => {
      if (event.background.length > 0) return
      for (const entry of stores.values()) {
        entry.store.scheduleIdleCleanup(event.sessionID)
      }
    })

    for (const store of serversToDiscover) {
      void store.discoverModels().catch(() => {})
    }

    const subscription = ctx.event.subscribe({
      types: [
        "session.deleted",
        "session.execution.interrupted",
        "session.inbox.enqueued",
        "session.inbox.delivery.changed",
        "session.inbox.cancelled",
        "credential.updated",
        "credential.switched",
        "integration.updated",
        "config.updated",
      ],
      signal: abortController.signal,
    })

    void (async () => {
      try {
        for await (const rawEvent of subscription) {
          if (abortController.signal.aborted) break
          const parsed = decodeEventEnvelope(rawEvent)
          if (parsed._tag === "None") continue
          const event = parsed.value

          const inboxEvent = toInboxSteerEvent(event)
          if (inboxEvent) {
            for (const entry of stores.values()) {
              entry.store.handleInboxEvent(inboxEvent)
            }
            continue
          }

          if (event.type === "session.deleted") {
            const sessionId = extractEventSessionId(event)
            if (!sessionId) continue
            for (const serverId of stores.keys()) {
              sessionRefs.delete(makeSessionRefKey(serverId, sessionId))
            }
            void Promise.all([...stores.values()].map((entry) => entry.store.retire(sessionId))).catch(() => {})
          } else if (event.type === "session.execution.interrupted") {
            const sessionId = extractEventSessionId(event)
            if (!sessionId) continue
            void Promise.all([...stores.values()].map((entry) => entry.store.cancelActiveTurn(sessionId))).catch(
              () => {},
            )
          } else if (event.type === "credential.updated" || event.type === "credential.switched") {
            const integrationId = extractEventIntegrationId(event)
            for (const entry of stores.values()) {
              if (integrationId && entry.providerId !== integrationId) continue
              void entry.store.discoverModels({ force: true }).catch(() => {})
            }
          } else if (event.type === "integration.updated" || event.type === "config.updated") {
            const integrationId = extractEventIntegrationId(event)
            for (const entry of stores.values()) {
              if (integrationId && entry.providerId !== integrationId) continue
              if (entry.store.hasSyncedLiveModels()) continue
              void entry.store.discoverModels().catch(() => {})
            }
          }
        }
      } catch {}
    })()

    return cleanup
  } catch (error) {
    await cleanup()
    throw error
  }
}

type HostEffectPlugin = Plugin.Plugin<Scope.Scope>
type PluginEffectFn = HostEffectPlugin["effect"]
type HostEffectReturn = ReturnType<PluginEffectFn>
type HookEffectResult<Fn> = Fn extends (...args: never[]) => infer R ? R : never

function matchesStructuralEffect<T>(_value: unknown): _value is T {
  return true
}

function bridgeCrossPackage<T>(value: unknown): T {
  if (matchesStructuralEffect<T>(value)) {
    return value
  }
  throw new Error("Unreachable effect bridge")
}

function adaptEffectContext(
  effectCtx: EffectPluginContext,
  runtime: EffectContext.Context<Scope.Scope>,
): PluginRuntimeContext {
  const run = <A, E = unknown>(effect: unknown): Promise<A> =>
    Effect.runPromiseWith(runtime)(bridgeCrossPackage<Effect.Effect<A, E, Scope.Scope>>(effect))
  const hostVoid = <Target>(fn: () => Promise<void>): Target => bridgeCrossPackage<Target>(Effect.promise(() => fn()))

  const aisdkHook: PluginRuntimeContext["aisdk"]["hook"] = (
    name: "sdk" | "language",
    callback:
      | ((input: AISDKHooks["sdk"]) => Promise<void> | void)
      | ((input: AISDKHooks["language"]) => Promise<void> | void),
    options?: { readonly providerID?: string },
  ) => {
    type SdkCbReturn = HookEffectResult<Parameters<EffectPluginContext["aisdk"]["hook"]>[1]>
    if (name === "sdk") {
      return run(
        effectCtx.aisdk.hook(
          "sdk",
          (ev) =>
            hostVoid<SdkCbReturn>(() =>
              Promise.resolve(bridgeCrossPackage<(input: AISDKHooks["sdk"]) => Promise<void> | void>(callback)(ev)),
            ),
          options,
        ),
      )
    }
    return run(
      effectCtx.aisdk.hook(
        "language",
        (ev) =>
          hostVoid<SdkCbReturn>(() =>
            Promise.resolve(bridgeCrossPackage<(input: AISDKHooks["language"]) => Promise<void> | void>(callback)(ev)),
          ),
        options,
      ),
    )
  }

  const sessionHook: PluginRuntimeContext["session"]["hook"] = (
    name: "prompt" | "context" | "model.request" | "retry" | "experimental.idle",
    callback:
      | ((input: Pick<SessionPrompt, "sessionID">) => Promise<void> | void)
      | ((
          input: Pick<SessionContext, "sessionID" | "model"> & {
            readonly messages: ReadonlyArray<{ readonly id?: string }>
          },
        ) => Promise<void> | void)
      | ((input: SessionModelRequest) => Promise<void> | void)
      | ((input: SessionRetry) => Promise<void> | void)
      | ((input: SessionIdle) => Promise<void> | void),
    options?: { readonly providerID?: string },
  ) => {
    type SessionCbReturn = HookEffectResult<Parameters<EffectPluginContext["session"]["hook"]>[1]>
    switch (name) {
      case "prompt":
        return run(
          effectCtx.session.hook("prompt", (ev) =>
            hostVoid<SessionCbReturn>(() =>
              Promise.resolve(
                bridgeCrossPackage<(input: Pick<SessionPrompt, "sessionID">) => Promise<void> | void>(callback)(ev),
              ),
            ),
          ),
        )
      case "context":
        return run(
          effectCtx.session.hook(
            "context",
            (ev) =>
              hostVoid<SessionCbReturn>(() =>
                Promise.resolve(
                  bridgeCrossPackage<
                    (
                      input: Pick<SessionContext, "sessionID" | "model"> & {
                        readonly messages: ReadonlyArray<{ readonly id?: string }>
                      },
                    ) => Promise<void> | void
                  >(callback)(
                    bridgeCrossPackage<
                      Pick<SessionContext, "sessionID" | "model"> & {
                        readonly messages: ReadonlyArray<{ readonly id?: string }>
                      }
                    >(ev),
                  ),
                ),
              ),
            options,
          ),
        )
      case "model.request":
        return run(
          effectCtx.session.hook(
            "model.request",
            (ev) =>
              hostVoid<SessionCbReturn>(() =>
                Promise.resolve(bridgeCrossPackage<(input: SessionModelRequest) => Promise<void> | void>(callback)(ev)),
              ),
            options,
          ),
        )
      case "retry":
        return run(
          effectCtx.session.hook(
            "retry",
            (ev) =>
              hostVoid<SessionCbReturn>(() =>
                Promise.resolve(bridgeCrossPackage<(input: SessionRetry) => Promise<void> | void>(callback)(ev)),
              ),
            options,
          ),
        )
      case "experimental.idle":
        return run(
          effectCtx.session.hook("experimental.idle", (ev) =>
            hostVoid<SessionCbReturn>(() =>
              Promise.resolve(bridgeCrossPackage<(input: SessionIdle) => Promise<void> | void>(callback)(ev)),
            ),
          ),
        )
    }
  }

  type SubscribeFn = PluginContext["event"]["subscribe"]
  type EffectSubscribeTypes = NonNullable<Parameters<EffectPluginContext["event"]["subscribe"]>[0]>["types"]

  const subscribeImpl = (options?: Parameters<SubscribeFn>[0]): ReturnType<SubscribeFn> => {
    const types = bridgeCrossPackage<EffectSubscribeTypes | undefined>(options?.types)
    const stream = effectCtx.event.subscribe(types ? { types } : undefined)
    const iterable = bridgeCrossPackage<ReturnType<SubscribeFn>>(
      Stream.toAsyncIterableWith(bridgeCrossPackage<Stream.Stream<unknown, unknown, Scope.Scope>>(stream), runtime),
    )
    if (!options?.signal) return iterable
    const signal = options.signal
    return bridgeCrossPackage<ReturnType<SubscribeFn>>({
      [Symbol.asyncIterator]() {
        const iterator = iterable[Symbol.asyncIterator]()
        const onAbort = () => {
          void iterator.return?.().catch(() => {})
        }
        if (signal.aborted) {
          onAbort()
        } else {
          signal.addEventListener("abort", onAbort, { once: true })
        }
        return {
          next: async () => {
            try {
              const step = await iterator.next()
              if (step.done) {
                signal.removeEventListener("abort", onAbort)
              }
              return step
            } catch (error) {
              signal.removeEventListener("abort", onAbort)
              throw error
            }
          },
          return: async (value: unknown) => {
            signal.removeEventListener("abort", onAbort)
            return iterator.return ? iterator.return(value) : { done: true, value: undefined }
          },
        }
      },
    })
  }
  const subscribe = bridgeCrossPackage<SubscribeFn>(subscribeImpl)

  type PromiseIntegrationEditor = Parameters<Parameters<PluginContext["integration"]["transform"]>[0]>[0]

  return {
    location: effectCtx.location,
    options: effectCtx.options,
    storage: {
      get: (key) => run(effectCtx.storage.get(key)),
      set: (key, value) => run(effectCtx.storage.set(key, value)),
      remove: (key) => run(effectCtx.storage.remove(key)),
    },
    model: {
      default: () => run(effectCtx.model.default()),
    },
    provider: {
      transform: (cb) => run(effectCtx.provider.transform(cb)),
      reload: () => run(effectCtx.provider.reload()),
    },
    integration: {
      transform: (cb) =>
        run(
          effectCtx.integration.transform((editor) => {
            cb(bridgeCrossPackage<PromiseIntegrationEditor>(editor))
          }),
        ),
      connection: {
        active: (id) => run(effectCtx.integration.connection.active(id)),
        resolve: (conn) => run(effectCtx.integration.connection.resolve(conn)),
        status: (input) => run(effectCtx.integration.connection.status(input)),
      },
    },
    aisdk: {
      hook: aisdkHook,
    },
    session: {
      get: (input) => run(effectCtx.session.get(input)),
      hook: sessionHook,
    },
    permission: {
      assert: (input) => run(effectCtx.permission.assert(bridgeCrossPackage<EffectPermissionAssertInput>(input))),
      assertEffect: (input) =>
        bridgeCrossPackage<Effect.Effect<void, unknown>>(
          effectCtx.permission.assert(bridgeCrossPackage<EffectPermissionAssertInput>(input)),
        ),
      runFork: (eff) => Effect.runForkWith(runtime)(eff),
    },
    event: {
      subscribe,
    },
  }
}

const pluginEffect: PluginEffectFn = (effectCtx) =>
  bridgeCrossPackage<HostEffectReturn>(
    Effect.gen(function* () {
      const runtime = yield* Effect.context<Scope.Scope>()
      yield* Effect.acquireRelease(
        Effect.promise(() => setupAcpProvider(adaptEffectContext(effectCtx, runtime))),
        (cleanup) => (cleanup ? Effect.promise(async () => cleanup()) : Effect.void),
      )
    }).pipe(Effect.orDie),
  )

const defaultPlugin: HostEffectPlugin = Plugin.define<Scope.Scope>({
  id: "opencode-acp-provider",
  effect: pluginEffect,
})

export default defaultPlugin
