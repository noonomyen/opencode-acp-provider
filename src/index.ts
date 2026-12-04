import { Model, Plugin, Provider } from "@opencode/plugin"
import type { AISDKHooks } from "@opencode/plugin/promise/aisdk"
import type { Cleanup, Context as PluginContext } from "@opencode/plugin/promise/plugin"
import type { Registration } from "@opencode/plugin/promise/registration"
import type { SessionIdle, SessionModelRequest, SessionRetry } from "@opencode/plugin/promise/session"
import { Schema } from "effect"
import type { PermissionDecision, PermissionRequestInput } from "./acp/client-handlers"
import type { ConnectClientApp } from "./acp/process"
import { AcpSessionStore, type AuthStatusUpdate, type SessionContextInfo } from "./acp/session-store"
import { AcpLanguageModel } from "./aisdk/language-model"
import { parsePluginConfig, type ModelConfig } from "./config"

export type PluginRuntimeContext = {
  readonly location: Pick<PluginContext["location"], "directory">
  readonly options: PluginContext["options"]
  readonly storage: Pick<PluginContext["storage"], "get" | "set" | "remove">
  readonly provider: Pick<PluginContext["provider"], "transform" | "reload">
  readonly integration: Pick<PluginContext["integration"], "transform" | "connection">
  readonly aisdk: {
    readonly hook: {
      (
        name: "sdk",
        callback: (input: AISDKHooks["sdk"]) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<Registration>
      (
        name: "language",
        callback: (input: AISDKHooks["language"]) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<Registration>
    }
  }
  readonly session: {
    readonly hook: {
      (
        name: "model.request",
        callback: (input: SessionModelRequest) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<Registration>
      (
        name: "retry",
        callback: (input: SessionRetry) => Promise<void> | void,
        options?: { readonly providerID?: string },
      ): Promise<Registration>
      (name: "experimental.idle", callback: (input: SessionIdle) => Promise<void> | void): Promise<Registration>
    }
  }
  readonly permission: Pick<PluginContext["permission"], "assert">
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
    }),
  ),
})

const decodeEventEnvelope = Schema.decodeUnknownOption(EventEnvelopeSchema)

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

function extractPermissionResources(request: PermissionRequestInput, action: string): string[] {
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
      ...(model.contextLimit !== undefined && model.contextLimit > 0 ? { context: model.contextLimit } : {}),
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

export async function setupAcpProvider(
  ctx: PluginRuntimeContext,
  testDeps?: { readonly connectClient?: ConnectClientApp },
): Promise<Cleanup | undefined> {
  const config = parsePluginConfig(ctx.options)
  if (config.servers.length === 0) return

  const stores = new Map<string, { readonly providerId: string; readonly store: AcpSessionStore }>()
  const sessionRefs = new Map<string, BrandedSessionRef>()
  const makeSessionRefKey = (serverId: string, opencodeSessionId: string): string => `${serverId}:${opencodeSessionId}`
  const abortController = new AbortController()

  for (const server of config.servers) {
    const pkgName = `opencode-acp-provider:${server.id}`
    const modelsCacheKey = `models:v2:${server.id}`

    let currentModels: readonly ModelConfig[] = server.models
    let hasCachedModels = false
    try {
      const cachedRaw = await ctx.storage.get(modelsCacheKey)
      const cached = decodeCachedModels(cachedRaw)
      if (cached._tag === "Some" && cached.value.length > 0) {
        currentModels = cached.value
        hasCachedModels = true
      }
    } catch {}

    const store = new AcpSessionStore({
      server,
      defaultCwd: ctx.location.directory,
      ...(hasCachedModels ? { initialModels: currentModels } : {}),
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
      onModelsDiscovered: async (discovered) => {
        if (abortController.signal.aborted) return
        currentModels = discovered
        await ctx.storage.set(modelsCacheKey, toStorageModelsJson(discovered)).catch(() => {})
        if (!abortController.signal.aborted) {
          void ctx.provider.reload().catch(() => {})
        }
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
      ): Promise<PermissionDecision> => {
        if (!sessionContext) return "reject"
        const branded = sessionRefs.get(makeSessionRefKey(server.id, sessionContext.sessionId))
        if (!branded) return "reject"
        const action = mapPermissionAction(request.toolCall.kind)
        const resources = extractPermissionResources(request, action)
        try {
          await ctx.permission.assert({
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
          })
          return "allow"
        } catch {
          return "reject"
        }
      },
    })

    stores.set(server.id, { providerId: server.providerId, store })

    await ctx.provider.transform((editor) => {
      const pid = Provider.ID.make(server.providerId)
      const models = currentModels.map((model) => toProviderModel(pid, model))
      editor.add({
        info: {
          id: pid,
          name: server.name,
          activation: "enabled",
          package: `aisdk:${pkgName}`,
        },
        models,
      })
    })

    await ctx.integration.transform((editor) => {
      editor.update(server.providerId, (integration) => {
        integration.name = server.name
      })
      editor.method.update({
        integrationID: server.providerId,
        method: {
          id: "external",
          type: "external",
          label: `${server.name} (ACP CLI)`,
        },
      })
    })

    await ctx.aisdk.hook(
      "sdk",
      (event) => {
        if (event.package !== pkgName) return
        const defaultThoughtLevel = extractDefaultThoughtLevel(event.options)
        event.sdk = {
          languageModel: (modelId: string) =>
            new AcpLanguageModel({
              providerId: server.providerId,
              modelId,
              store,
              ...(defaultThoughtLevel !== undefined ? { defaultThoughtLevel } : {}),
            }),
        }
      },
      { providerID: server.providerId },
    )

    await ctx.aisdk.hook(
      "language",
      (event) => {
        if (String(event.model.providerID) !== String(server.providerId)) return
        const defaultThoughtLevel = extractDefaultThoughtLevel(event.options)
        event.language = new AcpLanguageModel({
          providerId: server.providerId,
          modelId: String(event.model.modelID || event.model.id),
          store,
          ...(defaultThoughtLevel !== undefined ? { defaultThoughtLevel } : {}),
        })
      },
      { providerID: server.providerId },
    )

    if (!hasCachedModels) {
      const refreshModels = async (): Promise<void> => {
        try {
          await store.discoverModels()
        } catch {}
      }
      void refreshModels()
    }

    await ctx.session.hook(
      "model.request",
      (event) => {
        sessionRefs.set(makeSessionRefKey(server.id, String(event.sessionID)), {
          sessionID: event.sessionID,
          agent: event.agent,
        })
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
      { providerID: server.providerId },
    )

    await ctx.session.hook(
      "retry",
      (event) => {
        event.decision = { retry: false }
      },
      { providerID: server.providerId },
    )
  }

  await ctx.session.hook("experimental.idle", async (event) => {
    if (event.background.length > 0) return
    for (const entry of stores.values()) {
      entry.store.scheduleIdleCleanup(event.sessionID)
    }
  })

  const subscription = ctx.event.subscribe({
    types: [
      "session.deleted",
      "session.execution.interrupted",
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

        if (event.type === "session.deleted") {
          const sessionId = extractEventSessionId(event)
          if (!sessionId) continue
          for (const serverId of stores.keys()) {
            sessionRefs.delete(makeSessionRefKey(serverId, sessionId))
          }
          await Promise.all([...stores.values()].map((entry) => entry.store.retire(sessionId)))
        } else if (event.type === "session.execution.interrupted") {
          const sessionId = extractEventSessionId(event)
          if (!sessionId) continue
          await Promise.all([...stores.values()].map((entry) => entry.store.cancelActiveTurn(sessionId)))
        } else if (
          event.type === "credential.updated" ||
          event.type === "credential.switched" ||
          event.type === "integration.updated" ||
          event.type === "config.updated"
        ) {
          const integrationId = extractEventIntegrationId(event)
          for (const entry of stores.values()) {
            if (integrationId && entry.providerId !== integrationId) continue
            void entry.store.discoverModels().catch(() => {})
          }
        }
      }
    } catch {}
  })()

  return async () => {
    abortController.abort()
    await Promise.all([...stores.values()].map((entry) => entry.store.closeAll()))
  }
}

export default Plugin.define({
  id: "opencode-acp-provider",
  setup: (ctx) => setupAcpProvider(ctx),
})
