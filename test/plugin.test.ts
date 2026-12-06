import { RequestError, agent, ndJsonStream, PROTOCOL_VERSION } from "@agentclientprotocol/sdk"
import type { LanguageModelV3, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { Agent, Model, Provider } from "@opencode/plugin"
import type { Context as EffectPluginContext } from "@opencode/plugin/effect/plugin"
import type { AISDKHooks } from "@opencode/plugin/promise/aisdk"
import type { SelectedEvent } from "@opencode/client/promise/api"
import type { Registration } from "@opencode/plugin/promise/registration"
import type {
  SessionContext,
  SessionIdle,
  SessionModelRequest,
  SessionPrompt,
  SessionRetry,
} from "@opencode/plugin/promise/session"
import { Context as EffectContext, Effect, Queue, Schema, Stream } from "effect"
import { afterEach, describe, expect, test } from "bun:test"
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { connectAppWithStream } from "../src/acp/process"
import { AcpSessionStore } from "../src/acp/session-store"
import { AcpLanguageModel } from "../src/aisdk/language-model"
import { parsePluginConfig } from "../src/config"
import { resolveLatestStore } from "../src/generation-router"
import defaultPlugin, { setupAcpProvider, type PluginRuntimeContext } from "../src/index"

type ProviderTransformCb = Parameters<PluginRuntimeContext["provider"]["transform"]>[0]
type ProviderEditorArg = Parameters<ProviderTransformCb>[0]
type IntegrationTransformCb = Parameters<PluginRuntimeContext["integration"]["transform"]>[0]
type IntegrationEditorArg = Parameters<IntegrationTransformCb>[0]
type ActiveConnection = Awaited<ReturnType<PluginRuntimeContext["integration"]["connection"]["active"]>>
type SdkHookCb = (input: AISDKHooks["sdk"]) => Promise<void> | void
type LanguageHookCb = (input: AISDKHooks["language"]) => Promise<void> | void
type AisdkHookArgs =
  | ["sdk", SdkHookCb, { readonly providerID?: string }?]
  | ["language", LanguageHookCb, { readonly providerID?: string }?]
type SessionHookArgs =
  | ["prompt", (input: Pick<SessionPrompt, "sessionID">) => Promise<void> | void]
  | [
      "context",
      (
        input: Pick<SessionContext, "sessionID" | "model"> & {
          readonly messages: ReadonlyArray<{ readonly id?: string }>
        },
      ) => Promise<void> | void,
      { readonly providerID?: string }?,
    ]
  | ["model.request", (input: SessionModelRequest) => Promise<void> | void, { readonly providerID?: string }?]
  | ["retry", (input: SessionRetry) => Promise<void> | void, { readonly providerID?: string }?]
  | ["experimental.idle", (input: SessionIdle) => Promise<void> | void]

type SubscribedEvent = ReturnType<PluginRuntimeContext["event"]["subscribe"]> extends AsyncIterable<infer E> ? E : never

function matchesSubscribedTypes<Type extends string>(
  item: SubscribedEvent,
  types: ReadonlyArray<Type> | undefined,
): item is SelectedEvent<SubscribedEvent, Type> {
  return !types || types.some((t) => t === item.type)
}

const TestSessionId = Schema.String.pipe(Schema.brand("SessionID"))
const TestMessageId = Schema.String.pipe(Schema.brand("Session.Message.ID"))
const TestAbsolutePath = Schema.String.pipe(Schema.brand("AbsolutePath"))

async function readAllParts(stream: ReadableStream<LanguageModelV3StreamPart>): Promise<LanguageModelV3StreamPart[]> {
  const reader = stream.getReader()
  const parts: LanguageModelV3StreamPart[] = []
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    if (value) parts.push(value)
  }
  return parts
}

async function waitUntil(predicate: () => boolean, timeoutMs = 1_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() >= deadline) {
      throw new Error("Timed out waiting for condition")
    }
    await new Promise<void>((resolve) => setTimeout(resolve, 1))
  }
}

function createHarnessContext(input: {
  readonly directory: string
  readonly options: Record<string, unknown>
  readonly initialStorage?: Record<string, Schema.Json>
  readonly activeConnection?: ActiveConnection
  readonly sessionModels?: Record<string, { readonly providerID: string; readonly id: string }>
  readonly defaultModel?: { readonly providerID: string }
  readonly failStorageGetOnceKeys?: ReadonlySet<string>
  readonly failStorageGetAlwaysKeys?: ReadonlySet<string>
  readonly denyPermissionActions?: ReadonlySet<string>
  readonly assertEffect?: PluginRuntimeContext["permission"]["assertEffect"]
}) {
  const storageMap = new Map<string, Schema.Json>(Object.entries(input.initialStorage ?? {}))
  const pendingStorageFailures = new Set(input.failStorageGetOnceKeys ?? [])
  const alwaysStorageFailures = new Set(input.failStorageGetAlwaysKeys ?? [])
  const deniedActions = input.denyPermissionActions ?? new Set<string>()
  const sessionModels = new Map(Object.entries(input.sessionModels ?? {}))
  const providers = new Map<Provider.ID, { info: Provider.Info; models: readonly Model.Info[] }>()
  const integrations = new Map<string, { id: string; name: string }>()
  const providerTransforms: ProviderTransformCb[] = []
  const sdkHooks: SdkHookCb[] = []
  const languageHooks: LanguageHookCb[] = []
  const permissionAsserts: Array<{ action: string; resources: ReadonlyArray<string> }> = []
  const integrationStatusUpdates: Array<{ integrationID: string; status: unknown }> = []
  const subscribeCalls: Array<{ types?: ReadonlyArray<string>; signal?: AbortSignal }> = []
  const eventQueue: SubscribedEvent[] = []
  let eventWaiter: (() => void) | undefined
  let eventClosed = false
  let providerReloadCount = 0

  const recordedHooks: {
    prompt: Array<(input: Pick<SessionPrompt, "sessionID">) => Promise<void> | void>
    context: Array<
      (
        input: Pick<SessionContext, "sessionID" | "model"> & {
          readonly messages: ReadonlyArray<{ readonly id?: string }>
        },
      ) => Promise<void> | void
    >
    modelRequest: Array<(input: SessionModelRequest) => Promise<void> | void>
    retry: Array<(input: SessionRetry) => Promise<void> | void>
    idle: Array<(input: SessionIdle) => Promise<void> | void>
  } = {
    prompt: [],
    context: [],
    modelRequest: [],
    retry: [],
    idle: [],
  }

  const runProviderTransforms = async () => {
    providers.clear()
    const editor: ProviderEditorArg = {
      list: () =>
        [...providers.values()].map((entry) => ({
          provider: entry.info,
          models: new Map(entry.models.map((m) => [m.id, m])),
        })),
      get: (id) => {
        const found = providers.get(Provider.ID.make(id))
        if (!found) return undefined
        return {
          provider: found.info,
          models: new Map(found.models.map((m) => [m.id, m])),
        }
      },
      add: (entry) => {
        providers.set(entry.info.id, { info: entry.info, models: entry.models })
      },
      update: () => {},
      remove: (id) => {
        providers.delete(Provider.ID.make(id))
      },
      models: {
        set: () => {},
        update: () => {},
        remove: () => {},
      },
    }
    for (const fn of providerTransforms) {
      fn(editor)
    }
  }

  const aisdkHookImpl = async (...args: AisdkHookArgs): Promise<Registration> => {
    if (args[0] === "sdk") {
      sdkHooks.push(args[1])
    } else {
      languageHooks.push(args[1])
    }
    return { dispose: async () => {} }
  }

  const hookImpl = async (...args: SessionHookArgs): Promise<Registration> => {
    if (args[0] === "prompt") {
      recordedHooks.prompt.push(args[1])
    } else if (args[0] === "context") {
      const cb = args[1]
      const providerID = args[2]?.providerID
      recordedHooks.context.push((input) => {
        if (providerID && String(input.model.providerID) !== providerID) return
        return cb(input)
      })
    } else if (args[0] === "model.request") {
      const cb = args[1]
      const providerID = args[2]?.providerID
      recordedHooks.modelRequest.push((input) => {
        if (providerID && String(input.model.providerID) !== providerID) return
        return cb(input)
      })
    } else if (args[0] === "retry") {
      recordedHooks.retry.push(args[1])
    } else {
      recordedHooks.idle.push(args[1])
    }
    return { dispose: async () => {} }
  }

  const pushEvent = (event: SubscribedEvent) => {
    eventQueue.push(event)
    eventWaiter?.()
    eventWaiter = undefined
  }

  const closeEvents = () => {
    eventClosed = true
    eventWaiter?.()
    eventWaiter = undefined
  }

  const ctx: PluginRuntimeContext = {
    location: { directory: TestAbsolutePath.make(input.directory) },
    options: input.options,
    storage: {
      get: async (key) => {
        if (alwaysStorageFailures.has(key) || pendingStorageFailures.delete(key)) {
          throw new Error(`Transient storage failure for ${key}`)
        }
        return storageMap.get(key)
      },
      set: async (key, value) => {
        storageMap.set(key, value)
      },
      remove: async (key) => {
        storageMap.delete(key)
      },
    },
    model: {
      default: async () => ({ data: input.defaultModel }),
    },
    provider: {
      transform: async (cb) => {
        providerTransforms.push(cb)
        await runProviderTransforms()
        return { dispose: async () => {} }
      },
      reload: async () => {
        providerReloadCount++
        await runProviderTransforms()
      },
    },
    integration: {
      transform: async (cb) => {
        const ensure = (id: string) => {
          const existing = integrations.get(id)
          if (existing) return existing
          const created = { id, name: id }
          integrations.set(id, created)
          return created
        }
        const editor: IntegrationEditorArg = {
          list: () => [...integrations.values()],
          get: (id) => integrations.get(id),
          update: (id, fn) => {
            const current = ensure(id)
            fn(current)
          },
          remove: (id) => {
            integrations.delete(id)
          },
          method: {
            list: () => [],
            update: (item) => {
              ensure(item.integrationID)
            },
            remove: () => {},
          },
        }
        cb(editor)
        return { dispose: async () => {} }
      },
      connection: {
        active: async (): Promise<ActiveConnection> => input.activeConnection,
        resolve: async () => undefined,
        status: async (payload) => {
          integrationStatusUpdates.push({ integrationID: payload.integrationID, status: payload.status })
        },
      },
    },
    aisdk: {
      hook: aisdkHookImpl,
    },
    session: {
      get: async ({ sessionID }) => {
        const model = sessionModels.get(String(sessionID))
        return {
          ...(model
            ? {
                model: {
                  providerID: Provider.ID.make(model.providerID),
                  id: Model.ID.make(model.id),
                },
              }
            : {}),
        }
      },
      hook: hookImpl,
    },
    permission: {
      assert: async (req) => {
        permissionAsserts.push({ action: req.action, resources: req.resources })
        if (deniedActions.has(req.action)) {
          throw new Error(`Denied action: ${req.action}`)
        }
      },
      ...(input.assertEffect ? { assertEffect: input.assertEffect } : {}),
    },
    event: {
      subscribe: (opts) => {
        if (opts) {
          subscribeCalls.push({
            ...(opts.types ? { types: opts.types } : {}),
            ...(opts.signal ? { signal: opts.signal } : {}),
          })
          opts.signal?.addEventListener("abort", closeEvents, { once: true })
        }
        return (async function* () {
          while (!eventClosed || eventQueue.length > 0) {
            if (eventQueue.length > 0) {
              const item = eventQueue.shift()
              if (item !== undefined && matchesSubscribedTypes(item, opts?.types)) {
                yield item
              }
              continue
            }
            await new Promise<void>((resolve) => {
              eventWaiter = resolve
            })
          }
        })()
      },
    },
  }

  return {
    ctx,
    storageMap,
    providers,
    integrations,
    sdkHooks,
    languageHooks,
    recordedHooks,
    permissionAsserts,
    integrationStatusUpdates,
    subscribeCalls,
    pushEvent,
    closeEvents,
    getProviderReloadCount: () => providerReloadCount,
  }
}

describe("setupAcpProvider plugin integration", () => {
  const tempDirs: string[] = []
  const cleanups: Array<() => Promise<void> | void> = []

  afterEach(async () => {
    while (cleanups.length > 0) {
      const fn = cleanups.pop()
      if (fn) await fn()
    }
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()
      if (dir) await rm(dir, { recursive: true, force: true })
    }
  })

  test("returns undefined when no ACP servers are configured", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-empty-"))
    tempDirs.push(dir)
    const harness = createHarnessContext({ directory: dir, options: {} })
    const cleanup = await setupAcpProvider(harness.ctx)
    expect(cleanup).toBeUndefined()
    expect(harness.providers.size).toBe(0)
  })

  test("registers providers, hydrates cached models, wires hooks, asserts permissions, and cleans up", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-full-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
          },
        },
      },
      initialStorage: {
        "models:v2:alpha": [{ id: "cached-model", name: "Cached Model", contextLimit: 64_000 }],
      },
    })

    const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
    const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
    const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
    const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)

    const agentApp = agent({ name: "plugin-test-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({
        sessionId: "acp-plugin-1",
        configOptions: [
          {
            id: "model",
            name: "Model",
            category: "model",
            type: "select",
            currentValue: "live-model",
            options: [{ value: "live-model", name: "Live Model" }],
          },
        ],
      }))
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.request("session/request_permission", {
          sessionId: params.sessionId,
          toolCall: {
            toolCallId: "perm-plugin-1",
            title: "Run command",
            kind: "execute",
            locations: [{ path: "script.sh" }],
          },
          options: [
            { optionId: "allow", kind: "allow_once", name: "Allow" },
            { optionId: "deny", kind: "reject_once", name: "Deny" },
          ],
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "usage_update",
            used: 400,
            size: 256_000,
          },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "plugin-ok" },
          },
        })
        return { stopReason: "end_turn" }
      })

    void agentApp.connect(agentStream)

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    if (cleanup) cleanups.push(cleanup)

    const registered = harness.providers.get(Provider.ID.make("acp:alpha"))
    expect(registered).toBeDefined()
    if (!registered) return
    expect(registered.info.name).toBe("ACP: Agent Alpha")
    expect(harness.integrations.get("acp:alpha")?.name).toBe("ACP: Agent Alpha")
    expect(registered.info.activation).toBe("enabled")
    expect(registered.models.map((m) => m.id)).toEqual([Model.ID.make("cached-model")])
    expect(registered.models[0]?.limit.context).toBe(0)

    const firstModel = registered.models[0]
    expect(firstModel).toBeDefined()
    if (!firstModel) return

    const sdkEvent: AISDKHooks["sdk"] = {
      model: firstModel,
      package: "opencode-acp-provider:alpha",
      options: {},
    }
    for (const hook of harness.sdkHooks) {
      await hook(sdkEvent)
    }

    const sdk = sdkEvent.sdk
    expect(sdk).toBeDefined()
    if (!sdk || typeof sdk !== "object" || !("languageModel" in sdk)) return
    const languageModelFactory: (id: string) => LanguageModelV3 = sdk.languageModel

    const sessionID = TestSessionId.make("oc-session-1")
    const headers: Record<string, string> = {}
    const modelRequestEvent: SessionModelRequest = {
      sessionID,
      agent: Agent.ID.make("build"),
      model: {
        providerID: Provider.ID.make("acp:alpha"),
        id: Model.ID.make("cached-model"),
        variant: Model.VariantID.make("high"),
      },
      kind: "primary",
      headers,
    }
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook(modelRequestEvent)
    }
    expect(headers["x-opencode-session-id"]).toBe("oc-session-1")
    expect(headers["x-opencode-agent"]).toBe("build")
    expect(headers["x-opencode-cwd"]).toBe(dir)
    expect(headers["x-opencode-kind"]).toBe("primary")
    expect(headers["x-opencode-variant"]).toBe("high")

    const lm = languageModelFactory("cached-model")
    const streamResult = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      headers,
    })
    const parts = await readAllParts(streamResult.stream)

    expect(parts.some((p) => p.type === "text-delta" && p.delta === "plugin-ok")).toBe(true)
    expect(harness.permissionAsserts).toEqual([{ action: "bash", resources: ["script.sh"] }])
    expect(harness.getProviderReloadCount()).toBe(2)
    const reloadedModels = harness.providers.get(Provider.ID.make("acp:alpha"))?.models
    expect(reloadedModels?.map((m) => m.id)).toEqual([Model.ID.make("live-model")])
    expect(reloadedModels?.[0]?.limit.context).toBe(0)
    expect(harness.storageMap.get("models:v2:alpha")).toEqual([
      { id: "live-model", name: "Live Model", contextLimit: 256_000 },
    ])

    const retryEvent: SessionRetry = {
      sessionID,
      agent: Agent.ID.make("build"),
      model: {
        providerID: Provider.ID.make("acp:alpha"),
        id: Model.ID.make("live-model"),
      },
      error: { type: "unknown", message: "transient" },
      attempt: 1,
      decision: { retry: true, delay: 100 },
    }
    for (const hook of harness.recordedHooks.retry) {
      await hook(retryEvent)
    }
    expect(retryEvent.decision).toEqual({ retry: false })

    for (const hook of harness.recordedHooks.idle) {
      await hook({ sessionID, background: [] })
    }
  })

  test("runs non-blocking startup discovery when v2 cache is absent, maps variants, and wires language hook", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-discover-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          beta: {
            command: "beta-acp",
            name: "Agent Beta",
          },
        },
      },
      initialStorage: {
        "models:beta": [{ id: "stale-v1", name: "Stale V1" }],
      },
    })

    const setConfigCalls: Array<{ configId: string; value: string | boolean }> = []
    let closeCount = 0

    const makeAgent = () =>
      agent({ name: "startup-discover-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => ({
          sessionId: "acp-startup-1",
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m-one",
              options: [{ value: "m-one", name: "Model One", _meta: { thinking_levels: ["low", "high"] } }],
            },
            {
              id: "thinking",
              name: "Thinking",
              category: "thought_level",
              type: "select",
              currentValue: "low",
              options: [
                { value: "low", name: "Low" },
                { value: "high", name: "High" },
              ],
            },
          ],
        }))
        .onRequest("session/close", async () => ({}))
        .onRequest("session/set_config_option", async ({ params }) => {
          setConfigCalls.push({ configId: params.configId, value: params.value })
          return { configOptions: [] }
        })
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "variant-ok" },
            },
          })
          return { stopReason: "end_turn" }
        })

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        const handle = await connectAppWithStream(app, clientStream)
        return {
          context: handle.context,
          closed: handle.closed,
          close: async () => {
            closeCount++
            await handle.close()
          },
        }
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => harness.getProviderReloadCount() === 1)

    expect(harness.getProviderReloadCount()).toBe(1)
    expect(closeCount).toBe(1)
    expect(harness.storageMap.get("models:v2:beta")).toEqual([
      { id: "m-one", name: "Model One", variants: ["low", "high"] },
    ])

    const registered = harness.providers.get(Provider.ID.make("acp:beta"))
    expect(registered).toBeDefined()
    const discoveredModel = registered?.models[0]
    expect(discoveredModel?.id).toBe(Model.ID.make("m-one"))
    expect(discoveredModel?.name).toBe("Model One")
    expect(discoveredModel?.variants).toEqual([
      { id: Model.VariantID.make("low"), settings: { thoughtLevel: "low" } },
      { id: Model.VariantID.make("high"), settings: { thoughtLevel: "high" } },
    ])
    if (!discoveredModel) return

    const langEvent: AISDKHooks["language"] = {
      model: discoveredModel,
      sdk: {},
      options: { thoughtLevel: "high" },
    }
    for (const hook of harness.languageHooks) {
      await hook(langEvent)
    }
    expect(langEvent.language).toBeDefined()
    if (!langEvent.language) return

    const streamRes = await langEvent.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      headers: { "x-opencode-session-id": "oc-lang-1" },
    })
    const parts = await readAllParts(streamRes.stream)
    expect(parts.some((p) => p.type === "text-delta" && p.delta === "variant-ok")).toBe(true)
    expect(setConfigCalls).toEqual([{ configId: "thinking", value: "high" }])
  })

  test("preserves fallback models gracefully when startup discovery fails", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-fail-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          broken: {
            command: "missing-acp-binary",
            models: [{ id: "fallback-1", name: "Fallback One" }],
          },
        },
      },
    })

    let connectAttempted = false
    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async () => {
        connectAttempted = true
        throw new Error("spawn ENOENT")
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => connectAttempted)
    await Promise.resolve()
    expect(harness.getProviderReloadCount()).toBe(0)
    expect(harness.storageMap.has("models:v2:broken")).toBe(false)
    expect(harness.providers.get(Provider.ID.make("acp:broken"))?.models.map((m) => m.id)).toEqual([
      Model.ID.make("fallback-1"),
    ])
  })

  test("forwards x-opencode-variant header, recovers auth on credential events, and retires sessions on session.deleted", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-events-"))
    tempDirs.push(dir)

    const { RequestError } = await import("@agentclientprotocol/sdk")
    const activeConnection: ActiveConnection = {
      type: "credential",
      id: "cred-1",
      label: "External",
      method: "external",
    }

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
          },
        },
      },
      activeConnection,
    })

    let authRequired = true
    const setConfigCalls: Array<{ configId: string; value: string | boolean }> = []

    const makeAgent = () =>
      agent({ name: "event-test-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => {
          if (authRequired) {
            throw RequestError.authRequired(undefined, "Auth needed")
          }
          return {
            sessionId: "acp-ev-1",
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m1",
                options: [{ value: "m1", name: "Model One", _meta: { thinking_levels: ["low", "high"] } }],
              },
              {
                id: "thinking",
                name: "Thinking",
                category: "thought_level",
                type: "select",
                currentValue: "low",
                options: [
                  { value: "low", name: "Low" },
                  { value: "high", name: "High" },
                ],
              },
            ],
          }
        })
        .onRequest("session/close", async () => ({}))
        .onRequest("session/set_config_option", async ({ params }) => {
          setConfigCalls.push({ configId: params.configId, value: params.value })
          return { configOptions: [] }
        })
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "ev-ok" },
            },
          })
          return { stopReason: "end_turn" }
        })

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => harness.integrationStatusUpdates.length > 0)

    expect(harness.subscribeCalls).toHaveLength(1)
    expect(harness.subscribeCalls[0]?.signal).toBeDefined()
    expect(harness.subscribeCalls[0]?.types).toEqual([
      "session.deleted",
      "session.execution.interrupted",
      "session.inbox.enqueued",
      "session.inbox.delivery.changed",
      "session.inbox.cancelled",
      "credential.updated",
      "credential.switched",
      "integration.updated",
      "config.updated",
    ])
    expect(harness.integrationStatusUpdates[0]?.status).toMatchObject({ status: "needs_auth" })

    authRequired = false
    harness.pushEvent({
      id: "ev-1",
      created: Date.now(),
      type: "credential.updated",
      data: { integrationID: "acp:alpha", credentialID: "cred-1" },
    })

    await waitUntil(() => harness.getProviderReloadCount() === 1)

    expect(harness.getProviderReloadCount()).toBe(1)
    expect(harness.integrationStatusUpdates.at(-1)?.status).toBeUndefined()

    const registered = harness.providers.get(Provider.ID.make("acp:alpha"))
    const discoveredModel = registered?.models[0]
    expect(discoveredModel).toBeDefined()
    if (!discoveredModel) return

    const langEvent: AISDKHooks["language"] = {
      model: discoveredModel,
      sdk: {},
      options: {},
    }
    for (const hook of harness.languageHooks) {
      await hook(langEvent)
    }
    expect(langEvent.language).toBeDefined()
    if (!langEvent.language) return

    const sessionID = TestSessionId.make("oc-ev-1")
    const headers: Record<string, string> = {}
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID,
        agent: Agent.ID.make("build"),
        model: {
          providerID: Provider.ID.make("acp:alpha"),
          id: Model.ID.make("m1"),
          variant: Model.VariantID.make("high"),
        },
        kind: "primary",
        headers,
      })
    }

    const res = await langEvent.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi" }] }],
      headers,
    })
    await readAllParts(res.stream)
    expect(setConfigCalls).toEqual([{ configId: "thinking", value: "high" }])
    expect(harness.storageMap.get("session:alpha:oc-ev-1")).toBe("acp-ev-1")

    harness.pushEvent({
      id: "ev-2",
      created: Date.now(),
      type: "session.deleted",
      durable: { aggregateID: "oc-ev-1", seq: 1, version: 2 },
      data: { sessionID: "oc-ev-1" },
    })
    await waitUntil(() => !harness.storageMap.has("session:alpha:oc-ev-1"))
    expect(harness.storageMap.has("session:alpha:oc-ev-1")).toBe(false)
  })

  test("isolates sessionRefs per server across idle suspension and preserves sessionIdCache for session/load resume", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-multi-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Alpha",
            idleTimeoutMs: 25,
          },
          beta: {
            command: "beta-acp",
            name: "Beta",
            idleTimeoutMs: 60_000,
          },
        },
      },
      initialStorage: {
        "models:v2:alpha": [{ id: "a1", name: "A1" }],
        "models:v2:beta": [{ id: "b1", name: "B1" }],
      },
    })

    let alphaCloseCount = 0
    const alphaLoadedIds: string[] = []
    let betaPermissionOutcome: unknown
    let nextClientTarget = 0

    const makeAlphaAgent = () =>
      agent({ name: "multi-alpha" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: true },
        }))
        .onRequest("session/new", async () => ({ sessionId: "acp-alpha-1" }))
        .onRequest("session/load", async ({ params }) => {
          alphaLoadedIds.push(params.sessionId)
          return {}
        })
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "alpha-ok" } },
          })
          return { stopReason: "end_turn" }
        })

    const makeBetaAgent = () =>
      agent({ name: "multi-beta" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => ({ sessionId: "acp-beta-1" }))
        .onRequest("session/prompt", async ({ params, client }) => {
          betaPermissionOutcome = await client.request("session/request_permission", {
            sessionId: params.sessionId,
            toolCall: { toolCallId: "perm-beta", title: "Edit", kind: "edit", locations: [{ path: "x.ts" }] },
            options: [
              { optionId: "allow", kind: "allow_once", name: "Allow" },
              { optionId: "deny", kind: "reject_once", name: "Deny" },
            ],
          })
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "beta-ok" } },
          })
          return { stopReason: "end_turn" }
        })

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        const isAlpha = nextClientTarget === 0 || nextClientTarget >= 2
        nextClientTarget++
        void (isAlpha ? makeAlphaAgent() : makeBetaAgent()).connect(agentStream)
        const handle = await connectAppWithStream(app, clientStream)
        return {
          context: handle.context,
          closed: handle.closed,
          close: async () => {
            if (isAlpha) alphaCloseCount++
            await handle.close()
          },
        }
      },
    })
    if (cleanup) cleanups.push(cleanup)

    const alphaModelInfo = harness.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    const betaModelInfo = harness.providers.get(Provider.ID.make("acp:beta"))?.models[0]
    expect(alphaModelInfo).toBeDefined()
    expect(betaModelInfo).toBeDefined()
    if (!alphaModelInfo || !betaModelInfo) return

    const alphaLang: AISDKHooks["language"] = { model: alphaModelInfo, sdk: {}, options: {} }
    const betaLang: AISDKHooks["language"] = { model: betaModelInfo, sdk: {}, options: {} }
    for (const hook of harness.languageHooks) {
      await hook(alphaLang)
      await hook(betaLang)
    }
    expect(alphaLang.language).toBeDefined()
    expect(betaLang.language).toBeDefined()
    if (!alphaLang.language || !betaLang.language) return

    const sessionID = TestSessionId.make("shared-oc-1")
    const alphaHeaders: Record<string, string> = {}
    const betaHeaders: Record<string, string> = {}
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("a1") },
        kind: "primary",
        headers: alphaHeaders,
      })
      await hook({
        sessionID,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:beta"), id: Model.ID.make("b1") },
        kind: "primary",
        headers: betaHeaders,
      })
    }

    const alphaTurn1 = await alphaLang.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi alpha" }] }],
      headers: alphaHeaders,
    })
    await readAllParts(alphaTurn1.stream)
    expect(harness.storageMap.get("session:alpha:shared-oc-1")).toBe("acp-alpha-1")

    for (const hook of harness.recordedHooks.idle) {
      await hook({ sessionID, background: [] })
    }
    await waitUntil(() => alphaCloseCount === 1)

    expect(harness.storageMap.get("session:alpha:shared-oc-1")).toBe("acp-alpha-1")

    const betaTurn1 = await betaLang.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hi beta" }] }],
      headers: betaHeaders,
    })
    await readAllParts(betaTurn1.stream)
    expect(betaPermissionOutcome).toEqual({ outcome: { outcome: "selected", optionId: "allow" } })
    expect(harness.permissionAsserts).toEqual([{ action: "edit", resources: ["x.ts"] }])

    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("a1") },
        kind: "primary",
        headers: alphaHeaders,
      })
    }
    const alphaTurn2 = await alphaLang.language.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "hi alpha" }] },
        { role: "assistant", content: [{ type: "text", text: "alpha-ok" }] },
        { role: "user", content: [{ type: "text", text: "resume alpha" }] },
      ],
      headers: alphaHeaders,
    })
    await readAllParts(alphaTurn2.stream)
    expect(alphaLoadedIds).toEqual(["acp-alpha-1"])

    harness.pushEvent({
      id: "ev-del",
      created: Date.now(),
      type: "session.deleted",
      durable: { aggregateID: "shared-oc-1", seq: 1, version: 2 },
      data: { sessionID: "shared-oc-1" },
    })
    await waitUntil(
      () => !harness.storageMap.has("session:alpha:shared-oc-1") && !harness.storageMap.has("session:beta:shared-oc-1"),
    )
    expect(harness.storageMap.has("session:alpha:shared-oc-1")).toBe(false)
    expect(harness.storageMap.has("session:beta:shared-oc-1")).toBe(false)
  })

  test("gates ACP prompts on live config discovery, skips non-ACP sessions, and preserves contextLimit on transient storage failure", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-prompt-gate-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
          },
        },
      },
      initialStorage: {
        "models:v2:alpha": [
          { id: "m-main", name: "Main Model", contextLimit: 600_000 },
          { id: "m-aux", name: "Aux Model", contextLimit: 512_000 },
        ],
      },
      failStorageGetOnceKeys: new Set(["models:v2:alpha"]),
    })

    let discoverConnections = 0
    let promptSessionOpened = false
    const makeAgent = () =>
      agent({ name: "gate-test-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async ({ client }) => {
          await client.notify("session/update", {
            sessionId: "gate-s1",
            update: { sessionUpdate: "usage_update", used: 0, size: 600_000 },
          })
          return {
            sessionId: "gate-s1",
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m-main",
                options: [
                  { value: "m-main", name: "Main Model" },
                  { value: "m-aux", name: "Aux Model" },
                ],
              },
            ],
          }
        })
        .onRequest("session/close", async () => ({}))
        .onRequest("session/prompt", async ({ params, client }) => {
          promptSessionOpened = true
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
          })
          return { stopReason: "end_turn" }
        })

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        discoverConnections++
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => discoverConnections === 1 && harness.getProviderReloadCount() === 1)
    const recoveredModels = harness.providers.get(Provider.ID.make("acp:alpha"))?.models ?? []
    expect(recoveredModels.find((m) => m.id === Model.ID.make("m-main"))?.limit.context).toBe(0)
    expect(recoveredModels.find((m) => m.id === Model.ID.make("m-aux"))?.limit.context).toBe(0)
    expect(harness.storageMap.get("models:v2:alpha")).toEqual([
      { id: "m-main", name: "Main Model", contextLimit: 600_000 },
      { id: "m-aux", name: "Aux Model", contextLimit: 512_000 },
    ])

    const harness2 = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
          },
        },
      },
      initialStorage: {
        "models:v2:alpha": [
          { id: "m-main", name: "Main Model" },
          { id: "m-aux", name: "Aux Model" },
        ],
      },
      sessionModels: {
        "oc-non-acp": { providerID: "anthropic", id: "claude-sonnet" },
        "oc-acp": { providerID: "acp:alpha", id: "m-main" },
      },
      defaultModel: { providerID: "acp:alpha" },
    })

    let connections2 = 0
    const cleanup2 = await setupAcpProvider(harness2.ctx, {
      connectClient: async (app) => {
        connections2++
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    if (cleanup2) cleanups.push(cleanup2)

    expect(connections2).toBe(0)
    expect(harness2.getProviderReloadCount()).toBe(0)
    expect(harness2.providers.get(Provider.ID.make("acp:alpha"))?.models[0]?.limit.context).toBe(0)

    for (const hook of harness2.recordedHooks.prompt) {
      await hook({ sessionID: TestSessionId.make("oc-non-acp") })
    }
    expect(connections2).toBe(0)

    for (const hook of harness2.recordedHooks.prompt) {
      await hook({ sessionID: TestSessionId.make("oc-default-acp") })
    }
    expect(connections2).toBe(1)
    expect(promptSessionOpened).toBe(false)
    expect(harness2.getProviderReloadCount()).toBe(1)
    expect(harness2.providers.get(Provider.ID.make("acp:alpha"))?.models[0]?.limit.context).toBe(0)
    expect(harness2.storageMap.get("models:v2:alpha")).toEqual([
      { id: "m-main", name: "Main Model", contextLimit: 600_000 },
      { id: "m-aux", name: "Aux Model" },
    ])

    harness2.pushEvent({
      id: "ev-int-upd",
      created: Date.now(),
      type: "integration.updated",
      data: {},
    })
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(connections2).toBe(1)

    const warmedModel = harness2.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(warmedModel).toBeDefined()
    if (!warmedModel) return
    const langEvent2: AISDKHooks["language"] = {
      model: warmedModel,
      sdk: {},
      options: {},
    }
    for (const hook of harness2.languageHooks) {
      await hook(langEvent2)
    }
    const headers2: Record<string, string> = {}
    for (const hook of harness2.recordedHooks.modelRequest) {
      await hook({
        sessionID: TestSessionId.make("oc-default-acp"),
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m-main") },
        kind: "primary",
        headers: headers2,
      })
    }
    if (langEvent2.language) {
      const warmedRes = await langEvent2.language.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "reuse warm" }] }],
        headers: headers2,
      })
      await readAllParts(warmedRes.stream)
      expect(connections2).toBe(1)
    }

    for (const hook of harness2.recordedHooks.prompt) {
      await hook({ sessionID: TestSessionId.make("oc-acp") })
    }
    expect(connections2).toBe(1)
    expect(harness2.storageMap.get("models:v2:alpha")).toEqual([
      { id: "m-main", name: "Main Model", contextLimit: 600_000 },
      { id: "m-aux", name: "Aux Model" },
    ])

    const harness3 = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
          },
        },
      },
      initialStorage: {
        "models:v2:alpha": [{ id: "m-aux", name: "Aux Model", contextLimit: 512_000 }],
      },
      failStorageGetAlwaysKeys: new Set(["models:v2:alpha"]),
    })

    let connections3 = 0
    const cleanup3 = await setupAcpProvider(harness3.ctx, {
      connectClient: async (app) => {
        connections3++
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    if (cleanup3) cleanups.push(cleanup3)

    await waitUntil(() => connections3 === 1 && harness3.getProviderReloadCount() === 1)
    expect(harness3.storageMap.get("models:v2:alpha")).toEqual([
      { id: "m-aux", name: "Aux Model", contextLimit: 512_000 },
    ])
  })

  test("preserves user model metadata, enforces fs/bash permissions without double-prompting, and persists sessionStateCache across restart", async () => {
    const dir = await mkdtemp(join(tmpdir(), "acp-plugin-hardening-"))
    tempDirs.push(dir)

    const harness = createHarnessContext({
      directory: dir,
      options: {
        servers: {
          alpha: {
            command: "alpha-acp",
            name: "Agent Alpha",
            models: [
              {
                id: "m-main",
                name: "Custom Main",
                reasoning: false,
                toolCall: false,
                attachment: false,
                contextLimit: 320_000,
              },
            ],
          },
        },
      },
      denyPermissionActions: new Set(["edit"]),
    })

    let writeDeniedError = ""
    const loadedPrompts: Array<readonly string[]> = []
    let useRestartHandler = false
    let restartPrompts = 0
    const makeHardeningAgent = () =>
      agent({ name: "hardening-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: true },
        }))
        .onRequest("session/new", async () => ({
          sessionId: "h-s1",
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m-main",
              options: [{ value: "m-main", name: "Live Main" }],
            },
          ],
        }))
        .onRequest("session/load", async ({ params }) => ({
          sessionId: params.sessionId,
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m-main",
              options: [{ value: "m-main", name: "Live Main" }],
            },
          ],
        }))
        .onRequest("session/close", async () => ({}))
        .onRequest("session/prompt", async ({ params, client }) => {
          loadedPrompts.push(
            params.prompt.filter((b): b is { type: "text"; text: string } => b.type === "text").map((b) => b.text),
          )
          if (useRestartHandler) {
            restartPrompts++
            await client.notify("session/update", {
              sessionId: params.sessionId,
              update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "after-restart" } },
            })
            return { stopReason: "end_turn" }
          }
          await client.request("session/request_permission", {
            sessionId: params.sessionId,
            toolCall: {
              toolCallId: "perm-bash-1",
              title: "Run git",
              kind: "execute",
              locations: [{ path: dir }],
              rawInput: { command: "git status" },
            },
            options: [{ optionId: "allow", kind: "allow_once", name: "Allow" }],
          })
          await client
            .request("fs/write_text_file", {
              sessionId: params.sessionId,
              path: "blocked.txt",
              content: "nope",
            })
            .catch((err) => {
              writeDeniedError = String(err)
            })
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "done" } },
          })
          return { stopReason: "end_turn" }
        })

    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const { clientStream, agentStream } = (() => {
          const c2a = new TransformStream<Uint8Array, Uint8Array>()
          const a2c = new TransformStream<Uint8Array, Uint8Array>()
          return {
            clientStream: ndJsonStream(c2a.writable, a2c.readable),
            agentStream: ndJsonStream(a2c.writable, c2a.readable),
          }
        })()
        void makeHardeningAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => harness.getProviderReloadCount() === 1)
    const providerModel = harness.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(providerModel?.name).toBe("Custom Main")
    expect(providerModel?.compatibility?.requireReasoning).toBe(false)
    expect(providerModel?.capabilities.tools).toBe(false)
    expect(providerModel?.capabilities.input).toEqual(["text"])
    expect(providerModel?.limit.context).toBe(0)
    expect(harness.storageMap.get("models:v2:alpha")).toEqual([
      {
        id: "m-main",
        name: "Custom Main",
        reasoning: false,
        toolCall: false,
        attachment: false,
        contextLimit: 320_000,
      },
    ])
    if (!providerModel) return

    const langEvent: AISDKHooks["language"] = { model: providerModel, sdk: {}, options: {} }
    for (const hook of harness.languageHooks) {
      await hook(langEvent)
    }
    const headers: Record<string, string> = {}
    const sid = TestSessionId.make("oc-hard-1")
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m-main") },
        kind: "primary",
        headers,
      })
    }
    expect(langEvent.language).toBeDefined()
    if (!langEvent.language) return
    const streamRes = await langEvent.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "turn-one" }] }],
      headers,
    })
    await readAllParts(streamRes.stream)

    expect(writeDeniedError).toContain("Permission denied")
    expect(harness.permissionAsserts).toEqual([
      { action: "bash", resources: ["git status"] },
      { action: "edit", resources: [join(dir, "blocked.txt")] },
    ])
    expect(harness.storageMap.get("session-state:alpha:oc-hard-1")).toMatchObject({
      acpSessionId: "h-s1",
      sentPromptCount: 1,
      sentMessageCount: 1,
    })

    const initialStorageSnapshot = Object.fromEntries(harness.storageMap.entries())
    const harnessRestarted = createHarnessContext({
      directory: dir,
      options: harness.ctx.options,
      initialStorage: initialStorageSnapshot,
    })
    useRestartHandler = true
    const cleanup2 = await setupAcpProvider(harnessRestarted.ctx, {
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void makeHardeningAgent().connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })
    if (cleanup2) cleanups.push(cleanup2)

    const restartedModel = harnessRestarted.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(restartedModel).toBeDefined()
    if (!restartedModel) return
    const langEv2: AISDKHooks["language"] = { model: restartedModel, sdk: {}, options: {} }
    for (const hook of harnessRestarted.languageHooks) {
      await hook(langEv2)
    }
    const headersRestart: Record<string, string> = {}
    for (const hook of harnessRestarted.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m-main") },
        kind: "primary",
        headers: headersRestart,
      })
    }
    expect(langEv2.language).toBeDefined()
    if (!langEv2.language) return
    const undoRes = await langEv2.language.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "turn-one" }] },
        { role: "assistant", content: [{ type: "text", text: "done" }] },
        { role: "user", content: [{ type: "text", text: "other-provider-q" }] },
        { role: "assistant", content: [{ type: "text", text: "other-provider-a" }] },
        { role: "user", content: [{ type: "text", text: "turn-three" }] },
      ],
      headers: headersRestart,
    })
    await readAllParts(undoRes.stream)
    expect(restartPrompts).toBe(1)
    expect(loadedPrompts.at(-1)).toEqual([
      "other-provider-q",
      "[Previous Assistant Turn]\nother-provider-a",
      "[User]\nturn-three",
    ])
  })

  test("routes cached LanguageModelV3 across plugin reloads by generation header and fails closed on retired generation", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-gen-router-"))
    tempDirs.push(dir)

    let gen1Prompts = 0
    let gen2Prompts = 0

    const makeGenAgent = (label: "gen1" | "gen2") => {
      const app = agent({ name: `gen-${label}` })
      app.onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      app.onRequest("session/new", async () => ({
        sessionId: `${label}-s1`,
        configOptions: [
          {
            id: "model",
            name: "Model",
            category: "model",
            type: "select",
            currentValue: "m1",
            options: [{ value: "m1", name: "Model 1" }],
          },
        ],
      }))
      app.onRequest("session/prompt", async ({ client }) => {
        if (label === "gen1") gen1Prompts++
        else gen2Prompts++
        await client.notify("session/update", {
          sessionId: `${label}-s1`,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: `served-by-${label}` } },
        })
        return { stopReason: "end_turn" }
      })
      return app
    }

    const harness1 = createHarnessContext({
      directory: dir,
      options: { servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } } },
    })
    const cleanup1 = await setupAcpProvider(harness1.ctx, {
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void makeGenAgent("gen1").connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })
    if (cleanup1) cleanups.push(cleanup1)

    await waitUntil(() => harness1.getProviderReloadCount() === 1)
    const model1 = harness1.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(model1).toBeDefined()
    if (!model1) return

    const sdkEv: AISDKHooks["sdk"] = { model: model1, package: "opencode-acp-provider:alpha", options: {} }
    for (const hook of harness1.sdkHooks) await hook(sdkEv)
    const sdk = sdkEv.sdk
    expect(sdk).toBeDefined()
    if (!sdk || typeof sdk !== "object" || !("languageModel" in sdk)) return
    const languageModelFactory: (id: string) => LanguageModelV3 = sdk.languageModel
    const cachedLanguageModel = languageModelFactory("m1")

    const sid = TestSessionId.make("oc-gen-1")
    const gen1Headers: Record<string, string> = {}
    for (const hook of harness1.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        kind: "primary",
        headers: gen1Headers,
      })
    }
    const gen1Id = gen1Headers["x-acp-generation"]
    expect(typeof gen1Id).toBe("string")
    expect(gen1Id?.length).toBeGreaterThan(0)

    const gen1Res = await cachedLanguageModel.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "turn1" }] }],
      headers: gen1Headers,
    })
    const gen1Parts = await readAllParts(gen1Res.stream)
    expect(gen1Parts.some((p) => p.type === "text-delta" && p.delta === "served-by-gen1")).toBe(true)
    expect(gen1Prompts).toBe(1)

    await cleanup1?.()

    const retiredRes = await cachedLanguageModel.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "turn-retired" }] }],
      headers: gen1Headers,
    })
    const retiredParts = await readAllParts(retiredRes.stream)
    const retiredErr = retiredParts.find((p) => p.type === "error")
    expect(retiredErr).toBeDefined()
    expect(gen1Prompts).toBe(1)

    const harness2 = createHarnessContext({
      directory: dir,
      options: { servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } } },
    })
    const cleanup2 = await setupAcpProvider(harness2.ctx, {
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void makeGenAgent("gen2").connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })
    if (cleanup2) cleanups.push(cleanup2)

    const gen2Headers: Record<string, string> = {}
    for (const hook of harness2.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        kind: "primary",
        headers: gen2Headers,
      })
    }
    expect(gen2Headers["x-acp-generation"]).not.toBe(gen1Id)

    const gen2Res = await cachedLanguageModel.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "turn2" }] }],
      headers: gen2Headers,
    })
    const gen2Parts = await readAllParts(gen2Res.stream)
    expect(gen2Parts.some((p) => p.type === "text-delta" && p.delta === "served-by-gen2")).toBe(true)
    expect(gen1Prompts).toBe(1)
    expect(gen2Prompts).toBe(1)

    const headerlessRes = await cachedLanguageModel.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "turn3-headerless" }] }],
    })
    const headerlessParts = await readAllParts(headerlessRes.stream)
    expect(headerlessParts.some((p) => p.type === "text-delta" && p.delta === "served-by-gen2")).toBe(true)
    expect(gen2Prompts).toBe(2)

    const otherDirHarness = createHarnessContext({
      directory: `${dir}-other`,
      options: { servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } } },
    })
    const otherTransformThrow: PluginRuntimeContext = {
      ...otherDirHarness.ctx,
      provider: {
        transform: async () => {
          throw new Error("transform failed")
        },
        reload: otherDirHarness.ctx.provider.reload,
      },
    }
    await expect(setupAcpProvider(otherTransformThrow)).rejects.toThrow("transform failed")
    expect(resolveLatestStore(`${dir}-other`, "acp:alpha")).toBeUndefined()
  })

  test("interrupts pending Effect permission fiber and runs finalizer on abort, premature steer, or operation authorize", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-fiber-perm-"))
    tempDirs.push(dir)
    const sampleFile = join(dir, "sample.txt")
    await writeFile(sampleFile, "hello fiber", "utf8")

    let finalizerCount = 0
    let pendingEntered = false
    let permissionOutcomeFromAgent = ""
    let mode: "perm-abort" | "perm-premature-steer" | "fs-abort" = "perm-abort"
    let fsErrorText = ""

    const makePermissionAgent = () => {
      const app = agent({ name: "fiber-perm-agent" })
      app.onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      app.onRequest("session/new", async () => ({
        sessionId: "fp-s1",
        configOptions: [
          {
            id: "model",
            name: "Model",
            category: "model",
            type: "select",
            currentValue: "m1",
            options: [{ value: "m1", name: "Model 1" }],
          },
        ],
      }))
      app.onRequest("session/prompt", async ({ client }) => {
        if (mode === "fs-abort") {
          try {
            await client.request("fs/read_text_file", { sessionId: "fp-s1", path: "sample.txt" })
          } catch (error) {
            fsErrorText = error instanceof Error ? error.message : String(error)
          }
          return { stopReason: "cancelled" }
        }
        const res = await client.request("session/request_permission", {
          sessionId: "fp-s1",
          toolCall: { toolCallId: "tc-1", title: "Run shell", kind: "execute", rawInput: { command: "sleep 10" } },
          options: [
            { optionId: "allow_once", kind: "allow_once", name: "Allow" },
            { optionId: "reject_once", kind: "reject_once", name: "Reject" },
          ],
        })
        if (typeof res === "object" && res !== null && "outcome" in res) {
          const outcomeObj = res.outcome
          if (typeof outcomeObj === "object" && outcomeObj !== null && "outcome" in outcomeObj) {
            permissionOutcomeFromAgent = String(outcomeObj.outcome)
          }
        }
        return { stopReason: "cancelled" }
      })
      return app
    }

    const harness = createHarnessContext({
      directory: dir,
      options: { servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } } },
      assertEffect: () =>
        Effect.callback<void, Error>((_resume) => {
          pendingEntered = true
          return Effect.sync(() => {
            finalizerCount++
          })
        }),
    })
    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void makePermissionAgent().connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => harness.getProviderReloadCount() === 1)
    const model = harness.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(model).toBeDefined()
    if (!model) return

    const langEv: AISDKHooks["language"] = { model, sdk: {}, options: {} }
    for (const hook of harness.languageHooks) await hook(langEv)
    expect(langEv.language).toBeDefined()
    if (!langEv.language) return

    const sid = TestSessionId.make("oc-fiber-1")
    const headers: Record<string, string> = {}
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        kind: "primary",
        headers,
      })
    }

    const turnAbort = new AbortController()
    const streamRes = await langEv.language.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "hang on permission" }] }],
      headers,
      abortSignal: turnAbort.signal,
    })

    await waitUntil(() => pendingEntered)
    expect(finalizerCount).toBe(0)

    turnAbort.abort()
    await readAllParts(streamRes.stream)

    await waitUntil(() => finalizerCount === 1)
    expect(finalizerCount).toBe(1)
    expect(permissionOutcomeFromAgent).toBe("cancelled")

    mode = "perm-premature-steer"
    pendingEntered = false
    permissionOutcomeFromAgent = ""
    const steerStream = await langEv.language.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "hang on permission" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "premature perm turn" }] },
      ],
      headers,
    })
    await waitUntil(() => pendingEntered)
    harness.pushEvent({
      id: "ev-premature-steer",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-fiber-1", seq: 1, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-premature-steer"),
        item: { type: "user", payload: { text: "steer" }, delivery: "steer" },
      },
    })
    await readAllParts(steerStream.stream)
    await waitUntil(() => finalizerCount === 2)
    expect(permissionOutcomeFromAgent).toBe("cancelled")

    mode = "fs-abort"
    pendingEntered = false
    const fsAbort = new AbortController()
    const fsStream = await langEv.language.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "hang on permission" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "premature perm turn" }] },
        { role: "assistant", content: [{ type: "text", text: "ok2" }] },
        { role: "user", content: [{ type: "text", text: "fs perm abort" }] },
      ],
      headers,
      abortSignal: fsAbort.signal,
    })
    await waitUntil(() => pendingEntered)
    fsAbort.abort()
    await readAllParts(fsStream.stream)
    await waitUntil(() => finalizerCount === 3)
    expect(fsErrorText).toContain("Permission interrupted")
  })

  test("executes default @opencode/plugin/effect entrypoint inside Effect.scoped with acquireRelease and runtime runFork", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-effect-entry-"))
    tempDirs.push(dir)

    const outcomeFile = join(dir, "perm-outcome.txt")
    const inlineAgent = [
      'import { createInterface } from "node:readline";',
      'import { writeFileSync } from "node:fs";',
      "const rl = createInterface({ input: process.stdin });",
      'const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");',
      "let promptReqId;",
      'rl.on("line", (line) => {',
      "  if (!line.trim()) return;",
      "  const req = JSON.parse(line);",
      '  if (req.method === "initialize") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: false } } });",
      '  } else if (req.method === "session/new") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { sessionId: 'eff-s1' } });",
      '  } else if (req.method === "session/close") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: {} });",
      '  } else if (req.method === "session/prompt") {',
      "    promptReqId = req.id;",
      "    send({ jsonrpc: '2.0', id: 99, method: 'session/request_permission', params: { sessionId: 'eff-s1', toolCall: { toolCallId: 'tc-eff', title: 'Read', kind: 'read', rawInput: { path: 'a.txt' } }, options: [{ optionId: 'allow', name: 'Allow', kind: 'allow_once' }, { optionId: 'reject', name: 'Reject', kind: 'reject_once' }] } });",
      "  } else if (req.id === 99) {",
      "    const outcome = req.result?.outcome?.outcome ?? 'unknown';",
      `    writeFileSync(${JSON.stringify(outcomeFile)}, String(outcome));`,
      "    if (promptReqId !== undefined) send({ jsonrpc: '2.0', id: promptReqId, result: { stopReason: 'cancelled' } });",
      "  }",
      "});",
    ].join("\n")

    const TestService = EffectContext.Service<{ readonly tag: string }>("TestEffectService")
    const queue = await Effect.runPromise(Queue.unbounded<unknown>())
    const registeredProviders: string[] = []
    const registeredModels: Array<Parameters<ProviderEditorArg["add"]>[0]["models"][number]> = []
    const languageHooks: Array<(ev: AISDKHooks["language"]) => Effect.Effect<void, unknown>> = []
    const modelRequestHooks: Array<(ev: SessionModelRequest) => Effect.Effect<void, unknown>> = []
    let permissionEntered = false
    let permissionFinalizerRan = false
    let observedServiceTag: string | undefined

    const matchesTarget = <T>(_v: unknown): _v is T => true
    const coerceEffect = <T>(v: unknown): T => {
      if (matchesTarget<T>(v)) return v
      throw new Error("unreachable")
    }

    const fakeEffectCtx = coerceEffect<EffectPluginContext>({
      app: {},
      location: { directory: TestAbsolutePath.make(dir) },
      options: {
        servers: {
          alpha: { command: process.execPath, args: ["-e", inlineAgent], name: "Alpha", models: ["m1"] },
        },
      },
      storage: {
        get: () => Effect.succeed(undefined),
        set: () => Effect.void,
        remove: () => Effect.void,
      },
      model: {
        default: () => Effect.succeed({ location: { directory: TestAbsolutePath.make(dir) }, data: undefined }),
      },
      provider: {
        transform: (cb: (editor: ProviderEditorArg) => void) =>
          Effect.sync(() => {
            cb({
              list: () => [],
              get: () => undefined,
              add: (entry) => {
                registeredProviders.push(String(entry.info.id))
                registeredModels.push(...entry.models)
              },
              update: () => {},
              remove: () => {},
              models: { set: () => {}, update: () => {}, remove: () => {} },
            })
            return { dispose: Effect.void }
          }),
        reload: () => Effect.void,
      },
      integration: {
        transform: () => Effect.succeed({ dispose: Effect.void }),
        reload: () => Effect.void,
        connection: {
          active: () => Effect.succeed(undefined),
          resolve: () => Effect.succeed(undefined),
          status: () => Effect.void,
        },
      },
      aisdk: {
        hook: (name: string, cb: (ev: AISDKHooks["language"]) => Effect.Effect<void, unknown>) =>
          Effect.sync(() => {
            if (name === "language") languageHooks.push(cb)
            return { dispose: Effect.void }
          }),
      },
      session: {
        get: () => Effect.succeed({}),
        hook: (name: string, cb: (ev: SessionModelRequest) => Effect.Effect<void, unknown>) =>
          Effect.sync(() => {
            if (name === "model.request") modelRequestHooks.push(cb)
            return { dispose: Effect.void }
          }),
      },
      permission: {
        assert: () =>
          Effect.gen(function* () {
            const svc = yield* TestService
            observedServiceTag = svc.tag
            permissionEntered = true
            yield* Effect.callback<void, Error>(() =>
              Effect.sync(() => {
                permissionFinalizerRan = true
              }),
            )
          }),
      },
      event: {
        subscribe: () => Stream.fromQueue(queue),
      },
    })

    const runEffectProgram = Effect.scoped(
      Effect.gen(function* () {
        yield* coerceEffect<Effect.Effect<void, never>>(defaultPlugin.effect(fakeEffectCtx))
        expect(registeredProviders).toEqual(["acp:alpha"])
        expect(resolveLatestStore(dir, "acp:alpha")).toBeDefined()
        const service = yield* TestService
        expect(service.tag).toBe("ok")

        const model = registeredModels[0]
        expect(model).toBeDefined()
        if (!model || !modelRequestHooks[0] || !languageHooks[0]) {
          throw new Error("missing model or hooks")
        }

        const sid = TestSessionId.make("oc-effect-entry-1")
        const headers: Record<string, string> = {}
        yield* coerceEffect<Effect.Effect<void, never>>(
          modelRequestHooks[0]({
            sessionID: sid,
            agent: Agent.ID.make("build"),
            model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
            kind: "primary",
            headers,
          }),
        )
        const langEv: AISDKHooks["language"] = { model, sdk: {}, options: {} }
        yield* coerceEffect<Effect.Effect<void, never>>(languageHooks[0](langEv))
        expect(langEv.language).toBeDefined()
        if (!langEv.language) return

        const turnAbort = new AbortController()
        const streamRes = yield* Effect.promise(
          () =>
            langEv.language?.doStream({
              prompt: [{ role: "user", content: [{ type: "text", text: "trigger effect permission" }] }],
              headers,
              abortSignal: turnAbort.signal,
            }) ?? Promise.reject(new Error("missing language")),
        )
        const streamDone = readAllParts(streamRes.stream)
        yield* Effect.promise(() => waitUntil(() => permissionEntered))
        expect(observedServiceTag).toBe("ok")
        turnAbort.abort()
        yield* Effect.promise(() => streamDone)
        yield* Effect.promise(() => waitUntil(() => permissionFinalizerRan))
        const recordedOutcome = yield* Effect.promise(async () => {
          for (let attempt = 0; attempt < 100; attempt++) {
            const raw = await readFile(outcomeFile, "utf8").catch(() => "")
            if (raw) return raw
            await Bun.sleep(10)
          }
          return ""
        })
        expect(recordedOutcome).toBe("cancelled")
      }).pipe(Effect.provideService(TestService, { tag: "ok" })),
    )

    await Effect.runPromise(coerceEffect<Effect.Effect<void, never, never>>(runEffectProgram))
    expect(resolveLatestStore(dir, "acp:alpha")).toBeUndefined()
    expect(permissionFinalizerRan).toBe(true)
    await Effect.runPromise(Queue.shutdown(queue))
  })

  test("handles inbox steer, ignores self and non-user messages, supports -32800 cancel, cancel-grace timeout, and early withdrawal", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-inbox-steer-"))
    tempDirs.push(dir)

    const sessionNewIds: string[] = []
    const promptsReceived: Array<{ readonly sessionId: string; readonly text: string }> = []
    let releaseFirstTurn: (() => void) | undefined
    let firstTurnCancelled = false
    let turnNumber = 0
    let releaseEarlyTurn: (() => void) | undefined
    let earlyTurnCancelled = false
    let releasePromotingTurn: (() => void) | undefined
    let promotingTurnCancelled = false
    let openTurn4Gate: (() => void) | undefined
    let enterTurn4Gate = false
    let reject32800OnCancel = false

    const makeSteerAgent = () => {
      const app = agent({ name: "steer-agent" })
      app.onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: true },
      }))
      app.onRequest("session/new", async () => {
        const id = `steer-s${sessionNewIds.length + 1}`
        sessionNewIds.push(id)
        return {
          sessionId: id,
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m1",
              options: [{ value: "m1", name: "Model 1" }],
            },
          ],
        }
      })
      app.onNotification("session/cancel", async () => {
        if (turnNumber === 1) {
          firstTurnCancelled = true
          releaseFirstTurn?.()
        } else if (turnNumber === 3) {
          promotingTurnCancelled = true
          releasePromotingTurn?.()
        } else if (turnNumber === 4) {
          earlyTurnCancelled = true
          releaseEarlyTurn?.()
        }
      })
      app.onRequest("session/prompt", async ({ client, params: rawParams }) => {
        turnNumber++
        const currentTurn = turnNumber
        const params = Schema.decodeUnknownSync(
          Schema.Struct({
            sessionId: Schema.String,
            prompt: Schema.Array(Schema.Struct({ text: Schema.optional(Schema.String) })),
          }),
        )(rawParams)
        const text = params.prompt.map((b) => b.text ?? "").join("\n")
        promptsReceived.push({ sessionId: params.sessionId, text })

        if (currentTurn === 4 && enterTurn4Gate) {
          await new Promise<void>((resolve) => {
            openTurn4Gate = resolve
          })
        }

        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: `start-${currentTurn}` } },
        })

        if (currentTurn === 1) {
          await new Promise<void>((resolve) => {
            releaseFirstTurn = resolve
          })
          return { stopReason: firstTurnCancelled ? "cancelled" : "end_turn" }
        }
        if (currentTurn === 3) {
          await new Promise<void>((resolve) => {
            releasePromotingTurn = resolve
          })
          if (reject32800OnCancel) {
            throw new RequestError(-32800, "Request cancelled")
          }
          return { stopReason: promotingTurnCancelled ? "cancelled" : "end_turn" }
        }
        if (currentTurn === 4) {
          await new Promise<void>((resolve) => {
            releaseEarlyTurn = resolve
          })
          return { stopReason: earlyTurnCancelled ? "cancelled" : "end_turn" }
        }
        return { stopReason: "end_turn" }
      })
      return app
    }

    const harness = createHarnessContext({
      directory: dir,
      options: { servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } } },
    })
    const cleanup = await setupAcpProvider(harness.ctx, {
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void makeSteerAgent().connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })
    if (cleanup) cleanups.push(cleanup)

    await waitUntil(() => harness.getProviderReloadCount() === 1)
    const model = harness.providers.get(Provider.ID.make("acp:alpha"))?.models[0]
    expect(model).toBeDefined()
    if (!model) return

    const langEv: AISDKHooks["language"] = { model, sdk: {}, options: {} }
    for (const hook of harness.languageHooks) await hook(langEv)
    expect(langEv.language).toBeDefined()
    if (!langEv.language) return
    const lm = langEv.language

    const sid = TestSessionId.make("oc-steer-1")
    const headers: Record<string, string> = {}
    for (const hook of harness.recordedHooks.modelRequest) {
      await hook({
        sessionID: sid,
        agent: Agent.ID.make("build"),
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        kind: "primary",
        headers,
      })
    }

    for (const hook of harness.recordedHooks.context) {
      await hook({
        sessionID: sid,
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        messages: [{ id: "msg-own-1" }],
      })
    }

    const turn1Stream = await lm.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "first turn" }] }],
      headers,
    })
    await waitUntil(() => turnNumber === 1)

    for (const hook of harness.recordedHooks.context) {
      await hook({
        sessionID: sid,
        model: { providerID: Provider.ID.make("acp:alpha"), id: Model.ID.make("m1") },
        messages: [{ id: "msg-aux-2" }],
      })
    }

    harness.pushEvent({
      id: "ev-self",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-steer-1", seq: 1, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-own-1"),
        item: { type: "user", payload: { text: "first turn" }, delivery: "steer" },
      },
    })
    harness.pushEvent({
      id: "ev-non-user",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-steer-1", seq: 2, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-synth-1"),
        item: { type: "synthetic", payload: { text: "wake" }, delivery: "queue" },
      },
    })
    harness.pushEvent({
      id: "ev-non-user-promote",
      created: Date.now(),
      type: "session.inbox.delivery.changed",
      durable: { aggregateID: "oc-steer-1", seq: 3, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-synth-1"),
        delivery: "steer",
      },
    })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(firstTurnCancelled).toBe(false)

    harness.pushEvent({
      id: "ev-steer",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-steer-1", seq: 4, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-steer-2"),
        item: { type: "user", payload: { text: "steered follow-up" }, delivery: "steer" },
      },
    })

    const turn1Parts = await readAllParts(turn1Stream.stream)
    expect(firstTurnCancelled).toBe(true)
    expect(turn1Parts.some((p) => p.type === "finish")).toBe(true)
    expect(turn1Parts.find((p) => p.type === "finish")).toMatchObject({
      type: "finish",
      finishReason: { unified: "stop", raw: "cancelled" },
    })

    const turn2Stream = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first turn" }] },
        { role: "assistant", content: [{ type: "text", text: "start-1" }] },
        { role: "user", content: [{ type: "text", text: "steered follow-up" }] },
      ],
      headers,
    })
    await readAllParts(turn2Stream.stream)
    expect(sessionNewIds).toEqual(["steer-s1", "steer-s2"])
    expect(promptsReceived[1]).toEqual({ sessionId: "steer-s2", text: "steered follow-up" })

    reject32800OnCancel = true
    const turn3Stream = await lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first turn" }] },
        { role: "assistant", content: [{ type: "text", text: "start-1" }] },
        { role: "user", content: [{ type: "text", text: "steered follow-up" }] },
        { role: "assistant", content: [{ type: "text", text: "start-2" }] },
        { role: "user", content: [{ type: "text", text: "third turn" }] },
      ],
      headers,
    })
    await waitUntil(() => turnNumber === 3)

    harness.pushEvent({
      id: "ev-q",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-steer-1", seq: 5, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-promoted"),
        item: { type: "user", payload: { text: "promoted" }, delivery: "queue" },
      },
    })
    await new Promise((resolve) => setTimeout(resolve, 20))
    expect(promotingTurnCancelled).toBe(false)

    harness.pushEvent({
      id: "ev-promote",
      created: Date.now(),
      type: "session.inbox.delivery.changed",
      durable: { aggregateID: "oc-steer-1", seq: 6, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-promoted"),
        delivery: "steer",
      },
    })
    const turn3Parts = await readAllParts(turn3Stream.stream)
    expect(promotingTurnCancelled).toBe(true)
    expect(turn3Parts.some((p) => p.type === "error")).toBe(false)
    expect(turn3Parts.some((p) => p.type === "finish")).toBe(true)
    expect(turn3Parts.find((p) => p.type === "finish")).toMatchObject({
      type: "finish",
      finishReason: { unified: "stop", raw: "cancelled" },
    })

    enterTurn4Gate = true
    const turn4StreamPromise = lm.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first turn" }] },
        { role: "assistant", content: [{ type: "text", text: "start-1" }] },
        { role: "user", content: [{ type: "text", text: "steered follow-up" }] },
        { role: "assistant", content: [{ type: "text", text: "start-2" }] },
        { role: "user", content: [{ type: "text", text: "third turn" }] },
        { role: "assistant", content: [{ type: "text", text: "start-3" }] },
        { role: "user", content: [{ type: "text", text: "fourth turn" }] },
      ],
      headers,
    })
    await waitUntil(() => turnNumber === 4)
    harness.pushEvent({
      id: "ev-withdraw-add",
      created: Date.now(),
      type: "session.inbox.enqueued",
      durable: { aggregateID: "oc-steer-1", seq: 7, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-withdrawn"),
        item: { type: "user", payload: { text: "nevermind" }, delivery: "steer" },
      },
    })
    harness.pushEvent({
      id: "ev-withdraw-cancel",
      created: Date.now(),
      type: "session.inbox.cancelled",
      durable: { aggregateID: "oc-steer-1", seq: 8, version: 1 },
      data: {
        sessionID: sid,
        inboxID: TestMessageId.make("msg-withdrawn"),
      },
    })
    await new Promise((resolve) => setTimeout(resolve, 10))
    openTurn4Gate?.()
    const turn4Stream = await turn4StreamPromise
    await waitUntil(() => releaseEarlyTurn !== undefined)
    await new Promise((resolve) => setTimeout(resolve, 15))
    expect(earlyTurnCancelled).toBe(false)
    releaseEarlyTurn?.()
    await readAllParts(turn4Stream.stream)
    expect(earlyTurnCancelled).toBe(false)

    const hungConfig = parsePluginConfig({
      servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } },
    })
    const hungServer = hungConfig.servers[0]
    expect(hungServer).toBeDefined()
    if (!hungServer) return

    let hungPromptCalls = 0
    let hungSessions = 0
    let hungChunkSeen = false
    let releaseHungTurn: (() => void) | undefined
    const hungApp = agent({ name: "hung-steer-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => {
        hungSessions++
        return { sessionId: `hung-s${hungSessions}` }
      })
      .onNotification("session/cancel", async () => {})
      .onRequest("session/close", async () => ({}))
      .onRequest("session/prompt", async ({ client, params }) => {
        hungPromptCalls++
        if (hungPromptCalls === 1) {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "hanging" } },
          })
          await new Promise<void>((resolve) => {
            releaseHungTurn = resolve
          })
        }
        return { stopReason: "end_turn" }
      })

    const hungStore = new AcpSessionStore({
      server: hungServer,
      defaultCwd: dir,
      cancelGraceMs: 25,
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void hungApp.connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
    })

    try {
      const turn1Promise = hungStore.runPromptTurn({
        opencodeSessionId: "hung-oc-1",
        agent: "build",
        kind: "primary",
        modelId: "m1",
        prompt: [{ role: "user", content: [{ type: "text", text: "hang me" }] }],
        onUpdate: () => {
          hungChunkSeen = true
        },
      })
      await waitUntil(() => hungChunkSeen)

      hungStore.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "hung-oc-1",
        inboxID: "steer-hung",
        itemType: "user",
        delivery: "steer",
      })

      let turn1ErrorName: string | undefined
      try {
        await turn1Promise
      } catch (error) {
        if (error instanceof Error) {
          turn1ErrorName = error.name
        }
      }
      expect(turn1ErrorName).toBe("CancelTimeoutError")

      const turn2Result = await hungStore.runPromptTurn({
        opencodeSessionId: "hung-oc-1",
        agent: "build",
        kind: "primary",
        modelId: "m1",
        prompt: [{ role: "user", content: [{ type: "text", text: "after timeout" }] }],
        onUpdate: () => {},
      })
      expect(turn2Result.stopReason).toBe("end_turn")
      expect(hungSessions).toBe(2)
    } finally {
      releaseHungTurn?.()
      await hungStore.closeAll()
    }
  })

  test("isolates concurrent ephemeral permissions from shared primary turn and cancels preparing turns before session/prompt", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-isolation-prep-"))
    tempDirs.push(dir)
    await writeFile(join(dir, "eph.txt"), "ephemeral-ok", "utf8")

    const cfg = parsePluginConfig({
      servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1", "m2"] } },
    })
    const server = cfg.servers[0]
    expect(server).toBeDefined()
    if (!server) return

    let sessions = 0
    let primaryCancelled = false
    let releasePrimary: (() => void) | undefined
    let releaseConfig: (() => void) | undefined
    let configEntered = false
    let prepPromptCalls = 0
    let ephAuthEntered = false
    let releaseEphAuth: (() => void) | undefined
    let ephSignalAbortedDuringPrimaryCancel = false

    const isoApp = agent({ name: "iso-prep-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => {
        sessions++
        return {
          sessionId: `iso-s${sessions}`,
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m1",
              options: [
                { value: "m1", name: "M1" },
                { value: "m2", name: "M2" },
              ],
            },
          ],
        }
      })
      .onRequest("session/set_config_option", async () => {
        configEntered = true
        await new Promise<void>((resolve) => {
          releaseConfig = resolve
        })
        return { configOptions: [] }
      })
      .onNotification("session/cancel", async ({ params }) => {
        if (params.sessionId === "iso-s1") {
          primaryCancelled = true
          releasePrimary?.()
        }
      })
      .onRequest("session/close", async () => ({}))
      .onRequest("session/prompt", async ({ client, params: raw }) => {
        const params = Schema.decodeUnknownSync(
          Schema.Struct({
            sessionId: Schema.String,
            prompt: Schema.Array(Schema.Struct({ text: Schema.optional(Schema.String) })),
          }),
        )(raw)
        if (params.sessionId === "iso-s1") {
          await new Promise<void>((resolve) => {
            releasePrimary = resolve
          })
          return { stopReason: primaryCancelled ? "cancelled" : "end_turn" }
        }
        if (params.sessionId === "iso-s2") {
          await client.request("fs/read_text_file", { sessionId: "iso-s2", path: join(dir, "eph.txt") })
          return { stopReason: "end_turn" }
        }
        prepPromptCalls++
        return { stopReason: "end_turn" }
      })

    const store = new AcpSessionStore({
      server,
      defaultCwd: dir,
      connectClient: async (app) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void isoApp.connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(app, ndJsonStream(c2a.writable, a2c.readable))
      },
      onAuthorizeOperation: async (req) => {
        if (req.action === "read") {
          ephAuthEntered = true
          await new Promise<void>((resolve) => {
            releaseEphAuth = resolve
          })
          ephSignalAbortedDuringPrimaryCancel = req.signal?.aborted ?? false
        }
      },
    })

    try {
      const primaryPromise = store.runPromptTurn({
        opencodeSessionId: "oc-shared",
        agent: "build",
        kind: "primary",
        modelId: "m1",
        prompt: [{ role: "user", content: [{ type: "text", text: "primary before update" }] }],
        onUpdate: () => {},
      })
      await waitUntil(() => sessions === 1)

      store.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "oc-shared",
        inboxID: "steer-shared",
        itemType: "user",
        delivery: "steer",
      })

      const ephPromise = store.runPromptTurn({
        opencodeSessionId: "oc-shared",
        agent: "build",
        kind: "title",
        modelId: "m1",
        prompt: [{ role: "user", content: [{ type: "text", text: "ephemeral read" }] }],
        onUpdate: () => {},
      })
      await waitUntil(() => ephAuthEntered)
      expect(primaryCancelled).toBe(false)

      await store.cancelActiveTurn("oc-shared")
      const primaryResult = await primaryPromise
      expect(primaryResult.stopReason).toBe("cancelled")
      expect(primaryResult.steered).toBeUndefined()
      expect(primaryCancelled).toBe(true)

      releaseEphAuth?.()
      const ephResult = await ephPromise
      expect(ephResult.stopReason).toBe("end_turn")
      expect(ephSignalAbortedDuringPrimaryCancel).toBe(false)

      const prepPromise = store.runPromptTurn({
        opencodeSessionId: "oc-prep",
        agent: "build",
        kind: "primary",
        modelId: "m2",
        prompt: [{ role: "user", content: [{ type: "text", text: "cancel while preparing" }] }],
        onUpdate: () => {},
      })
      await waitUntil(() => configEntered)
      await store.cancelActiveTurn("oc-prep")
      const prepResult = await prepPromise
      expect(prepResult.stopReason).toBe("cancelled")
      expect(prepPromptCalls).toBe(0)
    } finally {
      releaseConfig?.()
      releasePrimary?.()
      releaseEphAuth?.()
      await store.closeAll()
    }
  })

  test("handles steer with abortSignal race, natural end_turn race, and non--32800 prompt errors without wedging primarySessions", async () => {
    const dir = await mkdtemp(join(tmpdir(), "opencode-acp-steer-edge-"))
    tempDirs.push(dir)

    const cfg = parsePluginConfig({
      servers: { alpha: { command: "alpha-acp", name: "Alpha", models: ["m1"] } },
    })
    const server = cfg.servers[0]
    expect(server).toBeDefined()
    if (!server) return

    let sessionSeq = 0
    let turnSeq = 0
    const closedSessions: string[] = []
    const retiredSessions: string[] = []
    let releaseRaceTurn: (() => void) | undefined
    let releaseErrTurn: (() => void) | undefined
    let mode: "abort-race" | "end-turn-race" | "non-32800-err" | "recovery" = "abort-race"

    const app = agent({ name: "steer-edge-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => {
        sessionSeq++
        return { sessionId: `edge-s${sessionSeq}` }
      })
      .onNotification("session/cancel", async () => {
        if (mode === "abort-race") {
          releaseRaceTurn?.()
        } else if (mode === "non-32800-err") {
          releaseErrTurn?.()
        }
      })
      .onRequest("session/close", async ({ params }) => {
        const parsed = Schema.decodeUnknownSync(Schema.Struct({ sessionId: Schema.String }))(params)
        closedSessions.push(parsed.sessionId)
        return {}
      })
      .onRequest("session/prompt", async ({ client, params }) => {
        turnSeq++
        const parsed = Schema.decodeUnknownSync(Schema.Struct({ sessionId: Schema.String }))(params)
        await client.notify("session/update", {
          sessionId: parsed.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: `chunk-${turnSeq}` } },
        })
        if (mode === "abort-race") {
          await new Promise<void>((resolve) => {
            releaseRaceTurn = resolve
          })
          return { stopReason: "cancelled" }
        }
        if (mode === "end-turn-race") {
          return { stopReason: "end_turn" }
        }
        if (mode === "non-32800-err") {
          await new Promise<void>((resolve) => {
            releaseErrTurn = resolve
          })
          throw new RequestError(-32603, "Internal agent failure during cancel")
        }
        return { stopReason: "end_turn" }
      })

    const store = new AcpSessionStore({
      server,
      defaultCwd: dir,
      onSessionRetired: (sessionId) => {
        retiredSessions.push(sessionId)
      },
      connectClient: async (targetApp) => {
        const c2a = new TransformStream<Uint8Array, Uint8Array>()
        const a2c = new TransformStream<Uint8Array, Uint8Array>()
        void app.connect(ndJsonStream(a2c.writable, c2a.readable))
        return connectAppWithStream(targetApp, ndJsonStream(c2a.writable, a2c.readable))
      },
    })

    const lm = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "m1",
      store,
    })

    try {
      const abortController = new AbortController()
      let seenChunk1 = false
      const raceTurn = store.runPromptTurn({
        opencodeSessionId: "oc-race",
        agent: "build",
        kind: "primary",
        modelId: "m1",
        prompt: [{ role: "user", content: [{ type: "text", text: "race-abort" }] }],
        signal: abortController.signal,
        onUpdate: () => {
          seenChunk1 = true
        },
      })
      await waitUntil(() => seenChunk1)
      abortController.abort()
      store.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "oc-race",
        inboxID: "steer-after-abort",
        itemType: "user",
        delivery: "steer",
      })
      const raceResult = await raceTurn
      expect(raceResult.stopReason).toBe("cancelled")
      expect(raceResult.steered).toBeUndefined()

      mode = "abort-race"
      releaseRaceTurn = undefined
      const abortController2 = new AbortController()
      const streamRace = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "steer-then-abort" }] }],
        headers: { "x-opencode-session-id": "oc-race-2", "x-opencode-kind": "primary" },
        abortSignal: abortController2.signal,
      })
      await waitUntil(() => releaseRaceTurn !== undefined)
      store.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "oc-race-2",
        inboxID: "steer-first",
        itemType: "user",
        delivery: "steer",
      })
      abortController2.abort()
      const streamRaceParts = await readAllParts(streamRace.stream)
      expect(streamRaceParts.find((p) => p.type === "finish")).toMatchObject({
        type: "finish",
        finishReason: { unified: "other", raw: "cancelled" },
      })

      mode = "end-turn-race"
      const endTurnStream = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "natural-end" }] }],
        headers: { "x-opencode-session-id": "oc-end", "x-opencode-kind": "primary" },
      })
      store.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "oc-end",
        inboxID: "steer-late",
        itemType: "user",
        delivery: "steer",
      })
      const endTurnParts = await readAllParts(endTurnStream.stream)
      expect(endTurnParts.find((p) => p.type === "finish")).toMatchObject({
        type: "finish",
        finishReason: { unified: "stop", raw: "end_turn" },
      })

      mode = "non-32800-err"
      const errStream = await lm.doStream({
        prompt: [{ role: "user", content: [{ type: "text", text: "err-on-cancel" }] }],
        headers: { "x-opencode-session-id": "oc-err", "x-opencode-kind": "primary" },
      })
      await waitUntil(() => releaseErrTurn !== undefined)
      store.handleInboxEvent({
        type: "session.inbox.enqueued",
        sessionID: "oc-err",
        inboxID: "steer-err",
        itemType: "user",
        delivery: "steer",
      })
      const errParts = await readAllParts(errStream.stream)
      expect(errParts.find((p) => p.type === "finish")).toMatchObject({
        type: "finish",
        finishReason: { unified: "stop", raw: "cancelled" },
      })
      expect(retiredSessions).toEqual(["oc-err"])
      await waitUntil(() => closedSessions.length === 1)

      mode = "recovery"
      const prevSessions = sessionSeq
      const recoveryStream = await lm.doStream({
        prompt: [
          { role: "user", content: [{ type: "text", text: "err-on-cancel" }] },
          { role: "assistant", content: [{ type: "text", text: "chunk-4" }] },
          { role: "user", content: [{ type: "text", text: "recovered" }] },
        ],
        headers: { "x-opencode-session-id": "oc-err", "x-opencode-kind": "primary" },
      })
      const recoveryParts = await readAllParts(recoveryStream.stream)
      expect(sessionSeq).toBe(prevSessions + 1)
      expect(recoveryParts.find((p) => p.type === "finish")).toMatchObject({
        type: "finish",
        finishReason: { unified: "stop", raw: "end_turn" },
      })
    } finally {
      releaseRaceTurn?.()
      releaseErrTurn?.()
      await store.closeAll()
    }
  })
})
