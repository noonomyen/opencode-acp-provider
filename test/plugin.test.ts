import { agent, ndJsonStream, PROTOCOL_VERSION } from "@agentclientprotocol/sdk"
import type { LanguageModelV3, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { Agent, Model, Provider } from "@opencode/plugin"
import type { AISDKHooks } from "@opencode/plugin/promise/aisdk"
import type { SelectedEvent } from "@opencode/client/promise/api"
import type { Registration } from "@opencode/plugin/promise/registration"
import type { SessionIdle, SessionModelRequest, SessionRetry } from "@opencode/plugin/promise/session"
import { Schema } from "effect"
import { afterEach, describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { connectAppWithStream } from "../src/acp/process"
import { setupAcpProvider, type PluginRuntimeContext } from "../src/index"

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
}) {
  const storageMap = new Map<string, Schema.Json>(Object.entries(input.initialStorage ?? {}))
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
    modelRequest: Array<(input: SessionModelRequest) => Promise<void> | void>
    retry: Array<(input: SessionRetry) => Promise<void> | void>
    idle: Array<(input: SessionIdle) => Promise<void> | void>
  } = {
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
    if (args[0] === "model.request") {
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
      get: async (key) => storageMap.get(key),
      set: async (key, value) => {
        storageMap.set(key, value)
      },
      remove: async (key) => {
        storageMap.delete(key)
      },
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
      hook: hookImpl,
    },
    permission: {
      assert: async (req) => {
        permissionAsserts.push({ action: req.action, resources: req.resources })
      },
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
    expect(registered.models[0]?.limit.context).toBe(64_000)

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
    expect(reloadedModels?.[0]?.limit.context).toBe(256_000)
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
})
