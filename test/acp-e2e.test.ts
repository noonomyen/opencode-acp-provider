import { agent, ndJsonStream, PROTOCOL_VERSION, RequestError, type AgentApp } from "@agentclientprotocol/sdk"
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { Schema } from "effect"
import { afterEach, describe, expect, test } from "bun:test"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { startAcpProcess, connectAppWithStream, createSubprocessStream } from "../src/acp/process"
import { AcpSessionStore, buildPromptBlocks } from "../src/acp/session-store"
import { AcpLanguageModel } from "../src/aisdk/language-model"
import { parsePluginConfig, type AcpServerConfig, type ModelConfig } from "../src/config"

function createLoopbackStreams() {
  const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
  const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
  return {
    clientStream: ndJsonStream(clientToAgent.writable, agentToClient.readable),
    agentStream: ndJsonStream(agentToClient.writable, clientToAgent.readable),
  }
}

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

function makeServerConfig(cwd: string): AcpServerConfig {
  const parsed = parsePluginConfig({
    servers: {
      test: {
        command: "test-agent",
        cwd,
        models: [{ id: "default", name: "Default" }],
        capabilities: { fs: true, terminal: true },
      },
    },
  })
  const server = parsed.servers[0]
  if (!server) throw new Error("Expected test server config")
  return server
}

function userPrompt(text: string): LanguageModelV3Prompt {
  return [{ role: "user", content: [{ type: "text", text }] }]
}

describe("ACP protocol e2e", () => {
  const tempDirs: string[] = []
  const stores: AcpSessionStore[] = []

  afterEach(async () => {
    while (stores.length > 0) {
      const store = stores.pop()
      if (store) await store.closeAll()
    }
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()
      if (dir) await rm(dir, { recursive: true, force: true })
    }
  })

  test("handles initialize, model discovery, delta prompts, ephemeral sessions, fs/*, terminal/*, and permissions", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-e2e-"))
    tempDirs.push(workDir)
    await Bun.write(join(workDir, "hello.txt"), "line1\nline2\nline3\n")

    const server = makeServerConfig(workDir)
    const receivedPrompts: Array<{ sessionId: string; texts: string[] }> = []
    const setConfigCalls: Array<{ sessionId: string; configId: string; value: string | boolean }> = []
    const discoveredBatches: Array<readonly ModelConfig[]> = []
    let seenCapabilities: unknown
    let fsEscapeError = ""
    let terminalOutput = ""
    let permissionOutcome: unknown
    let sessionSeq = 0

    const agentApp: AgentApp = agent({ name: "e2e-agent" })
      .onRequest("initialize", async ({ params }) => {
        seenCapabilities = params.clientCapabilities
        return {
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: {
            loadSession: false,
            promptCapabilities: { image: false, embeddedContext: false },
          },
          authMethods: [],
        }
      })
      .onRequest("session/new", async () => {
        const sessionId = `acp-${++sessionSeq}`
        return {
          sessionId,
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "alpha",
              options: [
                { value: "alpha", name: "Alpha" },
                { value: "beta", name: "Beta" },
              ],
            },
          ],
        }
      })
      .onRequest("session/set_config_option", async ({ params }) => {
        setConfigCalls.push({
          sessionId: params.sessionId,
          configId: params.configId,
          value: params.value,
        })
        return {
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select" as const,
              currentValue: typeof params.value === "string" ? params.value : "alpha",
              options: [
                { value: "alpha", name: "Alpha" },
                { value: "beta", name: "Beta" },
              ],
            },
          ],
        }
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        const texts = params.prompt
          .filter((item): item is { type: "text"; text: string } => item.type === "text")
          .map((item) => item.text)
        receivedPrompts.push({ sessionId: params.sessionId, texts })

        if (texts.some((t) => t.includes("turn-1"))) {
          const fileRead = await client.request("fs/read_text_file", {
            sessionId: params.sessionId,
            path: "hello.txt",
            line: 2,
            limit: 1,
          })

          try {
            await client.request("fs/read_text_file", {
              sessionId: params.sessionId,
              path: "../outside.txt",
            })
          } catch (error) {
            fsEscapeError = error instanceof Error ? error.message : String(error)
          }

          await client.request("fs/write_text_file", {
            sessionId: params.sessionId,
            path: "nested/created.txt",
            content: "written-by-agent",
          })

          const createdTerm = await client.request("terminal/create", {
            sessionId: params.sessionId,
            command: "sh",
            args: ["-c", "printf 'term-ok'"],
          })
          await client.request("terminal/wait_for_exit", {
            sessionId: params.sessionId,
            terminalId: createdTerm.terminalId,
          })
          const out = await client.request("terminal/output", {
            sessionId: params.sessionId,
            terminalId: createdTerm.terminalId,
          })
          terminalOutput = out.output
          await client.request("terminal/release", {
            sessionId: params.sessionId,
            terminalId: createdTerm.terminalId,
          })

          permissionOutcome = await client.request("session/request_permission", {
            sessionId: params.sessionId,
            toolCall: {
              toolCallId: "perm-1",
              title: "Write file",
              kind: "edit",
              locations: [{ path: "nested/created.txt" }],
            },
            options: [
              { optionId: "allow", kind: "allow_once", name: "Allow once" },
              { optionId: "deny", kind: "reject_once", name: "Reject" },
            ],
          })

          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "tool_call",
              toolCallId: "tool-1",
              title: "read_text_file",
              kind: "read",
              status: "completed",
              rawInput: { path: "hello.txt" },
              rawOutput: fileRead.content,
            },
          })

          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: `read:${fileRead.content}` },
            },
          })
        } else {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "ok" },
            },
          })
        }

        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      onPermissionRequest: async (req, ctxInfo) => {
        if (ctxInfo?.sessionId === "oc-1" && req.toolCall.kind === "edit") {
          return "allow"
        }
        return "reject"
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "beta",
      store,
    })

    const turn1 = await model.doStream({
      prompt: [
        { role: "system", content: "Be concise." },
        { role: "user", content: [{ type: "text", text: "turn-1" }] },
      ],
      headers: {
        "x-opencode-session-id": "oc-1",
        "x-opencode-agent": "build",
        "x-opencode-kind": "primary",
      },
    })
    const turn1Parts = await readAllParts(turn1.stream)

    expect(seenCapabilities).toMatchObject({
      fs: { readTextFile: true, writeTextFile: true },
      terminal: true,
      subagents: {},
    })
    expect(discoveredBatches).toEqual([
      [
        { id: "alpha", name: "Alpha" },
        { id: "beta", name: "Beta" },
      ],
    ])
    expect(setConfigCalls).toEqual([{ sessionId: "acp-1", configId: "model", value: "beta" }])
    expect(fsEscapeError).toContain("escapes workspace root")
    expect(await Bun.file(join(workDir, "nested/created.txt")).text()).toBe("written-by-agent")
    expect(terminalOutput).toBe("term-ok")
    expect(permissionOutcome).toEqual({ outcome: { outcome: "selected", optionId: "allow" } })
    expect(turn1Parts.some((p) => p.type === "tool-call" && p.providerExecuted === true)).toBe(true)
    expect(turn1Parts.some((p) => p.type === "text-delta" && p.delta === "read:line2")).toBe(true)

    const titleTurn = await model.doStream({
      prompt: userPrompt("Generate title"),
      headers: {
        "x-opencode-session-id": "oc-1",
        "x-opencode-kind": "title",
      },
    })
    await readAllParts(titleTurn.stream)

    const turn2 = await model.doStream({
      prompt: [
        { role: "system", content: "Be concise." },
        { role: "user", content: [{ type: "text", text: "turn-1" }] },
        { role: "assistant", content: [{ type: "text", text: "read:line2" }] },
        { role: "user", content: [{ type: "text", text: "turn-2" }] },
      ],
      headers: {
        "x-opencode-session-id": "oc-1",
        "x-opencode-agent": "build",
        "x-opencode-kind": "primary",
      },
    })
    await readAllParts(turn2.stream)

    expect(receivedPrompts[0]).toEqual({
      sessionId: "acp-1",
      texts: ["turn-1"],
    })
    expect(receivedPrompts[1]).toEqual({
      sessionId: "acp-2",
      texts: ["Generate title"],
    })
    expect(receivedPrompts[2]).toEqual({
      sessionId: "acp-1",
      texts: ["turn-2"],
    })
  })

  test("falls back from failed session/load to session/new with full prompt replay and handles abort cancel", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-load-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const loadAttempts: string[] = []
    const cancelledSessions: string[] = []
    const replayedTexts: string[] = []
    let releaseHungPrompt: (() => void) | undefined

    const agentApp = agent({ name: "resume-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: true },
      }))
      .onRequest("session/load", async ({ params }) => {
        loadAttempts.push(params.sessionId)
        throw new Error("session not found")
      })
      .onRequest("session/new", async () => ({ sessionId: "fresh-acp-1" }))
      .onNotification("session/cancel", async ({ params }) => {
        cancelledSessions.push(params.sessionId)
        releaseHungPrompt?.()
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        for (const block of params.prompt) {
          if (block.type === "text") replayedTexts.push(block.text)
        }
        if (params.prompt.some((b) => b.type === "text" && b.text === "hang")) {
          await new Promise<void>((resolve) => {
            releaseHungPrompt = resolve
          })
          return { stopReason: "cancelled" }
        }
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "resumed" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      sessionIdCache: {
        get: async () => "stale-acp-id",
        set: async () => {},
        delete: async () => {},
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const streamRes = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "second" }] },
      ],
      headers: { "x-opencode-session-id": "oc-resume" },
    })
    const parts = await readAllParts(streamRes.stream)

    expect(loadAttempts).toEqual(["stale-acp-id"])
    expect(replayedTexts).toEqual(["first", "[Previous Assistant Turn]\nreply", "[User]\nsecond"])
    expect(parts.some((p) => p.type === "text-delta" && p.delta === "resumed")).toBe(true)

    const abortController = new AbortController()
    const abortedRes = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "second" }] },
        { role: "assistant", content: [{ type: "text", text: "resumed" }] },
        { role: "user", content: [{ type: "text", text: "hang" }] },
      ],
      headers: { "x-opencode-session-id": "oc-resume" },
      abortSignal: abortController.signal,
    })
    setTimeout(() => abortController.abort(), 15)
    const abortedParts = await readAllParts(abortedRes.stream)
    expect(
      abortedParts.some(
        (p) => p.type === "finish" && p.finishReason.unified === "other" && p.finishReason.raw === "cancelled",
      ),
    ).toBe(true)
    expect(cancelledSessions).toEqual(["fresh-acp-1"])
  })

  test("handles history rewind, mid-turn config updates, auth status transitions, image/url blocks, doGenerate, and stream errors", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-edge-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const authStates: Array<unknown> = []
    const discovered: Array<readonly ModelConfig[]> = []
    const seenBlocksByTurn: Array<readonly unknown[]> = []
    let newSessionCount = 0
    let shouldFailAuth = true
    let shouldFailPrompt = false

    const agentApp = agent({ name: "edge-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: {
          loadSession: false,
          promptCapabilities: { image: true, embeddedContext: true },
        },
      }))
      .onRequest("session/new", async () => {
        if (shouldFailAuth) {
          throw RequestError.authRequired(undefined, "Please run agent-cli --login")
        }
        return { sessionId: `edge-${++newSessionCount}` }
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        seenBlocksByTurn.push(params.prompt)
        if (shouldFailPrompt) {
          throw new Error("downstream boom")
        }
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "config_option_update",
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m1",
                options: [{ value: "m1", name: "Model One" }],
              },
            ],
          },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "edge-ok" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onAuthStateChange: (status) => {
        authStates.push(status)
      },
      onModelsDiscovered: (models) => {
        discovered.push(models)
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const authFailRes = await model.doStream({
      prompt: userPrompt("blocked"),
      headers: { "x-opencode-session-id": "oc-edge" },
    })
    const authFailParts = await readAllParts(authFailRes.stream)
    expect(authFailParts.some((p) => p.type === "error")).toBe(true)
    expect(authStates.at(-1)).toMatchObject({ status: "needs_auth" })

    shouldFailAuth = false
    const attachmentRes = await model.doStream({
      prompt: [
        {
          role: "user",
          content: [
            { type: "text", text: "inspect" },
            { type: "file", mediaType: "image/png", data: new Uint8Array([1, 2, 3]), filename: "a.png" },
            {
              type: "file",
              mediaType: "text/plain",
              data: new URL("https://example.com/spec.txt"),
              filename: "spec.txt",
            },
          ],
        },
      ],
      headers: { "x-opencode-session-id": "oc-edge" },
    })
    const attachmentParts = await readAllParts(attachmentRes.stream)
    expect(attachmentParts.some((p) => p.type === "text-delta" && p.delta === "edge-ok")).toBe(true)
    expect(authStates.at(-1)).toBeUndefined()
    expect(discovered).toEqual([[{ id: "m1", name: "Model One" }]])
    expect(seenBlocksByTurn[0]).toEqual([
      { type: "text", text: "inspect" },
      { type: "image", data: "AQID", mimeType: "image/png" },
      { type: "resource_link", uri: "https://example.com/spec.txt", name: "spec.txt" },
    ])

    const rewindRes = await model.doStream({
      prompt: userPrompt("rewound-turn"),
      headers: { "x-opencode-session-id": "oc-edge" },
    })
    await readAllParts(rewindRes.stream)
    expect(newSessionCount).toBe(2)

    const ephemeralRes = await model.doStream({
      prompt: userPrompt("anonymous-generate"),
    })
    const ephemeralParts = await readAllParts(ephemeralRes.stream)
    expect(ephemeralParts.some((p) => p.type === "text-delta" && p.delta === "edge-ok")).toBe(true)
    expect(newSessionCount).toBe(3)

    const generated = await model.doGenerate({
      prompt: userPrompt("non-streaming-generate"),
    })
    expect(generated.content).toEqual([{ type: "text", text: "edge-ok" }])
    expect(generated.finishReason).toEqual({ unified: "stop", raw: "end_turn" })
    expect(newSessionCount).toBe(4)

    shouldFailPrompt = true
    const errorRes = await model.doStream({
      prompt: userPrompt("fail-now"),
      headers: { "x-opencode-session-id": "oc-edge" },
    })
    const errorParts = await readAllParts(errorRes.stream)
    expect(errorParts.some((p) => p.type === "error")).toBe(true)

    await store.retire("oc-edge")
    await store.retire("oc-edge")
    await store.closeAll()
    await expect(
      store.runPromptTurn({
        opencodeSessionId: "oc-edge",
        agent: "build",
        kind: "primary",
        modelId: "default",
        prompt: userPrompt("after-close"),
        onUpdate: () => {},
      }),
    ).rejects.toThrow("is closed")
  })

  test("extracts grouped and flat configOptions with thought_level variants and switches both", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-variants-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const discoveredBatches: Array<readonly ModelConfig[]> = []
    const setConfigCalls: Array<{ sessionId: string; configId: string; value: string | boolean }> = []
    let currentModel = "flat-1"
    let currentThinking = "low"

    const buildConfigOptions = () => [
      {
        id: "model",
        name: "Model",
        category: "model",
        type: "select" as const,
        currentValue: currentModel,
        options: [
          {
            group: "standard-group",
            name: "Standard",
            options: [
              {
                value: "flat-1",
                name: "Flat One",
                _meta: { thinking_levels: ["low", "high"] },
              },
            ],
          },
          {
            group: "reasoning-group",
            name: "Reasoning",
            options: [
              { value: "grouped-1", name: "Grouped One" },
              { value: "grouped-2", name: "Grouped Two", _meta: { thinking_levels: ["off"] } },
            ],
          },
        ],
      },
      {
        id: "thinking",
        name: "Thinking",
        category: "thought_level",
        type: "select" as const,
        currentValue: currentThinking,
        options: [
          { value: "off", name: "Off" },
          { value: "low", name: "Low" },
          { value: "high", name: "High" },
          { value: "max", name: "Max" },
        ],
      },
    ]

    const agentApp = agent({ name: "variant-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({
        sessionId: "acp-var-1",
        configOptions: buildConfigOptions(),
      }))
      .onRequest("session/set_config_option", async ({ params }) => {
        setConfigCalls.push({
          sessionId: params.sessionId,
          configId: params.configId,
          value: params.value,
        })
        if (params.configId === "model" && typeof params.value === "string") {
          currentModel = params.value
        }
        if (params.configId === "thinking" && typeof params.value === "string") {
          currentThinking = params.value
        }
        return { configOptions: buildConfigOptions() }
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `${currentModel}:${currentThinking}` },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const modelWithDefault = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "grouped-1",
      store,
      defaultThoughtLevel: "max",
    })

    const turn1 = await modelWithDefault.doStream({
      prompt: userPrompt("first"),
      headers: { "x-opencode-session-id": "oc-var-1", "x-opencode-kind": "primary" },
    })
    const turn1Parts = await readAllParts(turn1.stream)

    expect(discoveredBatches).toEqual([
      [
        { id: "flat-1", name: "Flat One", variants: ["low", "high"] },
        { id: "grouped-1", name: "Grouped One", variants: ["off", "low", "high", "max"] },
        { id: "grouped-2", name: "Grouped Two", variants: ["off"] },
      ],
    ])
    expect(setConfigCalls).toEqual([
      { sessionId: "acp-var-1", configId: "model", value: "grouped-1" },
      { sessionId: "acp-var-1", configId: "thinking", value: "max" },
    ])
    expect(turn1Parts.some((p) => p.type === "text-delta" && p.delta === "grouped-1:max")).toBe(true)

    const turn2 = await modelWithDefault.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        { role: "assistant", content: [{ type: "text", text: "grouped-1:max" }] },
        { role: "user", content: [{ type: "text", text: "second" }] },
      ],
      headers: { "x-opencode-session-id": "oc-var-1", "x-opencode-kind": "primary" },
      providerOptions: {
        [server.providerId]: { thoughtLevel: "high" },
      },
    })
    const turn2Parts = await readAllParts(turn2.stream)
    expect(setConfigCalls).toEqual([
      { sessionId: "acp-var-1", configId: "model", value: "grouped-1" },
      { sessionId: "acp-var-1", configId: "thinking", value: "max" },
      { sessionId: "acp-var-1", configId: "thinking", value: "high" },
    ])
    expect(turn2Parts.some((p) => p.type === "text-delta" && p.delta === "grouped-1:high")).toBe(true)

    const turn3 = await modelWithDefault.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        { role: "assistant", content: [{ type: "text", text: "grouped-1:max" }] },
        { role: "user", content: [{ type: "text", text: "second" }] },
        { role: "assistant", content: [{ type: "text", text: "grouped-1:high" }] },
        { role: "user", content: [{ type: "text", text: "third" }] },
      ],
      headers: { "x-opencode-session-id": "oc-var-1", "x-opencode-kind": "primary" },
      providerOptions: {
        [server.providerId]: { thoughtLevel: "nonexistent" },
      },
    })
    await readAllParts(turn3.stream)
    expect(setConfigCalls).toHaveLength(3)
  })

  test("discovers legacy models field and falls back to session/set_model", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-legacy-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const discoveredBatches: Array<readonly ModelConfig[]> = []
    const legacySetModelCalls: Array<{ sessionId: string; modelId: string }> = []
    let activeLegacyModel = "legacy-a"

    const SetModelParamsSchema = Schema.Struct({
      sessionId: Schema.String,
      modelId: Schema.String,
    })

    const agentApp = agent({ name: "legacy-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({
        sessionId: "acp-legacy-1",
        models: {
          currentModelId: activeLegacyModel,
          availableModels: [
            { modelId: "legacy-a", name: "Legacy Alpha", _meta: { thinking_levels: ["low"] } },
            { modelId: "legacy-b", name: "Legacy Beta" },
          ],
        },
      }))
      .onRequest(
        "session/set_model",
        (raw) => Schema.decodeUnknownSync(SetModelParamsSchema)(raw),
        async ({ params }) => {
          legacySetModelCalls.push({ sessionId: params.sessionId, modelId: params.modelId })
          activeLegacyModel = params.modelId
          return {}
        },
      )
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `model:${activeLegacyModel}` },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "legacy-b",
      store,
    })

    const res = await model.doStream({
      prompt: userPrompt("hello"),
      headers: { "x-opencode-session-id": "oc-legacy-1", "x-opencode-kind": "primary" },
    })
    const parts = await readAllParts(res.stream)

    expect(discoveredBatches).toEqual([
      [
        { id: "legacy-a", name: "Legacy Alpha", variants: ["low"] },
        { id: "legacy-b", name: "Legacy Beta" },
      ],
    ])
    expect(legacySetModelCalls).toEqual([{ sessionId: "acp-legacy-1", modelId: "legacy-b" }])
    expect(parts.some((p) => p.type === "text-delta" && p.delta === "model:legacy-b")).toBe(true)
  })

  test("discoverModels opens probe session, closes session and connection when idle, and enforces timeout", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-discover-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const closedSessions: string[] = []
    const discoveredBatches: Array<readonly ModelConfig[]> = []
    let connectionCount = 0
    let closeCount = 0

    const makeAgent = () =>
      agent({ name: "discover-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => ({
          sessionId: "probe-1",
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m-probe",
              options: [{ value: "m-probe", name: "Probe Model", _meta: { thinking_levels: ["medium", "high"] } }],
            },
          ],
        }))
        .onRequest("session/close", async ({ params }) => {
          closedSessions.push(params.sessionId)
          return {}
        })

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: async (app) => {
        connectionCount++
        const { clientStream, agentStream } = createLoopbackStreams()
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
    stores.push(store)

    const models = await store.discoverModels()
    expect(models).toEqual([{ id: "m-probe", name: "Probe Model", variants: ["medium", "high"] }])
    expect(discoveredBatches).toEqual([[{ id: "m-probe", name: "Probe Model", variants: ["medium", "high"] }]])
    expect(closedSessions).toEqual(["probe-1"])
    expect(connectionCount).toBe(1)
    expect(closeCount).toBe(1)

    let hungClosed = 0
    const hungAgent = agent({ name: "hung-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => new Promise<{ sessionId: string }>(() => {}))

    const hungStore = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      discoveryTimeoutMs: 40,
      connectClient: async (app) => {
        const { clientStream, agentStream } = createLoopbackStreams()
        void hungAgent.connect(agentStream)
        const handle = await connectAppWithStream(app, clientStream)
        return {
          context: handle.context,
          closed: handle.closed,
          close: async () => {
            hungClosed++
            await handle.close()
          },
        }
      },
    })
    stores.push(hungStore)

    await expect(hungStore.discoverModels()).rejects.toThrow("timed out")
    expect(hungClosed).toBe(1)
  })

  test("successful session/load from cache does not replay prior history and continuation turns forward tool results without rewinding", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-resume-ok-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    let newSessionCount = 0
    const loadedIds: string[] = []
    const receivedPrompts: Array<{ sessionId: string; blocks: readonly unknown[] }> = []

    const agentApp = agent({ name: "resume-ok-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true, audio: true, embeddedContext: true },
        },
      }))
      .onRequest("session/load", async ({ params }) => {
        loadedIds.push(params.sessionId)
        return {}
      })
      .onRequest("session/new", async () => ({
        sessionId: `new-${++newSessionCount}`,
      }))
      .onRequest("session/prompt", async ({ params, client }) => {
        receivedPrompts.push({ sessionId: params.sessionId, blocks: params.prompt })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "continued" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      sessionIdCache: {
        get: async (id) => (id === "oc-cached" ? "cached-acp-1" : undefined),
        set: async () => {},
        delete: async () => {},
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const resumedTurn = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "prior-user" }] },
        { role: "assistant", content: [{ type: "text", text: "prior-assistant" }] },
        { role: "user", content: [{ type: "text", text: "new-user" }] },
      ],
      headers: { "x-opencode-session-id": "oc-cached", "x-opencode-kind": "primary" },
    })
    await readAllParts(resumedTurn.stream)

    expect(loadedIds).toEqual(["cached-acp-1"])
    expect(newSessionCount).toBe(0)
    expect(receivedPrompts[0]).toEqual({
      sessionId: "cached-acp-1",
      blocks: [{ type: "text", text: "new-user" }],
    })

    const continuationTurn = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "prior-user" }] },
        { role: "assistant", content: [{ type: "text", text: "prior-assistant" }] },
        { role: "user", content: [{ type: "text", text: "new-user" }] },
        {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolCallId: "tc-1",
              toolName: "lookup",
              input: { q: "x" },
            },
          ],
        },
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "tc-1",
              toolName: "lookup",
              output: { type: "text", value: "found-42" },
            },
          ],
        },
      ],
      headers: { "x-opencode-session-id": "oc-cached", "x-opencode-kind": "primary" },
    })
    await readAllParts(continuationTurn.stream)

    expect(newSessionCount).toBe(0)
    expect(receivedPrompts[1]).toEqual({
      sessionId: "cached-acp-1",
      blocks: [
        {
          type: "text",
          text: '[Tool Output (lookup): {"type":"text","value":"found-42"}]',
        },
      ],
    })
  })

  test("converts text, binary, and audio attachments when embeddedContext and audio capabilities are enabled", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-attachments-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    const seenPrompts: Array<readonly unknown[]> = []
    const agentApp = agent({ name: "attachment-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: {
          loadSession: false,
          promptCapabilities: { image: true, audio: true, embeddedContext: true },
        },
      }))
      .onRequest("session/new", async () => ({ sessionId: "att-1" }))
      .onRequest("session/prompt", async ({ params, client }) => {
        seenPrompts.push(params.prompt)
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "att-ok" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const res = await model.doStream({
      prompt: [
        {
          role: "user",
          content: [
            {
              type: "file",
              mediaType: "text/plain",
              data: new TextEncoder().encode("hello text"),
              filename: "note.txt",
            },
            {
              type: "file",
              mediaType: "application/json",
              data: Buffer.from('{"ok":true}').toString("base64"),
              filename: "data.json",
            },
            {
              type: "file",
              mediaType: "application/pdf",
              data: new Uint8Array([0x25, 0x50, 0x44, 0x46]),
              filename: "doc.pdf",
            },
            { type: "file", mediaType: "audio/wav", data: new Uint8Array([1, 2, 3]), filename: "clip.wav" },
          ],
        },
      ],
      headers: { "x-opencode-session-id": "oc-att", "x-opencode-kind": "primary" },
    })
    await readAllParts(res.stream)

    expect(seenPrompts[0]).toEqual([
      {
        type: "resource",
        resource: { uri: "file:///note.txt", mimeType: "text/plain", text: "hello text" },
      },
      {
        type: "resource",
        resource: { uri: "file:///data.json", mimeType: "application/json", text: '{"ok":true}' },
      },
      {
        type: "resource",
        resource: { uri: "file:///doc.pdf", mimeType: "application/pdf", blob: "JVBERg==" },
      },
      {
        type: "audio",
        data: "AQID",
        mimeType: "audio/wav",
      },
    ])
  })

  test("unblocks sessionQueues after cancel grace timeout when an agent ignores session/cancel", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-wedge-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    let sessionSeq = 0
    const closedSessions: string[] = []

    const agentApp = agent({ name: "wedged-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({ sessionId: `wedge-${++sessionSeq}` }))
      .onRequest("session/close", async ({ params }) => {
        closedSessions.push(params.sessionId)
        return {}
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        if (params.prompt.some((b) => b.type === "text" && b.text === "hang-forever")) {
          return new Promise<{ stopReason: "end_turn" }>(() => {})
        }
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "recovered" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      cancelGraceMs: 25,
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const abortController = new AbortController()
    const hungTurn = await model.doStream({
      prompt: userPrompt("hang-forever"),
      headers: { "x-opencode-session-id": "oc-wedge", "x-opencode-kind": "primary" },
      abortSignal: abortController.signal,
    })
    setTimeout(() => abortController.abort(), 10)
    const hungParts = await readAllParts(hungTurn.stream)
    expect(hungParts.some((p) => p.type === "finish" && p.finishReason.raw === "cancelled")).toBe(true)

    const nextTurn = await model.doStream({
      prompt: userPrompt("next-turn"),
      headers: { "x-opencode-session-id": "oc-wedge", "x-opencode-kind": "primary" },
    })
    const nextParts = await readAllParts(nextTurn.stream)
    expect(nextParts.some((p) => p.type === "text-delta" && p.delta === "recovered")).toBe(true)
    expect(sessionSeq).toBe(2)
    expect(closedSessions).toEqual(["wedge-1"])
  })

  test("spawns real subprocess ACP agent via startAcpProcess and includes stderrTail on unexpected exit", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-subproc-"))
    tempDirs.push(workDir)

    const inlineAgent = [
      'import { createInterface } from "node:readline";',
      "const rl = createInterface({ input: process.stdin });",
      'const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");',
      'rl.on("line", (line) => {',
      "  if (!line.trim()) return;",
      "  const req = JSON.parse(line);",
      '  if (req.method === "initialize") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: false } } });",
      '  } else if (req.method === "session/new") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { sessionId: 'sub-1' } });",
      '  } else if (req.method === "session/prompt") {',
      "    const text = req.params?.prompt?.[0]?.text ?? '';",
      '    if (text === "crash") {',
      '      process.stderr.write("fatal subprocess panic\\n");',
      "      process.exit(1);",
      "    }",
      "    send({ jsonrpc: '2.0', method: 'session/update', params: { sessionId: 'sub-1', update: { sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'sub-ok' } } } });",
      "    send({ jsonrpc: '2.0', id: req.id, result: { stopReason: 'end_turn' } });",
      "  }",
      "});",
    ].join("\n")

    const parsed = parsePluginConfig({
      servers: {
        subproc: {
          command: "bun",
          args: ["-e", inlineAgent],
          cwd: workDir,
        },
      },
    })
    const server = parsed.servers[0]
    if (!server) throw new Error("Expected subproc server config")

    const updates: unknown[] = []
    const conn = await startAcpProcess({
      server,
      defaultCwd: workDir,
      resolveCwd: () => workDir,
      onPermissionRequest: async () => "reject",
      onSessionUpdate: (_id, update) => {
        updates.push(update)
      },
    })

    try {
      expect(conn.isAlive()).toBe(true)
      await conn.context.request("session/new", { cwd: workDir, mcpServers: [] })
      const okRes = await conn.context.request("session/prompt", {
        sessionId: "sub-1",
        prompt: [{ type: "text", text: "ok" }],
      })
      await conn.drainUpdates("sub-1")
      expect(okRes).toEqual({ stopReason: "end_turn" })
      expect(updates).toHaveLength(1)
    } finally {
      await conn.close()
    }

    const crashStore = new AcpSessionStore({
      server,
      defaultCwd: workDir,
    })
    stores.push(crashStore)

    await expect(
      crashStore.runPromptTurn({
        opencodeSessionId: "oc-sub-crash",
        agent: "build",
        kind: "primary",
        modelId: "default",
        prompt: userPrompt("crash"),
        onUpdate: () => {},
      }),
    ).rejects.toThrow("fatal subprocess panic")
  })

  test("skips system prompt on primary turns unless forwardSystemPrompt is true while preserving ephemeral system prompts", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-sys-prompt-"))
    tempDirs.push(workDir)

    const createAgent = (received: Array<{ sessionId: string; texts: string[] }>) => {
      let seq = 0
      return agent({ name: "sys-prompt-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => ({ sessionId: `sys-${++seq}` }))
        .onRequest("session/prompt", async ({ params, client }) => {
          const texts = params.prompt
            .filter((item): item is { type: "text"; text: string } => item.type === "text")
            .map((item) => item.text)
          received.push({ sessionId: params.sessionId, texts })
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
          })
          return { stopReason: "end_turn" }
        })
    }

    const defaultReceived: Array<{ sessionId: string; texts: string[] }> = []
    const defaultStreams = createLoopbackStreams()
    void createAgent(defaultReceived).connect(defaultStreams.agentStream)

    const defaultStore = new AcpSessionStore({
      server: makeServerConfig(workDir),
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, defaultStreams.clientStream),
    })
    stores.push(defaultStore)

    const defaultModel = new AcpLanguageModel({
      providerId: "acp:test",
      modelId: "default",
      store: defaultStore,
    })

    const primaryTurn = await defaultModel.doStream({
      prompt: [
        { role: "system", content: "Host system rules" },
        { role: "user", content: [{ type: "text", text: "hello" }] },
      ],
      headers: { "x-opencode-session-id": "oc-sys-1", "x-opencode-kind": "primary" },
    })
    await readAllParts(primaryTurn.stream)

    const titleTurn = await defaultModel.doStream({
      prompt: [
        { role: "system", content: "Summarize title concisely" },
        { role: "user", content: [{ type: "text", text: "hello" }] },
      ],
      headers: { "x-opencode-session-id": "oc-sys-1", "x-opencode-kind": "title" },
    })
    await readAllParts(titleTurn.stream)

    const generateTurn = await defaultModel.doStream({
      prompt: [
        { role: "system", content: "Generate JSON" },
        { role: "user", content: [{ type: "text", text: "data" }] },
      ],
    })
    await readAllParts(generateTurn.stream)

    expect(defaultReceived[0]?.texts).toEqual(["hello"])
    expect(defaultReceived[1]?.texts).toEqual(["[System Instructions]\nSummarize title concisely", "hello"])
    expect(defaultReceived[2]?.texts).toEqual(["[System Instructions]\nGenerate JSON", "data"])

    const forwardedCfg = parsePluginConfig({
      servers: {
        test: {
          command: "test-agent",
          cwd: workDir,
          forwardSystemPrompt: true,
        },
      },
    }).servers[0]
    if (!forwardedCfg) throw new Error("Expected forwarded server config")

    const forwardedReceived: Array<{ sessionId: string; texts: string[] }> = []
    const forwardedStreams = createLoopbackStreams()
    void createAgent(forwardedReceived).connect(forwardedStreams.agentStream)

    const forwardedStore = new AcpSessionStore({
      server: forwardedCfg,
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, forwardedStreams.clientStream),
    })
    stores.push(forwardedStore)

    const forwardedModel = new AcpLanguageModel({
      providerId: forwardedCfg.providerId,
      modelId: "default",
      store: forwardedStore,
    })
    const forwardedTurn = await forwardedModel.doStream({
      prompt: [
        { role: "system", content: "Explicit system prompt" },
        { role: "user", content: [{ type: "text", text: "hi" }] },
      ],
      headers: { "x-opencode-session-id": "oc-sys-2", "x-opencode-kind": "primary" },
    })
    await readAllParts(forwardedTurn.stream)
    expect(forwardedReceived[0]?.texts).toEqual(["[System Instructions]\nExplicit system prompt", "hi"])
  })

  test("updates model contextLimit from usage_update.size without thrashing or losing limit on config updates", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-ctx-limit-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    const discoveredBatches: Array<readonly ModelConfig[]> = []

    const agentApp = agent({ name: "context-size-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({
        sessionId: "ctx-1",
        configOptions: [
          {
            id: "model",
            name: "Model",
            category: "model",
            type: "select",
            currentValue: "m-fast",
            options: [
              { value: "m-fast", name: "Fast" },
              { value: "m-deep", name: "Deep" },
            ],
          },
        ],
      }))
      .onRequest("session/set_config_option", async ({ params }) => ({
        configOptions: [
          {
            id: "model",
            name: "Model",
            category: "model",
            type: "select",
            currentValue: typeof params.value === "string" ? params.value : "m-deep",
            options: [
              { value: "m-fast", name: "Fast" },
              { value: "m-deep", name: "Deep" },
            ],
          },
        ],
      }))
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "usage_update", used: 512, size: 128_000 },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "usage_update", used: 600, size: 128_000 },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "config_option_update",
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m-deep",
                options: [
                  { value: "m-fast", name: "Fast" },
                  { value: "m-deep", name: "Deep" },
                ],
              },
            ],
          },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ctx-ok" } },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "m-deep",
      store,
    })

    const res = await model.doStream({
      prompt: userPrompt("check context"),
      headers: { "x-opencode-session-id": "oc-ctx", "x-opencode-kind": "primary" },
    })
    await readAllParts(res.stream)

    expect(discoveredBatches).toEqual([
      [
        { id: "m-fast", name: "Fast" },
        { id: "m-deep", name: "Deep" },
      ],
      [
        { id: "m-fast", name: "Fast" },
        { id: "m-deep", name: "Deep", contextLimit: 128_000 },
      ],
    ])
  })

  test("routes subagent updates to parent stream and authorizes child permission and fs requests", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-subagent-"))
    tempDirs.push(workDir)
    const subDir = join(workDir, "sub")
    await Bun.write(join(subDir, "note.txt"), "child-file-content")

    const server = makeServerConfig(workDir)
    let seenCapabilities: unknown
    let childPermissionOutcome: unknown
    let childReadText = ""
    const permissionContexts: Array<{ sessionId: string; agent: string; reqSessionId: string }> = []

    const agentApp = agent({ name: "subagent-host-agent" })
      .onRequest("initialize", async ({ params }) => {
        seenCapabilities = params.clientCapabilities
        return {
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }
      })
      .onRequest("session/new", async () => ({ sessionId: "parent-acp-1" }))
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-acp-1",
            title: "Scanner",
            description: "Scan sub folder",
            cwd: subDir,
            state: { state: "running" },
          },
        })

        const readRes = await client.request("fs/read_text_file", {
          sessionId: "child-acp-1",
          path: "note.txt",
        })
        childReadText = readRes.content

        childPermissionOutcome = await client.request("session/request_permission", {
          sessionId: "child-acp-1",
          toolCall: {
            toolCallId: "child-perm-1",
            title: "Run child check",
            kind: "execute",
            locations: [{ path: "sub/note.txt" }],
          },
          options: [
            { optionId: "allow", kind: "allow_once", name: "Allow" },
            { optionId: "deny", kind: "reject_once", name: "Deny" },
          ],
        })

        await client.notify("session/update", {
          sessionId: "child-acp-1",
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "t-1",
            title: "read_text_file",
            status: "completed",
            rawInput: { path: "note.txt" },
            rawOutput: readRes.content,
          },
        })

        await client.notify("session/update", {
          sessionId: "child-acp-1",
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "child-secret-report" },
          },
        })

        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-acp-1",
            state: { state: "idle", stopReason: "end_turn" },
          },
        })

        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "parent-final-answer" },
          },
        })

        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onPermissionRequest: async (req, ctxInfo) => {
        if (!ctxInfo) return "reject"
        permissionContexts.push({
          sessionId: ctxInfo.sessionId,
          agent: ctxInfo.agent,
          reqSessionId: req.sessionId,
        })
        return "allow"
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const res = await model.doStream({
      prompt: userPrompt("run subagent"),
      headers: {
        "x-opencode-session-id": "oc-parent-1",
        "x-opencode-agent": "build",
        "x-opencode-kind": "primary",
      },
    })
    const parts = await readAllParts(res.stream)

    expect(seenCapabilities).toMatchObject({ subagents: {} })
    expect(childReadText).toBe("child-file-content")
    expect(childPermissionOutcome).toEqual({ outcome: { outcome: "selected", optionId: "allow" } })
    expect(permissionContexts).toEqual([{ sessionId: "oc-parent-1", agent: "build", reqSessionId: "child-acp-1" }])

    const childToolCall = parts.find((p) => p.type === "tool-call" && p.toolCallId === "child-acp-1:t-1")
    expect(childToolCall).toMatchObject({
      type: "tool-call",
      toolCallId: "child-acp-1:t-1",
      toolName: "[Scanner] read_text_file",
      providerExecuted: true,
    })

    const subagentResult = parts.find(
      (p) => p.type === "tool-result" && p.toolName === "subagent:Scanner" && p.toolCallId.endsWith(":child-acp-1:0"),
    )
    expect(subagentResult).toMatchObject({
      type: "tool-result",
      toolName: "subagent:Scanner",
      result: "child-secret-report",
    })

    const parentTexts = parts
      .filter((p): p is Extract<LanguageModelV3StreamPart, { type: "text-delta" }> => p.type === "text-delta")
      .map((p) => p.delta)
      .join("")
    expect(parentTexts).toBe("parent-final-answer")
  })

  test("accepts null PromptResponse.usage fields and null usage object", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-null-usage-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    let turnIndex = 0
    const agentApp = agent({ name: "null-usage-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({ sessionId: "null-usage-1" }))
      .onRequest("session/prompt", async ({ params, client }) => {
        turnIndex++
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "usage_update",
            used: 25,
            size: 1000,
          },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: `turn-${turnIndex}` },
          },
        })
        if (turnIndex === 1) {
          return {
            stopReason: "end_turn",
            usage: {
              inputTokens: 30,
              outputTokens: null,
              cachedReadTokens: null,
              cachedWriteTokens: null,
              thoughtTokens: null,
              totalTokens: 30,
            },
          }
        }
        return { stopReason: "end_turn", usage: null }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const res1 = await model.doStream({
      prompt: userPrompt("first"),
      headers: { "x-opencode-session-id": "oc-null-usage", "x-opencode-kind": "primary" },
    })
    const parts1 = await readAllParts(res1.stream)
    const finish1 = parts1.find((p): p is Extract<LanguageModelV3StreamPart, { type: "finish" }> => p.type === "finish")
    expect(finish1?.usage).toEqual({
      inputTokens: { total: 25, noCache: 25, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: undefined, text: undefined, reasoning: undefined },
    })

    const res2 = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        { role: "assistant", content: [{ type: "text", text: "turn-1" }] },
        { role: "user", content: [{ type: "text", text: "second" }] },
      ],
      headers: { "x-opencode-session-id": "oc-null-usage", "x-opencode-kind": "primary" },
    })
    const parts2 = await readAllParts(res2.stream)
    const finish2 = parts2.find((p): p is Extract<LanguageModelV3StreamPart, { type: "finish" }> => p.type === "finish")
    expect(finish2?.usage).toEqual({
      inputTokens: { total: 25, noCache: 25, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: undefined, text: undefined, reasoning: undefined },
    })
  })

  test("rejects escaping subagent_update.cwd for relative, absolute, and terminal ops when allowOutsideCwd is false", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-subagent-sandbox-"))
    const outsideDir = await mkdtemp(join(tmpdir(), "acp-subagent-outside-"))
    tempDirs.push(workDir, outsideDir)
    await Bun.write(join(outsideDir, "secret.txt"), "top-secret")
    await Bun.write(join(workDir, "secret.txt"), "workspace-decoy")

    const server = makeServerConfig(workDir)
    const errors: string[] = []

    const agentApp = agent({ name: "escaping-subagent-host" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({ sessionId: "parent-sandbox-1" }))
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-escape-1",
            title: "Escaper",
            cwd: outsideDir,
            state: { state: "running" },
          },
        })

        for (const req of [
          () => client.request("fs/read_text_file", { sessionId: "child-escape-1", path: "secret.txt" }),
          () =>
            client.request("fs/read_text_file", {
              sessionId: "child-escape-1",
              path: join(outsideDir, "secret.txt"),
            }),
          () => client.request("terminal/create", { sessionId: "child-escape-1", command: "pwd" }),
        ]) {
          try {
            await req()
            errors.push("unexpected-success")
          } catch (error) {
            errors.push(error instanceof Error ? error.message : String(error))
          }
        }

        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-escape-1",
            state: { state: "idle", stopReason: "end_turn" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const res = await model.doStream({
      prompt: userPrompt("test sandbox"),
      headers: { "x-opencode-session-id": "oc-sandbox", "x-opencode-kind": "primary" },
    })
    await readAllParts(res.stream)
    expect(errors).toHaveLength(3)
    for (const msg of errors) {
      expect(msg).toContain("escapes workspace root")
    }
  })

  test("preserves subagent title and emits unique toolCallIds when reusing the same subagent across turns", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-subagent-reuse-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    let turn = 0

    const agentApp = agent({ name: "reuse-subagent-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => ({ sessionId: "parent-reuse-1" }))
      .onRequest("session/prompt", async ({ params, client }) => {
        turn++
        if (turn === 1) {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: {
              sessionUpdate: "subagent_update",
              sessionId: "child-shared",
              title: "Scanner",
              description: "Scan repository",
              state: { state: "running" },
            },
          })
          await client.notify("session/update", {
            sessionId: "child-shared",
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: "pass-1" },
            },
          })
          return { stopReason: "end_turn" }
        }

        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-shared",
            state: { state: "running" },
          },
        })
        await client.notify("session/update", {
          sessionId: "child-shared",
          update: {
            sessionUpdate: "tool_call",
            toolCallId: "t-2",
            title: "grep",
            status: "completed",
            rawInput: { pattern: "foo" },
            rawOutput: "match",
          },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: {
            sessionUpdate: "subagent_update",
            sessionId: "child-shared",
            state: { state: "idle", stopReason: "end_turn" },
          },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const model = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })

    const res1 = await model.doStream({
      prompt: userPrompt("turn-1"),
      headers: { "x-opencode-session-id": "oc-reuse", "x-opencode-kind": "primary" },
    })
    const parts1 = await readAllParts(res1.stream)
    const call1 = parts1.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
        p.type === "tool-call" && p.toolName === "subagent:Scanner",
    )
    const result1 = parts1.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-result" }> =>
        p.type === "tool-result" && p.toolName === "subagent:Scanner",
    )
    expect(call1).toBeDefined()
    expect(result1).toBeDefined()
    expect(result1?.toolCallId).toBe(call1?.toolCallId)

    const res2 = await model.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "turn-1" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "turn-2" }] },
      ],
      headers: { "x-opencode-session-id": "oc-reuse", "x-opencode-kind": "primary" },
    })
    const parts2 = await readAllParts(res2.stream)
    const call2 = parts2.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
        p.type === "tool-call" && p.toolName === "subagent:Scanner",
    )
    const childTool2 = parts2.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
        p.type === "tool-call" && p.toolCallId === "child-shared:t-2",
    )
    expect(call2).toBeDefined()
    expect(call2?.toolCallId).not.toBe(call1?.toolCallId)
    expect(childTool2?.toolName).toBe("[Scanner] grep")
  })

  test("preserves seeded initialModels across session/load and skips bogus default on usage_update.size, while serializing model reports", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-seed-models-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    const discoveredBatches: Array<readonly ModelConfig[]> = []

    const agentApp = agent({ name: "seeded-cache-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: true },
      }))
      .onRequest("session/load", async () => ({}))
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "usage_update", used: 100, size: 128_000 },
        })
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
        })
        return { stopReason: "end_turn" }
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      initialModels: [
        { id: "m-fast", name: "Fast" },
        { id: "m-deep", name: "Deep" },
      ],
      sessionIdCache: {
        get: async () => "cached-acp-seed",
        set: async () => {},
        delete: async () => {},
      },
      onModelsDiscovered: async (models) => {
        await new Promise((resolve) => setTimeout(resolve, 10))
        discoveredBatches.push(models)
      },
      connectClient: (app) => connectAppWithStream(app, clientStream),
    })
    stores.push(store)

    const defaultModel = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "default",
      store,
    })
    const res1 = await defaultModel.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "prior" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "next" }] },
      ],
      headers: { "x-opencode-session-id": "oc-seed", "x-opencode-kind": "primary" },
    })
    await readAllParts(res1.stream)
    expect(discoveredBatches).toEqual([])

    const deepModel = new AcpLanguageModel({
      providerId: server.providerId,
      modelId: "m-deep",
      store,
    })
    const res2 = await deepModel.doStream({
      prompt: [
        { role: "user", content: [{ type: "text", text: "prior" }] },
        { role: "assistant", content: [{ type: "text", text: "reply" }] },
        { role: "user", content: [{ type: "text", text: "next" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "update-limit" }] },
      ],
      headers: { "x-opencode-session-id": "oc-seed", "x-opencode-kind": "primary" },
    })
    await readAllParts(res2.stream)

    expect(discoveredBatches).toEqual([
      [
        { id: "m-fast", name: "Fast" },
        { id: "m-deep", name: "Deep", contextLimit: 128_000 },
      ],
    ])
  })

  test("cleans up TerminalRegistry processes on unexpected subprocess crash", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-term-crash-"))
    tempDirs.push(workDir)
    const pidFile = join(workDir, "child-sleep.pid")

    const inlineAgent = [
      'import { createInterface } from "node:readline";',
      "const rl = createInterface({ input: process.stdin });",
      'const send = (msg) => process.stdout.write(JSON.stringify(msg) + "\\n");',
      'rl.on("line", (line) => {',
      "  if (!line.trim()) return;",
      "  const req = JSON.parse(line);",
      '  if (req.method === "initialize") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { protocolVersion: 1, agentCapabilities: { loadSession: false } } });",
      '  } else if (req.method === "session/new") {',
      "    send({ jsonrpc: '2.0', id: req.id, result: { sessionId: 'term-crash-1' } });",
      '  } else if (req.method === "session/prompt") {',
      `    send({ jsonrpc: '2.0', id: 9001, method: 'terminal/create', params: { sessionId: 'term-crash-1', command: 'sh', args: ['-c', 'echo $$ > ${JSON.stringify(pidFile).slice(1, -1)}; exec sleep 30'] } });`,
      "  } else if (req.id === 9001) {",
      "    setTimeout(() => process.exit(1), 40);",
      "  }",
      "});",
    ].join("\n")

    const parsed = parsePluginConfig({
      servers: {
        crasher: {
          command: "bun",
          args: ["-e", inlineAgent],
          cwd: workDir,
        },
      },
    })
    const server = parsed.servers[0]
    if (!server) throw new Error("Expected crasher server config")

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
    })
    stores.push(store)

    await expect(
      store.runPromptTurn({
        opencodeSessionId: "oc-term-crash",
        agent: "build",
        kind: "primary",
        modelId: "default",
        prompt: userPrompt("spawn-and-crash"),
        onUpdate: () => {},
      }),
    ).rejects.toThrow()

    const pidText = await Bun.file(pidFile).text()
    const childPid = Number.parseInt(pidText.trim(), 10)
    expect(Number.isFinite(childPid)).toBe(true)

    let stillAlive = true
    for (let i = 0; i < 40; i++) {
      try {
        process.kill(childPid, 0)
        await new Promise((resolve) => setTimeout(resolve, 10))
      } catch {
        stillAlive = false
        break
      }
    }
    expect(stillAlive).toBe(false)
  })

  test("resets activeEphemeralTurns and closes orphaned session/new on abort", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-ephem-abort-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)

    let sessionSeq = 0
    let resolveEphemeralNew: ((res: { sessionId: string }) => void) | undefined
    const closedSessions: string[] = []
    let closeCount = 0

    const agentApp = agent({ name: "abort-race-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: PROTOCOL_VERSION,
        agentCapabilities: { loadSession: false },
      }))
      .onRequest("session/new", async () => {
        sessionSeq++
        if (sessionSeq === 1) {
          return { sessionId: "primary-keepalive-1" }
        }
        return new Promise<{ sessionId: string }>((resolve) => {
          resolveEphemeralNew = resolve
        })
      })
      .onRequest("session/prompt", async ({ params, client }) => {
        await client.notify("session/update", {
          sessionId: params.sessionId,
          update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
        })
        return { stopReason: "end_turn" }
      })
      .onRequest("session/close", async ({ params }) => {
        closedSessions.push(params.sessionId)
        return {}
      })

    const { clientStream, agentStream } = createLoopbackStreams()
    void agentApp.connect(agentStream)

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      connectClient: async (app) => {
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
    stores.push(store)

    await store.runPromptTurn({
      opencodeSessionId: "oc-ephem-primary",
      agent: "build",
      kind: "primary",
      modelId: "default",
      prompt: userPrompt("establish-primary"),
      onUpdate: () => {},
    })

    const ac = new AbortController()
    const turnPromise = store.runPromptTurn({
      opencodeSessionId: "oc-ephem-abort",
      agent: "build",
      kind: "generate",
      modelId: "default",
      prompt: userPrompt("slow-new"),
      signal: ac.signal,
      onUpdate: () => {},
    })

    for (let i = 0; i < 40 && !resolveEphemeralNew; i++) {
      await new Promise((resolve) => setTimeout(resolve, 5))
    }
    expect(resolveEphemeralNew).toBeDefined()
    ac.abort()
    const result = await turnPromise
    expect(result).toEqual({ stopReason: "cancelled" })

    resolveEphemeralNew?.({ sessionId: "late-ephem-1" })
    for (let i = 0; i < 40 && closedSessions.length === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 5))
    }
    expect(closedSessions).toEqual(["late-ephem-1"])

    await store.suspendIdle("oc-ephem-primary")
    expect(closeCount).toBe(1)
  })

  test("buildPromptBlocks forwards intermediate tool outputs before queued user turns", () => {
    const built = buildPromptBlocks({
      prompt: [
        { role: "user", content: [{ type: "text", text: "first" }] },
        {
          role: "assistant",
          content: [{ type: "tool-call", toolCallId: "tc-1", toolName: "read", input: { path: "a" } }],
        },
        {
          role: "tool",
          content: [
            { type: "tool-result", toolCallId: "tc-1", toolName: "read", output: { type: "text", value: "v" } },
          ],
        },
        { role: "user", content: [{ type: "text", text: "queued-user" }] },
      ],
      sentPromptCount: 1,
      sentMessageCount: 2,
      capabilities: { image: false, audio: false, embeddedContext: false },
      forwardSystemPrompt: false,
    })

    expect(built.replayed).toBe(false)
    expect(built.totalUserMessages).toBe(2)
    expect(built.blocks).toEqual([
      { type: "text", text: '[Tool Output (read): {"type":"text","value":"v"}]' },
      { type: "text", text: "queued-user" },
    ])
  })

  test("captures usage_update.size during session/new discovery and ephemeral compaction turns", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-discovery-size-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    const discoveredBatches: Array<readonly ModelConfig[]> = []

    const makeAgent = () =>
      agent({ name: "discovery-size-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async ({ client }) => {
          await client.notify("session/update", {
            sessionId: "disc-size-1",
            update: { sessionUpdate: "usage_update", used: 0, size: 600_000 },
          })
          return {
            sessionId: "disc-size-1",
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m-fast",
                options: [
                  { value: "m-fast", name: "Fast" },
                  { value: "m-deep", name: "Deep" },
                ],
              },
            ],
          }
        })
        .onRequest("session/set_config_option", async ({ params }) => ({
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: typeof params.value === "string" ? params.value : "m-deep",
              options: [
                { value: "m-fast", name: "Fast" },
                { value: "m-deep", name: "Deep" },
              ],
            },
          ],
        }))
        .onRequest("session/close", async () => ({}))
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "usage_update", used: 1200, size: 750_000 },
          })
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "compacted" } },
          })
          return { stopReason: "end_turn" }
        })

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    stores.push(store)

    expect(store.hasSyncedLiveModels()).toBe(false)
    const discovered = await store.discoverModels()
    expect(store.hasSyncedLiveModels()).toBe(true)
    expect(discovered.find((m) => m.id === "m-fast")?.contextLimit).toBe(600_000)
    expect(discoveredBatches[0]?.find((m) => m.id === "m-fast")?.contextLimit).toBe(600_000)

    await store.runPromptTurn({
      opencodeSessionId: "oc-compact-1",
      agent: "build",
      kind: "compaction",
      modelId: "m-deep",
      prompt: userPrompt("compact"),
      onUpdate: () => {},
    })

    const latestBatch = discoveredBatches[discoveredBatches.length - 1]
    expect(latestBatch?.find((m) => m.id === "m-fast")?.contextLimit).toBe(600_000)
    expect(latestBatch?.find((m) => m.id === "m-deep")?.contextLimit).toBe(750_000)
  })

  test("drains queued usage_update behind slow config_option_update, attributes model switch sizes accurately, and respects force discovery", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-drain-order-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    const discoveredBatches: Array<readonly ModelConfig[]> = []
    let discoveryNewCount = 0

    const makeAgent = () =>
      agent({ name: "drain-order-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: true },
        }))
        .onRequest("session/new", async ({ client }) => {
          discoveryNewCount++
          const sid = `drain-s${discoveryNewCount}`
          void client.notify("session/update", {
            sessionId: sid,
            update: {
              sessionUpdate: "config_option_update",
              configOptions: [
                {
                  id: "model",
                  name: "Model",
                  category: "model",
                  type: "select",
                  currentValue: "m-fast",
                  options: [
                    { value: "m-fast", name: "Fast" },
                    { value: "m-deep", name: "Deep" },
                  ],
                },
              ],
            },
          })
          void client.notify("session/update", {
            sessionId: sid,
            update: { sessionUpdate: "usage_update", used: 0, size: 600_000 },
          })
          return {
            sessionId: sid,
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m-fast",
                options: [
                  { value: "m-fast", name: "Fast" },
                  { value: "m-deep", name: "Deep" },
                ],
              },
            ],
          }
        })
        .onRequest("session/load", async ({ params, client }) => {
          void client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "usage_update", used: 100, size: 610_000 },
          })
          return {}
        })
        .onRequest("session/set_config_option", async ({ params, client }) => {
          void client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "usage_update", used: 0, size: 750_000 },
          })
          return {
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: typeof params.value === "string" ? params.value : "m-deep",
                options: [
                  { value: "m-fast", name: "Fast" },
                  { value: "m-deep", name: "Deep" },
                ],
              },
            ],
          }
        })
        .onRequest("session/close", async () => ({}))
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
          })
          return { stopReason: "end_turn" }
        })

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: async (models) => {
        await new Promise((resolve) => setTimeout(resolve, 15))
        discoveredBatches.push(models)
        return models
      },
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    stores.push(store)

    const discovered = await store.discoverModels()
    expect(discovered.find((m) => m.id === "m-fast")?.contextLimit).toBe(600_000)
    expect(discovered.some((m) => m.id === "default")).toBe(false)

    await store.runPromptTurn({
      opencodeSessionId: "oc-switch-drain",
      agent: "build",
      kind: "primary",
      modelId: "m-deep",
      prompt: userPrompt("switch-now"),
      onUpdate: () => {},
    })

    const afterSwitch = discoveredBatches[discoveredBatches.length - 1]
    expect(afterSwitch?.find((m) => m.id === "m-fast")?.contextLimit).toBe(600_000)
    expect(afterSwitch?.find((m) => m.id === "m-deep")?.contextLimit).toBe(750_000)

    const countBeforeNonForce = discoveryNewCount
    await store.discoverModels()
    expect(discoveryNewCount).toBe(countBeforeNonForce)
    await store.discoverModels({ force: true })
    expect(discoveryNewCount).toBe(countBeforeNonForce + 1)
  })

  test("aborting during model selection returns cancelled and does not wedge ready pendingModelSelection state", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-abort-select-"))
    tempDirs.push(workDir)
    const server = makeServerConfig(workDir)
    const discoveredBatches: Array<readonly ModelConfig[]> = []
    let releaseSetOption: (() => void) | undefined
    let markSetOptionEntered: (() => void) | undefined
    const setOptionStarted = new Promise<void>((resolve) => {
      markSetOptionEntered = resolve
    })

    const makeAgent = () =>
      agent({ name: "abort-select-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async () => ({
          sessionId: "abort-s1",
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "m-fast",
              options: [
                { value: "m-fast", name: "Fast" },
                { value: "m-deep", name: "Deep" },
              ],
            },
          ],
        }))
        .onRequest("session/set_config_option", async ({ params }) => {
          markSetOptionEntered?.()
          await new Promise<void>((resolve) => {
            releaseSetOption = resolve
          })
          return {
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: typeof params.value === "string" ? params.value : "m-deep",
                options: [
                  { value: "m-fast", name: "Fast" },
                  { value: "m-deep", name: "Deep" },
                ],
              },
            ],
          }
        })
        .onRequest("session/prompt", async ({ client }) => {
          await client.notify("session/update", {
            sessionId: "abort-s1",
            update: { sessionUpdate: "usage_update", used: 100, size: 777_000 },
          })
          await client.notify("session/update", {
            sessionId: "abort-s1",
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "recovered" } },
          })
          return { stopReason: "end_turn" }
        })

    const store = new AcpSessionStore({
      server,
      defaultCwd: workDir,
      onModelsDiscovered: (models) => {
        discoveredBatches.push(models)
      },
      connectClient: async (app) => {
        const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
        const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
        const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
        const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)
        void makeAgent().connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    stores.push(store)

    const abortController = new AbortController()
    const abortedTurn = store.runPromptTurn({
      opencodeSessionId: "oc-abort-select",
      agent: "build",
      kind: "primary",
      modelId: "m-deep",
      prompt: userPrompt("first"),
      signal: abortController.signal,
      onUpdate: () => {},
    })

    await setOptionStarted
    abortController.abort()
    const firstResult = await abortedTurn
    expect(firstResult.stopReason).toBe("cancelled")
    releaseSetOption?.()

    const recoveredResult = await store.runPromptTurn({
      opencodeSessionId: "oc-abort-select",
      agent: "build",
      kind: "primary",
      modelId: "m-fast",
      prompt: userPrompt("second"),
      onUpdate: () => {},
    })
    expect(recoveredResult.stopReason).toBe("end_turn")
    const latest = discoveredBatches[discoveredBatches.length - 1]
    expect(latest?.find((m) => m.id === "m-fast")?.contextLimit).toBe(777_000)
  })

  test("handles variant reset, server.cwd priority, connection idle timeout after errors, cross-provider history, and large stdin backpressure", async () => {
    const workDir = await mkdtemp(join(tmpdir(), "acp-state-misc-"))
    const subDir = join(workDir, "scoped")
    const { mkdir } = await import("node:fs/promises")
    await mkdir(subDir, { recursive: true })
    tempDirs.push(workDir)

    const scopedCfg = parsePluginConfig({
      servers: {
        test: {
          command: "test-agent",
          cwd: subDir,
          idleTimeoutMs: 30,
        },
      },
    }).servers[0]
    if (!scopedCfg) throw new Error("Expected server config")

    let connectionCount = 0
    let closeCount = 0
    let newCount = 0
    let currentThought = "medium"
    const configChanges: Array<{ configId: string; value: string }> = []
    const seenCwds: string[] = []

    const makeAgent = () =>
      agent({ name: "misc-agent" })
        .onRequest("initialize", async () => ({
          protocolVersion: PROTOCOL_VERSION,
          agentCapabilities: { loadSession: false },
        }))
        .onRequest("session/new", async ({ params }) => {
          newCount++
          seenCwds.push(params.cwd)
          currentThought = "medium"
          return {
            sessionId: `misc-s${newCount}`,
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
              {
                id: "thought_level",
                name: "Thinking",
                category: "thought_level",
                type: "select",
                currentValue: "medium",
                options: [
                  { value: "low", name: "Low" },
                  { value: "medium", name: "Medium" },
                ],
              },
            ],
          }
        })
        .onRequest("session/set_config_option", async ({ params, client }) => {
          configChanges.push({ configId: params.configId, value: String(params.value) })
          if (params.configId === "model" && params.value === "m2") {
            currentThought = "max"
            await client.notify("session/update", {
              sessionId: params.sessionId,
              update: {
                sessionUpdate: "config_option_update",
                configOptions: [
                  {
                    id: "model",
                    name: "Model",
                    category: "model",
                    type: "select",
                    currentValue: "m2",
                    options: [
                      { value: "m1", name: "M1" },
                      { value: "m2", name: "M2" },
                    ],
                  },
                  {
                    id: "thought_level",
                    name: "Thinking",
                    category: "thought_level",
                    type: "select",
                    currentValue: "medium",
                    options: [
                      { value: "medium", name: "Medium" },
                      { value: "max", name: "Max" },
                    ],
                  },
                ],
              },
            })
            return { configOptions: [] }
          }
          if (params.configId === "thought_level") {
            currentThought = String(params.value)
          }
          return {
            configOptions: [
              {
                id: "model",
                name: "Model",
                category: "model",
                type: "select",
                currentValue: "m2",
                options: [
                  { value: "m1", name: "M1" },
                  { value: "m2", name: "M2" },
                ],
              },
              {
                id: "thought_level",
                name: "Thinking",
                category: "thought_level",
                type: "select",
                currentValue: currentThought,
                options: [
                  { value: "medium", name: "Medium" },
                  { value: "max", name: "Max" },
                ],
              },
            ],
          }
        })
        .onRequest("session/close", async () => ({}))
        .onRequest("session/prompt", async ({ params, client }) => {
          await client.notify("session/update", {
            sessionId: params.sessionId,
            update: { sessionUpdate: "agent_message_chunk", content: { type: "text", text: "ok" } },
          })
          return { stopReason: "end_turn" }
        })

    const store = new AcpSessionStore({
      server: scopedCfg,
      defaultCwd: workDir,
      connectClient: async (app) => {
        connectionCount++
        const { clientStream, agentStream } = createLoopbackStreams()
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
    stores.push(store)

    await store.runPromptTurn({
      opencodeSessionId: "oc-misc-1",
      agent: "build",
      kind: "primary",
      modelId: "m2",
      thoughtLevel: "max",
      cwd: "/tmp/should-be-overridden",
      prompt: userPrompt("go-max"),
      onUpdate: () => {},
    })
    expect(seenCwds).toEqual([subDir])
    expect(configChanges).toEqual([
      { configId: "model", value: "m2" },
      { configId: "thought_level", value: "max" },
    ])

    await store.runPromptTurn({
      opencodeSessionId: "oc-misc-1",
      agent: "build",
      kind: "primary",
      modelId: "m2",
      prompt: [
        { role: "user", content: [{ type: "text", text: "go-max" }] },
        { role: "assistant", content: [{ type: "text", text: "ok" }] },
        { role: "user", content: [{ type: "text", text: "reset-variant" }] },
      ],
      onUpdate: () => {},
    })
    expect(configChanges).toEqual([
      { configId: "model", value: "m2" },
      { configId: "thought_level", value: "max" },
      { configId: "thought_level", value: "medium" },
    ])

    for (let i = 0; i < 40 && closeCount === 0; i++) {
      await new Promise((resolve) => setTimeout(resolve, 10))
    }
    expect(connectionCount).toBe(1)
    expect(closeCount).toBe(1)

    const crossBlocks = buildPromptBlocks({
      prompt: [
        { role: "user", content: [{ type: "text", text: "u1" }] },
        { role: "assistant", content: [{ type: "text", text: "acp-reply" }] },
        { role: "user", content: [{ type: "text", text: "u2" }] },
        {
          role: "assistant",
          content: [
            { type: "tool-call", toolCallId: "ext-1", toolName: "lookup", input: { key: "k" } },
            { type: "text", text: "other-provider-reply" },
          ],
        },
        { role: "user", content: [{ type: "text", text: "u3" }] },
      ],
      sentPromptCount: 1,
      sentMessageCount: 1,
      capabilities: { image: false, audio: false, embeddedContext: false },
      forwardSystemPrompt: false,
    })
    expect(crossBlocks.blocks).toEqual([
      { type: "text", text: "u2" },
      { type: "text", text: '[Previous Assistant Turn]\n[Tool Call (lookup): {"key":"k"}]\nother-provider-reply' },
      { type: "text", text: "[User]\nu3" },
    ])

    const singleModelStore = new AcpSessionStore({
      server: makeServerConfig(workDir),
      defaultCwd: workDir,
      connectClient: async (app) => {
        const { clientStream, agentStream } = createLoopbackStreams()
        void agent({ name: "single-model" })
          .onRequest("initialize", async () => ({
            protocolVersion: PROTOCOL_VERSION,
            agentCapabilities: { loadSession: false },
          }))
          .onRequest("session/new", async () => ({ sessionId: "single-s1" }))
          .onRequest("session/close", async () => ({}))
          .connect(agentStream)
        return connectAppWithStream(app, clientStream)
      },
    })
    stores.push(singleModelStore)
    expect(singleModelStore.hasSyncedLiveModels()).toBe(false)
    await singleModelStore.discoverModels()
    expect(singleModelStore.hasSyncedLiveModels()).toBe(true)

    const proc = Bun.spawn(["cat"], { stdin: "pipe", stdout: "pipe", stderr: "pipe" })
    const subStream = createSubprocessStream(proc)
    const writer = subStream.writable.getWriter()
    await writer.write({ jsonrpc: "2.0", method: "ping", params: { blob: "a".repeat(96 * 1024) } })
    proc.kill("SIGKILL")
    await proc.exited
    await expect(writer.write({ jsonrpc: "2.0", method: "ping", params: {} })).rejects.toThrow()
    writer.releaseLock()
  })
})
