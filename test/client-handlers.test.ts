import { client, RequestError, ndJsonStream } from "@agentclientprotocol/sdk"
import { afterEach, describe, expect, test } from "bun:test"
import { mkdtemp, mkdir, rm, symlink } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join, resolve } from "node:path"
import {
  buildChildEnv,
  registerClientHandlers,
  resolveContainedPath,
  selectPermissionOutcome,
  sliceTextLines,
  TerminalRegistry,
} from "../src/acp/client-handlers"

describe("buildChildEnv", () => {
  test("strips listed keys, drops undefined entries, and applies overrides after stripping", () => {
    const env = buildChildEnv({
      baseEnv: {
        PATH: "/usr/bin",
        SECRET_KEY_A: "secret",
        SECRET_KEY_B: "secret2",
        EMPTY: undefined,
      },
      stripEnv: ["SECRET_KEY_A", "SECRET_KEY_B"],
      overrideEnv: {
        SECRET_KEY_A: "explicit-override",
        CUSTOM: "1",
      },
    })

    expect(env).toEqual({
      PATH: "/usr/bin",
      SECRET_KEY_A: "explicit-override",
      CUSTOM: "1",
    })
  })
})

describe("resolveContainedPath", () => {
  const tempDirs: string[] = []

  afterEach(async () => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()
      if (dir) await rm(dir, { recursive: true, force: true })
    }
  })

  test("resolves relative and nested missing paths inside workspace root", async () => {
    const root = await mkdtemp(join(tmpdir(), "acp-path-"))
    tempDirs.push(root)

    expect(
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "nested/new/file.ts",
        allowOutsideCwd: false,
      }),
    ).toBe(resolve(root, "nested/new/file.ts"))
  })

  test("rejects lexical traversal and symlink escapes with RequestError -32602", async () => {
    const root = await mkdtemp(join(tmpdir(), "acp-root-"))
    const outside = await mkdtemp(join(tmpdir(), "acp-outside-"))
    tempDirs.push(root, outside)

    await Bun.write(join(outside, "secret.txt"), "top-secret")
    await symlink(outside, join(root, "escape-link"))

    expect(() =>
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "../outside.txt",
        allowOutsideCwd: false,
      }),
    ).toThrow(RequestError)

    expect(() =>
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "escape-link/secret.txt",
        allowOutsideCwd: false,
      }),
    ).toThrow(RequestError)

    await symlink(join(outside, "missing-target.txt"), join(root, "dangling-link.txt"))
    await symlink(join(outside, "missing-dir"), join(root, "dangling-dir"))

    expect(() =>
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "dangling-link.txt",
        allowOutsideCwd: false,
      }),
    ).toThrow(RequestError)

    expect(() =>
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "dangling-dir/nested/file.txt",
        allowOutsideCwd: false,
      }),
    ).toThrow(RequestError)

    expect(
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "../outside.txt",
        allowOutsideCwd: true,
      }),
    ).toBe(resolve(root, "../outside.txt"))
  })

  test("resolves relative dangling symlinks inside symlinked parent directories against real parent", async () => {
    const base = await mkdtemp(join(tmpdir(), "acp-symlink-parent-"))
    tempDirs.push(base)
    const root = join(base, "workspace")
    const outsideSub = join(base, "outside", "nested")
    await mkdir(root, { recursive: true })
    await mkdir(outsideSub, { recursive: true })
    await symlink(outsideSub, join(root, "linked-dir"))
    await symlink("../missing-secret.txt", join(outsideSub, "rel-dangling"))

    expect(() =>
      resolveContainedPath({
        rootCwd: root,
        requestedPath: "linked-dir/rel-dangling",
        allowOutsideCwd: false,
      }),
    ).toThrow(RequestError)
  })

  test("resolves canonical realpath when workspace root itself is a symlink", async () => {
    const base = await mkdtemp(join(tmpdir(), "acp-sym-root-"))
    tempDirs.push(base)
    const realRoot = join(base, "real-ws")
    const linkRoot = join(base, "link-ws")
    await mkdir(join(realRoot, "src"), { recursive: true })
    await Bun.write(join(realRoot, "src/main.ts"), "export const x = 1\n")
    await symlink(realRoot, linkRoot)

    expect(
      resolveContainedPath({
        rootCwd: linkRoot,
        requestedPath: join(realRoot, "src/main.ts"),
        allowOutsideCwd: false,
      }),
    ).toBe(resolve(realRoot, "src/main.ts"))
  })
})

describe("sliceTextLines", () => {
  test("slices 1-based line and limit combinations cleanly", () => {
    const content = "a\nb\nc\nd\ne"

    expect(sliceTextLines({ content })).toBe(content)
    expect(sliceTextLines({ content, line: 2, limit: 2 })).toBe("b\nc")
    expect(sliceTextLines({ content, limit: 2 })).toBe("a\nb")
    expect(sliceTextLines({ content, line: 4 })).toBe("d\ne")
    expect(sliceTextLines({ content, line: 2, limit: 0 })).toBe("")
    expect(sliceTextLines({ content, line: 99, limit: 5 })).toBe("")
  })
})

describe("selectPermissionOutcome", () => {
  test("selects preferred allow and reject kinds, falls back by prefix, and cancels on empty", () => {
    expect(
      selectPermissionOutcome(
        [
          { optionId: "always", kind: "allow_always", name: "Always" },
          { optionId: "once", kind: "allow_once", name: "Once" },
        ],
        "allow",
      ),
    ).toEqual({ outcome: { outcome: "selected", optionId: "once" } })

    expect(
      selectPermissionOutcome(
        [
          { optionId: "rej-always", kind: "reject_always", name: "Never" },
          { optionId: "rej-once", kind: "reject_once", name: "Reject" },
        ],
        "reject",
      ),
    ).toEqual({ outcome: { outcome: "selected", optionId: "rej-once" } })

    expect(selectPermissionOutcome([{ optionId: "custom", kind: "allow_session", name: "Session" }], "allow")).toEqual({
      outcome: { outcome: "selected", optionId: "custom" },
    })

    expect(selectPermissionOutcome([], "allow")).toEqual({
      outcome: { outcome: "cancelled" },
    })

    expect(selectPermissionOutcome([{ optionId: "once", kind: "allow_once", name: "Once" }], "cancelled")).toEqual({
      outcome: { outcome: "cancelled" },
    })
  })

  test("returns cancelled outcome when session/request_permission signal aborts", async () => {
    const { agent } = await import("@agentclientprotocol/sdk")
    const clientToAgent = new TransformStream<Uint8Array, Uint8Array>()
    const agentToClient = new TransformStream<Uint8Array, Uint8Array>()
    const clientStream = ndJsonStream(clientToAgent.writable, agentToClient.readable)
    const agentStream = ndJsonStream(agentToClient.writable, clientToAgent.readable)

    const terminals = new TerminalRegistry()
    const app = client({ name: "perm-cancel-client" })
    let sawAbortedSignal = false

    registerClientHandlers({
      app,
      resolveCwd: () => tmpdir(),
      onPermissionRequest: async (_req, signal) => {
        await new Promise<void>((resolve) => {
          if (signal?.aborted) {
            sawAbortedSignal = true
            resolve()
            return
          }
          signal?.addEventListener(
            "abort",
            () => {
              sawAbortedSignal = true
              resolve()
            },
            { once: true },
          )
        })
        return "allow"
      },
      terminals,
      baseEnv: {},
      stripEnv: [],
      serverEnv: {},
      allowOutsideCwd: false,
      capabilities: { fs: false, terminal: false },
    })

    let permissionResult: unknown
    const agentApp = agent({ name: "perm-cancel-agent" })
      .onRequest("initialize", async () => ({
        protocolVersion: 1,
      }))
      .onRequest("session/prompt", async ({ client }) => {
        const controller = new AbortController()
        setTimeout(() => controller.abort(), 15)
        permissionResult = await client.request(
          "session/request_permission",
          {
            sessionId: "s-1",
            toolCall: { toolCallId: "t-1", title: "edit" },
            options: [{ optionId: "allow", kind: "allow_once", name: "Allow" }],
          },
          { cancellationSignal: controller.signal },
        )
        return { stopReason: "end_turn" as const }
      })

    void agentApp.connect(agentStream)
    await app.connectWith(clientStream, async (ctx) => {
      await ctx.request("initialize", { protocolVersion: 1, clientCapabilities: {} })
      await ctx.request("session/prompt", { sessionId: "s-1", prompt: [{ type: "text", text: "go" }] })
    })
    terminals.releaseAll()

    expect(sawAbortedSignal).toBe(true)
    expect(permissionResult).toEqual({ outcome: { outcome: "cancelled" } })
  })
})

describe("TerminalRegistry", () => {
  const registries: TerminalRegistry[] = []

  afterEach(() => {
    while (registries.length > 0) {
      const reg = registries.pop()
      reg?.releaseAll()
    }
  })

  test("truncates output past outputByteLimit and rejects unknown terminals", async () => {
    const registry = new TerminalRegistry()
    registries.push(registry)

    const id = registry.create({
      command: "sh",
      args: ["-c", "printf '0123456789abcdef'"],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
      outputByteLimit: 6,
    })

    const status = await registry.waitForExit(id)
    expect(status.exitCode).toBe(0)

    const out = registry.output(id)
    expect(out.truncated).toBe(true)
    expect(out.output).toBe("abcdef")
    expect(out.exitStatus?.exitCode).toBe(0)

    registry.release(id)
    registry.release(id)
    expect(() => registry.output(id)).toThrow(RequestError)
  })

  test("preserves valid UTF-8 boundaries when truncating multibyte output", async () => {
    const registry = new TerminalRegistry()
    registries.push(registry)

    const id = registry.create({
      command: "sh",
      args: ["-c", "printf '\\360\\237\\230\\200\\360\\237\\230\\201\\360\\237\\230\\202'"],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
      outputByteLimit: 10,
    })

    const status = await registry.waitForExit(id)
    expect(status.exitCode).toBe(0)

    const out = registry.output(id)
    expect(out.truncated).toBe(true)
    expect(out.output.includes("\uFFFD")).toBe(false)
    expect(out.output).toBe("😁😂")
  })

  test("kills running process and cleans up via releaseAll", async () => {
    const registry = new TerminalRegistry()
    registries.push(registry)

    const id = registry.create({
      command: "sleep",
      args: ["30"],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
    })

    registry.kill(id)
    const status = await registry.waitForExit(id)
    expect(status.exitCode === null || status.exitCode !== 0 || status.signal !== null).toBe(true)

    registry.releaseAll()
    expect(() => registry.kill(id)).toThrow()
  })

  test("wraps shell commands when args is empty and scopes releaseForSession", async () => {
    const registry = new TerminalRegistry()
    registries.push(registry)

    const shellId = registry.create({
      sessionId: "sess-a",
      command: "echo hi && echo ok",
      args: [],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
    })
    const shellStatus = await registry.waitForExit(shellId)
    expect(shellStatus.exitCode).toBe(0)
    expect(registry.output(shellId, "sess-a").output.trim()).toBe("hi\nok")
    expect(() => registry.output(shellId, "sess-b")).toThrow(RequestError)

    const sleepA = registry.create({
      sessionId: "sess-a",
      command: "sleep",
      args: ["30"],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
    })
    const sleepB = registry.create({
      sessionId: "sess-b",
      command: "echo alive",
      args: [],
      cwd: tmpdir(),
      env: { PATH: process.env.PATH ?? "/usr/bin:/bin" },
    })

    registry.releaseForSession("sess-a")
    expect(() => registry.output(sleepA)).toThrow(RequestError)
    const bStatus = await registry.waitForExit(sleepB)
    expect(bStatus.exitCode).toBe(0)
    expect(registry.output(sleepB).output.trim()).toBe("alive")
  })
})
