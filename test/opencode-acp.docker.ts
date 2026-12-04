import type { LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { describe, expect, test } from "bun:test"
import { existsSync } from "node:fs"
import { cp, mkdtemp, rm, symlink } from "node:fs/promises"
import { join } from "node:path"
import { AcpSessionStore } from "../src/acp/session-store"
import { AcpLanguageModel } from "../src/aisdk/language-model"
import { parsePluginConfig, type ModelConfig } from "../src/config"

const dockerLiveEnabled = process.env.ACP_DOCKER_LIVE === "1"

function selectFreeModel(models: readonly ModelConfig[]): ModelConfig {
  const bigPickle = models.find((model) => model.id === "opencode/big-pickle")
  if (bigPickle) return bigPickle
  const freeModel = models.find((model) => model.id.startsWith("opencode/") && model.id.endsWith("-free"))
  if (freeModel) return freeModel
  const anyFree = models.find((model) => model.id.endsWith("-free"))
  if (anyFree) return anyFree
  throw new Error(`No free OpenCode model found in discovered models: ${models.map((m) => m.id).join(", ")}`)
}

async function readStreamText(stream: ReadableStream<LanguageModelV3StreamPart>): Promise<{
  readonly text: string
  readonly finished: boolean
  readonly errors: unknown[]
}> {
  const reader = stream.getReader()
  const chunks: string[] = []
  const errors: unknown[] = []
  let finished = false

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    if (!value) continue
    if (value.type === "text-delta") {
      chunks.push(value.delta)
    } else if (value.type === "finish") {
      finished = true
    } else if (value.type === "error") {
      errors.push(value.error)
    }
  }

  return { text: chunks.join(""), finished, errors }
}

async function listChildOpenCodePids(): Promise<string[]> {
  const proc = Bun.spawn(["sh", "-c", "ps -o pid=,stat=,comm= 2>/dev/null || true"], {
    stdout: "pipe",
    stderr: "ignore",
  })
  const output = await new Response(proc.stdout).text()
  await proc.exited
  const pids: string[] = []
  for (const line of output.split("\n")) {
    const trimmed = line.trim()
    if (!trimmed) continue
    const parts = trimmed.split(/\s+/)
    const pid = parts[0]
    const stat = parts[1] ?? ""
    const comm = parts.slice(2).join(" ")
    if (pid && !stat.startsWith("Z") && comm.includes("opencode")) {
      pids.push(pid)
    }
  }
  return pids
}

async function waitForZeroOpenCodePids(timeoutMs = 3_000): Promise<string[]> {
  const deadline = Date.now() + timeoutMs
  let pids = await listChildOpenCodePids()
  while (pids.length > 0 && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 100))
    pids = await listChildOpenCodePids()
  }
  return pids
}

describe("Dockerized generic opencode acp integration", () => {
  test.skipIf(!dockerLiveEnabled)(
    "discovers free models from opencode acp, streams multi-turn responses, and leaves zero child processes",
    async () => {
      const workDir = await mkdtemp(join("/tmp", "acp-docker-direct-"))
      const parsed = parsePluginConfig({
        servers: {
          "generic-opencode": {
            command: "opencode",
            args: ["acp"],
            cwd: workDir,
          },
        },
      })
      const server = parsed.servers[0]
      if (!server) throw new Error("Missing generic-opencode server config")

      const store = new AcpSessionStore({
        server,
        defaultCwd: workDir,
        discoveryTimeoutMs: 25_000,
      })

      let selectedModelId = ""
      try {
        const models = await store.discoverModels()
        expect(models.length).toBeGreaterThan(0)
        expect(models.some((model) => model.id.startsWith("opencode/"))).toBe(true)

        const chosen = selectFreeModel(models)
        selectedModelId = chosen.id

        const languageModel = new AcpLanguageModel({
          providerId: server.providerId,
          modelId: chosen.id,
          store,
        })

        const sessionId = `docker-session-${crypto.randomUUID()}`
        const turn1 = await languageModel.doStream({
          prompt: [
            {
              role: "user",
              content: [{ type: "text", text: "Reply with only: ALPHA_OK" }],
            },
          ],
          headers: {
            "x-opencode-session-id": sessionId,
            "x-opencode-kind": "primary",
          },
        })
        const res1 = await readStreamText(turn1.stream)
        expect(res1.errors).toEqual([])
        expect(res1.finished).toBe(true)
        expect(res1.text.trim().length).toBeGreaterThan(0)

        const turn2 = await languageModel.doStream({
          prompt: [
            {
              role: "user",
              content: [{ type: "text", text: "Reply with only: ALPHA_OK" }],
            },
            {
              role: "assistant",
              content: [{ type: "text", text: res1.text }],
            },
            {
              role: "user",
              content: [{ type: "text", text: "Reply with only: BETA_OK" }],
            },
          ],
          headers: {
            "x-opencode-session-id": sessionId,
            "x-opencode-kind": "primary",
          },
        })
        const res2 = await readStreamText(turn2.stream)
        expect(res2.errors).toEqual([])
        expect(res2.finished).toBe(true)
        expect(res2.text.trim().length).toBeGreaterThan(0)
      } finally {
        await store.closeAll()
        await rm(workDir, { recursive: true, force: true })
      }

      expect(selectedModelId.length).toBeGreaterThan(0)
      expect(await waitForZeroOpenCodePids()).toEqual([])
    },
    90_000,
  )

  test.skipIf(!dockerLiveEnabled)(
    "runs standalone opencode CLI through built dist/index.js plugin against opencode acp free model",
    async () => {
      const repoRoot = process.env.ACP_REPO_ROOT ?? "/workspace"
      const distEntry = join(repoRoot, "dist/index.js")
      expect(existsSync(distEntry)).toBe(true)

      const tempRoot = await mkdtemp(join("/tmp", "acp-docker-cli-"))
      const fakeHome = join(tempRoot, "home")
      const workDir = join(tempRoot, "work")
      const configDir = join(fakeHome, ".config/opencode")
      const pluginPkgDir = join(tempRoot, "plugin-pkg")

      try {
        await Bun.write(join(workDir, ".keep"), "")
        await Bun.write(
          join(pluginPkgDir, "package.json"),
          JSON.stringify(
            {
              name: "opencode-acp-provider",
              version: "0.1.0",
              type: "module",
              main: "./dist/index.js",
              exports: {
                ".": "./dist/index.js",
              },
            },
            null,
            2,
          ),
        )
        await cp(join(repoRoot, "dist"), join(pluginPkgDir, "dist"), { recursive: true })
        await symlink(join(repoRoot, "node_modules"), join(pluginPkgDir, "node_modules"))

        const discoverCfg = parsePluginConfig({
          servers: {
            "generic-acp": {
              command: "opencode",
              args: ["acp"],
              cwd: workDir,
            },
          },
        })
        const discoverServer = discoverCfg.servers[0]
        if (!discoverServer) throw new Error("Missing generic-acp server config")

        const probeStore = new AcpSessionStore({
          server: discoverServer,
          defaultCwd: workDir,
          discoveryTimeoutMs: 25_000,
        })
        let chosenId: string
        try {
          const models = await probeStore.discoverModels()
          chosenId = selectFreeModel(models).id
        } finally {
          await probeStore.closeAll()
        }

        await Bun.write(
          join(configDir, "opencode.jsonc"),
          JSON.stringify(
            {
              plugins: [
                {
                  package: pluginPkgDir,
                  options: {
                    servers: {
                      "generic-acp": {
                        command: "opencode",
                        args: ["acp"],
                        models: [chosenId],
                      },
                    },
                  },
                },
              ],
            },
            null,
            2,
          ),
        )

        const proc = Bun.spawn(
          [
            "opencode",
            "run",
            "--standalone",
            "--archived",
            "--print-logs",
            "--log-level",
            "warn",
            "--model",
            `acp:generic-acp/${chosenId}`,
            "Reply with only: OK",
          ],
          {
            cwd: workDir,
            env: {
              ...process.env,
              HOME: fakeHome,
            },
            stdout: "pipe",
            stderr: "pipe",
          },
        )

        const [stdout, stderr, exitCode] = await Promise.all([
          new Response(proc.stdout).text(),
          new Response(proc.stderr).text(),
          proc.exited,
        ])

        if (exitCode !== 0) {
          throw new Error(`opencode run exited ${exitCode}\nstdout:\n${stdout}\nstderr:\n${stderr}`)
        }
        expect(exitCode).toBe(0)
        expect(stdout).toContain("OK")
      } finally {
        await rm(tempRoot, { recursive: true, force: true })
      }

      expect(await waitForZeroOpenCodePids()).toEqual([])
    },
    90_000,
  )
})
