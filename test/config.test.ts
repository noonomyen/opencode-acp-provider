import { describe, expect, test } from "bun:test"
import {
  DEFAULT_IDLE_TIMEOUT_MS,
  isProviderId,
  isServerId,
  MAX_IDLE_TIMEOUT_MS,
  parsePluginConfig,
} from "../src/config"

describe("parsePluginConfig", () => {
  test("returns empty servers for undefined or null options", () => {
    expect(parsePluginConfig(undefined)).toEqual({ defaultStripEnv: [], servers: [] })
    expect(parsePluginConfig(null)).toEqual({ defaultStripEnv: [], servers: [] })
  })

  test("parses shorthand string and tuple servers with defaults", () => {
    const parsed = parsePluginConfig({
      defaultStripEnv: ["TOKEN_A", "TOKEN_B"],
      servers: {
        alpha: "alpha-bin",
        beta: ["beta-bin", "acp"],
        gamma: ["runner", "-y", "gamma-pkg"],
      },
    })

    expect(parsed.defaultStripEnv).toEqual(["TOKEN_A", "TOKEN_B"])
    expect(parsed.servers).toHaveLength(3)

    const [alpha, beta, gamma] = parsed.servers
    expect(alpha?.command).toBe("alpha-bin")
    expect(alpha?.name).toBe("ACP: alpha")
    expect(alpha?.args).toEqual([])
    expect(String(alpha?.providerId)).toBe("acp:alpha")
    expect(alpha?.stripEnv).toEqual(["TOKEN_A", "TOKEN_B"])
    expect(alpha?.idleTimeoutMs).toBe(DEFAULT_IDLE_TIMEOUT_MS)
    expect(alpha?.models).toEqual([{ id: "default", name: "Default" }])
    expect(alpha?.capabilities).toEqual({ fs: true, terminal: true })
    expect(alpha?.allowOutsideCwd).toBe(false)
    expect(alpha?.forwardSystemPrompt).toBe(false)

    expect(beta?.command).toBe("beta-bin")
    expect(beta?.args).toEqual(["acp"])
    expect(beta?.forwardSystemPrompt).toBe(false)

    expect(gamma?.command).toBe("runner")
    expect(gamma?.args).toEqual(["-y", "gamma-pkg"])
  })

  test("parses full server object and deduplicates stripEnv", () => {
    const parsed = parsePluginConfig({
      defaultStripEnv: ["TOKEN_A"],
      servers: {
        "agent-one": {
          command: "agent-one-bin",
          args: ["--acp"],
          name: "Agent One",
          providerId: "custom-agent-one",
          cwd: "/tmp/workspace",
          env: { AGENT_MODE: "plan" },
          stripEnv: ["TOKEN_A", "CUSTOM_SECRET"],
          models: [
            "model-a",
            {
              id: "model-b",
              name: "Model B",
              reasoning: true,
              variants: ["low", "high", "low", ""],
              contextLimit: 128_000,
            },
          ],
          modelConfigOptionId: "model",
          idleTimeoutMs: 60_000,
          capabilities: { fs: true, terminal: false },
          allowOutsideCwd: true,
          forwardSystemPrompt: true,
        },
      },
    })

    const server = parsed.servers[0]
    expect(server).toBeDefined()
    expect(String(server?.providerId)).toBe("custom-agent-one")
    expect(server?.name).toBe("ACP: Agent One")
    expect(server?.cwd).toBe("/tmp/workspace")
    expect(server?.env).toEqual({ AGENT_MODE: "plan" })
    expect(server?.stripEnv).toEqual(["TOKEN_A", "CUSTOM_SECRET"])
    expect(server?.models).toEqual([
      { id: "model-a", name: "model-a" },
      { id: "model-b", name: "Model B", reasoning: true, variants: ["low", "high"], contextLimit: 128_000 },
    ])
    expect(server?.modelConfigOptionId).toBe("model")
    expect(server?.idleTimeoutMs).toBe(60_000)
    expect(server?.capabilities).toEqual({ fs: true, terminal: false })
    expect(server?.allowOutsideCwd).toBe(true)
    expect(server?.forwardSystemPrompt).toBe(true)
  })

  test("rejects invalid configs, idleTimeoutMs overflow, and duplicate provider IDs", () => {
    expect(() => parsePluginConfig("invalid")).toThrow()
    expect(() => parsePluginConfig({ servers: { "bad id": "alpha-bin" } })).toThrow()
    expect(() => parsePluginConfig({ servers: { "bad/id": "alpha-bin" } })).toThrow()
    expect(() => parsePluginConfig({ servers: { alpha: "   " } })).toThrow()
    expect(() =>
      parsePluginConfig({
        servers: {
          alpha: { command: "alpha-bin", idleTimeoutMs: 0 },
        },
      }),
    ).toThrow()
    expect(() =>
      parsePluginConfig({
        servers: {
          alpha: { command: "alpha-bin", idleTimeoutMs: MAX_IDLE_TIMEOUT_MS + 1 },
        },
      }),
    ).toThrow()
    expect(() =>
      parsePluginConfig({
        servers: {
          "agent-one": { command: "alpha-bin", providerId: "shared" },
          "agent-two": { command: "beta-bin", providerId: "shared" },
        },
      }),
    ).toThrow()
    expect(() =>
      parsePluginConfig({
        servers: {
          alpha: { command: "alpha-bin", models: [{ id: "m1", contextLimit: 0 }] },
        },
      }),
    ).toThrow()
  })

  test("validates branded ServerId and ProviderId guards", () => {
    expect(isServerId("agent-one")).toBe(true)
    expect(isServerId("agent_two.1")).toBe(true)
    expect(isServerId("")).toBe(false)
    expect(isServerId("bad/id")).toBe(false)

    expect(isProviderId("acp:agent-one")).toBe(true)
    expect(isProviderId("")).toBe(false)
    expect(isProviderId("acp provider")).toBe(false)
    expect(isProviderId("acp/agent")).toBe(false)
    expect(isProviderId("acp#variant")).toBe(false)
  })

  test("avoids double ACP prefix when name already starts with ACP: and falls back to serverId when blank", () => {
    const parsed = parsePluginConfig({
      servers: {
        prefixed: { command: "alpha-bin", name: "ACP: Custom Alpha" },
        lowercase: { command: "beta-bin", args: ["acp"], name: "acp:Custom Beta" },
        blank: { command: "gamma-bin", name: "   " },
        prefixOnly: { command: "delta-bin", name: "ACP:   " },
      },
    })
    expect(parsed.servers[0]?.name).toBe("ACP: Custom Alpha")
    expect(parsed.servers[1]?.name).toBe("ACP: Custom Beta")
    expect(parsed.servers[2]?.name).toBe("ACP: blank")
    expect(parsed.servers[3]?.name).toBe("ACP: prefixOnly")
  })
})
