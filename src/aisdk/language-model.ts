import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
  SharedV3Warning,
} from "@ai-sdk/provider"
import type { AcpSessionStore, PromptTurnInput } from "../acp/session-store"
import { StreamMapper } from "./stream-mapper"

function readHeader(
  headers: Readonly<Record<string, string | undefined>> | undefined,
  targetName: string,
): string | undefined {
  if (!headers) return undefined
  const lowerTarget = targetName.toLowerCase()
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === lowerTarget && typeof value === "string" && value.length > 0) {
      return value
    }
  }
  return undefined
}

function parseSessionKind(raw: string | undefined): PromptTurnInput["kind"] {
  switch (raw) {
    case "primary":
    case "title":
    case "compaction":
    case "generate":
      return raw
    default:
      return "primary"
  }
}

function readThoughtLevel(
  providerOptions: LanguageModelV3CallOptions["providerOptions"],
  providerId: string,
  headers: LanguageModelV3CallOptions["headers"],
  fallback: string | undefined,
): string | undefined {
  const scoped = providerOptions?.[providerId]
  if (scoped && typeof scoped === "object" && "thoughtLevel" in scoped) {
    const raw = scoped.thoughtLevel
    if (typeof raw === "string" && raw.length > 0) {
      return raw
    }
  }
  const fromHeader = readHeader(headers, "x-opencode-variant")
  if (fromHeader !== undefined) {
    return fromHeader
  }
  return fallback && fallback.length > 0 ? fallback : undefined
}

export type AcpLanguageModelOptions = {
  readonly providerId: string
  readonly modelId: string
  readonly store: AcpSessionStore
  readonly defaultThoughtLevel?: string
}

export class AcpLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const
  readonly provider: string
  readonly modelId: string
  readonly supportedUrls: Record<string, RegExp[]> = {}

  constructor(private readonly config: AcpLanguageModelOptions) {
    this.provider = config.providerId
    this.modelId = config.modelId
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream, request, response } = await this.doStream(options)
    const reader = stream.getReader()
    const content: LanguageModelV3Content[] = []
    const textBuffers = new Map<string, string>()
    const reasoningBuffers = new Map<string, string>()
    let warnings: SharedV3Warning[] = []
    let finishReason: LanguageModelV3FinishReason = { unified: "other", raw: undefined }
    let usage: LanguageModelV3Usage = {
      inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: undefined, text: undefined, reasoning: undefined },
    }

    try {
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        if (!value) continue

        switch (value.type) {
          case "stream-start":
            warnings = value.warnings
            break
          case "text-start":
            textBuffers.set(value.id, "")
            break
          case "text-delta":
            textBuffers.set(value.id, (textBuffers.get(value.id) ?? "") + value.delta)
            break
          case "text-end": {
            const text = textBuffers.get(value.id) ?? ""
            textBuffers.delete(value.id)
            content.push({ type: "text", text })
            break
          }
          case "reasoning-start":
            reasoningBuffers.set(value.id, "")
            break
          case "reasoning-delta":
            reasoningBuffers.set(value.id, (reasoningBuffers.get(value.id) ?? "") + value.delta)
            break
          case "reasoning-end": {
            const text = reasoningBuffers.get(value.id) ?? ""
            reasoningBuffers.delete(value.id)
            content.push({ type: "reasoning", text })
            break
          }
          case "tool-call":
            content.push(value)
            break
          case "tool-result":
            content.push(value)
            break
          case "file":
            content.push(value)
            break
          case "source":
            content.push(value)
            break
          case "finish":
            finishReason = value.finishReason
            usage = value.usage
            break
          case "error":
            throw value.error instanceof Error ? value.error : new Error(String(value.error))
        }
      }
    } finally {
      reader.releaseLock()
    }

    return {
      content,
      finishReason,
      usage,
      warnings,
      ...(request ? { request } : {}),
      ...(response ? { response } : {}),
    }
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const rawSessionId = readHeader(options.headers, "x-opencode-session-id")
    const rawKind = readHeader(options.headers, "x-opencode-kind")
    const opencodeSessionId = rawSessionId ?? `ephemeral-${crypto.randomUUID()}`
    const kind: PromptTurnInput["kind"] = rawSessionId ? parseSessionKind(rawKind) : "generate"
    const agent = readHeader(options.headers, "x-opencode-agent") ?? "default"
    const cwd = readHeader(options.headers, "x-opencode-cwd")
    const thoughtLevel = readThoughtLevel(
      options.providerOptions,
      this.provider,
      options.headers,
      this.config.defaultThoughtLevel,
    )

    const streamAbort = new AbortController()
    const combinedSignal = options.abortSignal
      ? AbortSignal.any([options.abortSignal, streamAbort.signal])
      : streamAbort.signal

    const mapper = new StreamMapper({
      turnPrefix: crypto.randomUUID().slice(0, 8),
      scopeToolCallIds: true,
      resolveSubagentMetadata: (childSessionId) =>
        this.config.store.getSubagentMetadata(opencodeSessionId, childSessionId),
    })
    let closed = false

    const enqueueSafe = (
      controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>,
      part: LanguageModelV3StreamPart,
    ) => {
      if (closed) return
      try {
        controller.enqueue(part)
      } catch {
        closed = true
      }
    }

    const closeSafe = (controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>) => {
      if (closed) return
      closed = true
      try {
        controller.close()
      } catch {}
    }

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        enqueueSafe(controller, { type: "stream-start", warnings: [] })

        void this.config.store
          .runPromptTurn({
            opencodeSessionId,
            agent,
            kind,
            modelId: this.modelId,
            ...(thoughtLevel !== undefined ? { thoughtLevel } : {}),
            ...(cwd !== undefined ? { cwd } : {}),
            prompt: options.prompt,
            signal: combinedSignal,
            onUpdate: (update, sourceSessionId) => {
              for (const part of mapper.push(update, sourceSessionId)) {
                enqueueSafe(controller, part)
              }
            },
          })
          .then((result) => {
            for (const part of mapper.finish(result.stopReason, result.usage)) {
              enqueueSafe(controller, part)
            }
            closeSafe(controller)
          })
          .catch((error) => {
            if (combinedSignal.aborted) {
              for (const part of mapper.finish("cancelled")) {
                enqueueSafe(controller, part)
              }
            } else {
              for (const part of mapper.flush()) {
                enqueueSafe(controller, part)
              }
              enqueueSafe(controller, { type: "error", error })
            }
            closeSafe(controller)
          })
      },
      cancel: () => {
        closed = true
        streamAbort.abort()
      },
    })

    return { stream }
  }
}
