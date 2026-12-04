import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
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

  async doGenerate(): Promise<never> {
    throw new Error(`Provider "${this.provider}" only supports streaming via doStream()`)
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
