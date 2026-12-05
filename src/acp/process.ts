import {
  client,
  ndJsonStream,
  PROTOCOL_VERSION,
  type ClientApp,
  type ClientContext,
  type Stream,
} from "@agentclientprotocol/sdk"
import { Schema } from "effect"
import type { AcpServerConfig } from "../config"
import {
  buildChildEnv,
  hasProcessExited,
  killProcessTree,
  registerClientHandlers,
  TerminalRegistry,
  type OperationAuthorizeHandler,
  type PermissionHandler,
} from "./client-handlers"

export type AgentCapabilities = {
  readonly loadSession: boolean
  readonly promptCapabilities: {
    readonly image: boolean
    readonly audio: boolean
    readonly embeddedContext: boolean
  }
}

export type AuthMethod = {
  readonly id: string
  readonly name: string
  readonly description?: string | null
}

const AuthMethodSchema = Schema.Struct({
  id: Schema.String,
  name: Schema.String,
  description: Schema.optional(Schema.NullOr(Schema.String)),
})

const InitializeResponseSchema = Schema.Struct({
  protocolVersion: Schema.optional(Schema.Number),
  agentCapabilities: Schema.optional(
    Schema.Struct({
      loadSession: Schema.optional(Schema.Boolean),
      promptCapabilities: Schema.optional(
        Schema.Struct({
          image: Schema.optional(Schema.Boolean),
          audio: Schema.optional(Schema.Boolean),
          embeddedContext: Schema.optional(Schema.Boolean),
        }),
      ),
    }),
  ),
  authMethods: Schema.optional(Schema.Array(AuthMethodSchema)),
})

const SessionUpdateEnvelopeSchema = Schema.Struct({
  sessionId: Schema.String,
  update: Schema.Unknown,
})

const decodeInitializeResponse = Schema.decodeUnknownSync(InitializeResponseSchema)
const decodeSessionUpdateEnvelope = Schema.decodeUnknownOption(SessionUpdateEnvelopeSchema)

export type ClientConnectionHandle = {
  readonly context: ClientContext
  readonly closed: Promise<void>
  readonly close: () => Promise<void>
}

export type ConnectClientApp = (app: ClientApp) => Promise<ClientConnectionHandle>

export type AcpProcessConnection = {
  readonly context: ClientContext
  readonly agentCapabilities: AgentCapabilities
  readonly authMethods: readonly AuthMethod[]
  readonly isAlive: () => boolean
  readonly drainStderrTail: () => Promise<string>
  readonly drainUpdates: (sessionId: string) => Promise<void>
  readonly releaseSessionTerminals: (sessionId: string) => void
  readonly close: () => Promise<void>
}

const STDERR_TAIL_LIMIT_BYTES = 8192
const KILL_GRACE_MS = 1000

async function collectStderrTail(
  stream: ReadableStream<Uint8Array> | number | undefined,
  onTail: (text: string) => void,
): Promise<void> {
  if (!stream || typeof stream === "number") return
  const reader = stream.getReader()
  const decoder = new TextDecoder("utf-8", { fatal: false })
  let buffer = ""
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      if (!value) continue
      buffer += decoder.decode(value, { stream: true })
      if (buffer.length > STDERR_TAIL_LIMIT_BYTES) {
        buffer = buffer.slice(buffer.length - STDERR_TAIL_LIMIT_BYTES)
      }
      onTail(buffer)
    }
    const rest = decoder.decode()
    if (rest.length > 0) {
      buffer += rest
      if (buffer.length > STDERR_TAIL_LIMIT_BYTES) {
        buffer = buffer.slice(buffer.length - STDERR_TAIL_LIMIT_BYTES)
      }
      onTail(buffer)
    }
  } catch {
  } finally {
    reader.releaseLock()
  }
}

export function createSubprocessStream(proc: ReturnType<typeof Bun.spawn>): Stream {
  const stdin = proc.stdin
  const stdout = proc.stdout
  if (!stdin || typeof stdin === "number" || !stdout || typeof stdout === "number") {
    throw new Error("ACP subprocess requires piped stdin and stdout")
  }

  let ended = false
  const endStdin = () => {
    if (ended || hasProcessExited(proc)) return
    ended = true
    try {
      stdin.end()
    } catch {}
  }

  const writable = new WritableStream<Uint8Array>({
    async write(chunk) {
      if (ended || hasProcessExited(proc)) {
        throw new Error("ACP subprocess stdin is closed")
      }
      await stdin.write(chunk)
      await stdin.flush()
    },
    close() {
      endStdin()
    },
    abort() {
      endStdin()
    },
  })

  return ndJsonStream(writable, stdout)
}

export function connectAppWithStream(app: ClientApp, stream: Stream): Promise<ClientConnectionHandle> {
  return new Promise<ClientConnectionHandle>((resolveReady, rejectReady) => {
    let settled = false
    let releaseConnection!: () => void
    let markClosed!: () => void
    const holdOpen = new Promise<void>((resolve) => {
      releaseConnection = resolve
    })
    const closed = new Promise<void>((resolve) => {
      markClosed = resolve
    })

    const run = app
      .connectWith(stream, async (context) => {
        settled = true
        resolveReady({
          context,
          closed,
          close: async () => {
            releaseConnection()
            await closed
          },
        })
        await holdOpen
      })
      .catch((error) => {
        if (!settled) {
          settled = true
          rejectReady(error)
        }
      })
      .finally(() => {
        markClosed()
      })

    void run
  })
}

async function terminateProcess(proc: ReturnType<typeof Bun.spawn>): Promise<void> {
  if (hasProcessExited(proc)) return
  killProcessTree(proc, "SIGTERM")

  let graceTimer: ReturnType<typeof setTimeout> | undefined
  const exited = await Promise.race([
    proc.exited.then(() => true),
    new Promise<boolean>((resolve) => {
      graceTimer = setTimeout(() => resolve(false), KILL_GRACE_MS)
      if (
        typeof graceTimer === "object" &&
        graceTimer !== null &&
        "unref" in graceTimer &&
        typeof graceTimer.unref === "function"
      ) {
        graceTimer.unref()
      }
    }),
  ])
  if (graceTimer !== undefined) {
    clearTimeout(graceTimer)
  }

  if (!exited) {
    killProcessTree(proc, "SIGKILL")
    await proc.exited.catch(() => {})
  }
}

export async function startAcpProcess(input: {
  readonly server: AcpServerConfig
  readonly defaultCwd: string
  readonly resolveCwd: (acpSessionId: string) => string
  readonly resolveQueueKey?: (sessionId: string, update: unknown) => string
  readonly onPermissionRequest: PermissionHandler
  readonly onAuthorizeOperation?: OperationAuthorizeHandler
  readonly onSessionUpdate: (sessionId: string, update: unknown) => Promise<void> | void
  readonly onDisconnect?: () => void
  readonly baseEnv?: Readonly<Record<string, string | undefined>>
  readonly connectClient?: ConnectClientApp
  readonly signal?: AbortSignal
}): Promise<AcpProcessConnection> {
  const baseEnv = input.baseEnv ?? process.env
  const terminals = new TerminalRegistry()
  const updateQueues = new Map<string, Promise<void>>()
  let alive = true
  let closing = false
  let disconnected = false
  let closePromise: Promise<void> | undefined
  let stderrTail = ""
  let stderrDone: Promise<void> = Promise.resolve()
  let proc: ReturnType<typeof Bun.spawn> | undefined
  let connection: ClientConnectionHandle | undefined

  const drainStderrTail = async (): Promise<string> => {
    let exitTimer: ReturnType<typeof setTimeout> | undefined
    if (proc) {
      await Promise.race([
        proc.exited,
        new Promise<void>((resolve) => {
          exitTimer = setTimeout(resolve, 100)
          if (
            typeof exitTimer === "object" &&
            exitTimer !== null &&
            "unref" in exitTimer &&
            typeof exitTimer.unref === "function"
          ) {
            exitTimer.unref()
          }
        }),
      ])
      if (exitTimer !== undefined) {
        clearTimeout(exitTimer)
      }
    }
    let timer: ReturnType<typeof setTimeout> | undefined
    await Promise.race([
      stderrDone,
      new Promise<void>((resolve) => {
        timer = setTimeout(resolve, 100)
        if (typeof timer === "object" && timer !== null && "unref" in timer && typeof timer.unref === "function") {
          timer.unref()
        }
      }),
    ])
    if (timer !== undefined) {
      clearTimeout(timer)
    }
    return stderrTail.trim()
  }

  const notifyDisconnect = () => {
    alive = false
    terminals.releaseAll()
    if (!closing && !disconnected) {
      disconnected = true
      input.onDisconnect?.()
    }
  }

  const enqueueUpdate = (queueKey: string, sessionId: string, update: unknown): Promise<void> => {
    const previous = updateQueues.get(queueKey) ?? Promise.resolve()
    const next = previous
      .then(() => Promise.resolve().then(() => input.onSessionUpdate(sessionId, update)))
      .catch(() => {})
      .finally(() => {
        if (updateQueues.get(queueKey) === next) {
          updateQueues.delete(queueKey)
        }
      })
    updateQueues.set(queueKey, next)
    return next
  }

  const app = client({
    name: "opencode-acp-provider",
  })

  registerClientHandlers({
    app,
    resolveCwd: input.resolveCwd,
    onPermissionRequest: input.onPermissionRequest,
    ...(input.onAuthorizeOperation ? { onAuthorizeOperation: input.onAuthorizeOperation } : {}),
    terminals,
    baseEnv,
    stripEnv: input.server.stripEnv,
    serverEnv: input.server.env,
    allowOutsideCwd: input.server.allowOutsideCwd,
    capabilities: input.server.capabilities,
  })

  app.onNotification("session/update", async (ctx) => {
    const envelope = decodeSessionUpdateEnvelope(ctx.params)
    if (envelope._tag === "None") return
    const queueKey = input.resolveQueueKey
      ? input.resolveQueueKey(envelope.value.sessionId, envelope.value.update)
      : envelope.value.sessionId
    await enqueueUpdate(queueKey, envelope.value.sessionId, envelope.value.update)
  })

  const close = (): Promise<void> => {
    if (closePromise) return closePromise
    closing = true
    alive = false
    closePromise = (async () => {
      terminals.releaseAll()
      if (connection) {
        await connection.close().catch(() => {})
      }
      if (proc) {
        await terminateProcess(proc)
      }
    })()
    return closePromise
  }

  const onAbort = () => {
    void close()
  }
  input.signal?.addEventListener("abort", onAbort, { once: true })

  try {
    if (input.signal?.aborted) {
      throw new Error("ACP connection aborted")
    }
    if (input.connectClient) {
      connection = await input.connectClient(app)
    } else {
      const cwd = input.server.cwd ?? input.defaultCwd
      const env = buildChildEnv({
        baseEnv,
        stripEnv: input.server.stripEnv,
        overrideEnv: input.server.env,
      })
      proc = Bun.spawn([input.server.command, ...input.server.args], {
        cwd,
        env,
        stdin: "pipe",
        stdout: "pipe",
        stderr: "pipe",
        detached: process.platform !== "win32",
      })
      stderrDone = collectStderrTail(proc.stderr, (tail) => {
        stderrTail = tail
      })
      void proc.exited.then(() => {
        notifyDisconnect()
      })
      const stream = createSubprocessStream(proc)
      connection = await connectAppWithStream(app, stream)
    }

    void connection.closed
      .catch(() => {})
      .finally(() => {
        notifyDisconnect()
      })

    const rawInit = await connection.context.request("initialize", {
      protocolVersion: PROTOCOL_VERSION,
      clientCapabilities: {
        ...(input.server.capabilities.fs ? { fs: { readTextFile: true, writeTextFile: true } } : {}),
        terminal: input.server.capabilities.terminal,
        subagents: {},
      },
      clientInfo: {
        name: "opencode-acp-provider",
        version: "0.1.0",
      },
    })

    const init = decodeInitializeResponse(rawInit)
    input.signal?.removeEventListener("abort", onAbort)
    const agentCapabilities: AgentCapabilities = {
      loadSession: init.agentCapabilities?.loadSession ?? false,
      promptCapabilities: {
        image: init.agentCapabilities?.promptCapabilities?.image ?? false,
        audio: init.agentCapabilities?.promptCapabilities?.audio ?? false,
        embeddedContext: init.agentCapabilities?.promptCapabilities?.embeddedContext ?? false,
      },
    }

    return {
      context: connection.context,
      agentCapabilities,
      authMethods: init.authMethods ?? [],
      isAlive: () => alive && (!proc || !hasProcessExited(proc)),
      drainStderrTail,
      drainUpdates: async (sessionId: string) => {
        const queueKey = input.resolveQueueKey ? input.resolveQueueKey(sessionId, undefined) : sessionId
        await (updateQueues.get(queueKey) ?? Promise.resolve())
      },
      releaseSessionTerminals: (sessionId: string) => {
        terminals.releaseForSession(sessionId)
      },
      close,
    }
  } catch (error) {
    input.signal?.removeEventListener("abort", onAbort)
    await close()
    const detail = await drainStderrTail()
    if (detail.length > 0 && error instanceof Error) {
      throw new Error(`${error.message}\nACP agent stderr:\n${detail}`, { cause: error })
    }
    throw error
  }
}
