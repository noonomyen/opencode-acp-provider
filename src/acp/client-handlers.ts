import { RequestError, type ClientApp } from "@agentclientprotocol/sdk"
import { Schema } from "effect"
import { existsSync, lstatSync, readlinkSync, realpathSync } from "node:fs"
import { mkdir } from "node:fs/promises"
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path"

export type PermissionOptionItem = {
  readonly optionId: string
  readonly kind: string
  readonly name: string
}

export type PermissionRequestInput = {
  readonly sessionId: string
  readonly toolCall: {
    readonly toolCallId?: string
    readonly title?: string
    readonly kind?: string
    readonly locations?: ReadonlyArray<{ readonly path: string; readonly line?: number | null }>
    readonly rawInput?: unknown
  }
  readonly options: readonly PermissionOptionItem[]
}

export type PermissionOutcome =
  | { readonly outcome: { readonly outcome: "selected"; readonly optionId: string } }
  | { readonly outcome: { readonly outcome: "cancelled" } }

export type PermissionDecision = "allow" | "reject" | "cancelled"

export type PermissionHandler = (request: PermissionRequestInput, signal?: AbortSignal) => Promise<PermissionDecision>

export type OperationAuthorizeHandler = (input: {
  readonly sessionId: string
  readonly action: "read" | "edit" | "bash"
  readonly resources: readonly string[]
  readonly title: string
  readonly rawInput?: unknown
  readonly signal?: AbortSignal
}) => Promise<void>

const DEFAULT_OUTPUT_BYTE_LIMIT = 1_048_576
const MAX_READ_TEXT_BYTES = 16 * 1024 * 1024

const ReadTextFileParamsSchema = Schema.Struct({
  sessionId: Schema.String,
  path: Schema.String,
  line: Schema.optional(Schema.NullOr(Schema.Number)),
  limit: Schema.optional(Schema.NullOr(Schema.Number)),
})

const WriteTextFileParamsSchema = Schema.Struct({
  sessionId: Schema.String,
  path: Schema.String,
  content: Schema.String,
})

const EnvEntrySchema = Schema.Struct({
  name: Schema.String,
  value: Schema.String,
})

const TerminalCreateParamsSchema = Schema.Struct({
  sessionId: Schema.String,
  command: Schema.String,
  args: Schema.optional(Schema.NullOr(Schema.Array(Schema.String))),
  cwd: Schema.optional(Schema.NullOr(Schema.String)),
  env: Schema.optional(Schema.Array(EnvEntrySchema)),
  outputByteLimit: Schema.optional(Schema.NullOr(Schema.Number)),
})

const TerminalIdParamsSchema = Schema.Struct({
  sessionId: Schema.String,
  terminalId: Schema.String,
})

const PermissionOptionSchema = Schema.Struct({
  optionId: Schema.String,
  kind: Schema.String,
  name: Schema.String,
})

const PermissionLocationSchema = Schema.Struct({
  path: Schema.String,
  line: Schema.optional(Schema.NullOr(Schema.Number)),
})

const PermissionToolCallSchema = Schema.Struct({
  toolCallId: Schema.optional(Schema.String),
  title: Schema.optional(Schema.NullOr(Schema.String)),
  kind: Schema.optional(Schema.NullOr(Schema.String)),
  locations: Schema.optional(Schema.NullOr(Schema.Array(PermissionLocationSchema))),
  rawInput: Schema.optional(Schema.Unknown),
})

const RequestPermissionParamsSchema = Schema.Struct({
  sessionId: Schema.String,
  toolCall: PermissionToolCallSchema,
  options: Schema.Array(PermissionOptionSchema),
})

const decodeReadTextFile = Schema.decodeUnknownSync(ReadTextFileParamsSchema)
const decodeWriteTextFile = Schema.decodeUnknownSync(WriteTextFileParamsSchema)
const decodeTerminalCreate = Schema.decodeUnknownSync(TerminalCreateParamsSchema)
const decodeTerminalId = Schema.decodeUnknownSync(TerminalIdParamsSchema)
const decodeRequestPermission = Schema.decodeUnknownSync(RequestPermissionParamsSchema)

export function buildChildEnv(input: {
  readonly baseEnv: Readonly<Record<string, string | undefined>>
  readonly stripEnv: readonly string[]
  readonly overrideEnv?: Readonly<Record<string, string>>
}): Record<string, string> {
  const stripSet = new Set(input.stripEnv)
  const next: Record<string, string> = {}

  for (const [key, value] of Object.entries(input.baseEnv)) {
    if (value !== undefined && !stripSet.has(key)) {
      next[key] = value
    }
  }

  if (input.overrideEnv) {
    for (const [key, value] of Object.entries(input.overrideEnv)) {
      next[key] = value
    }
  }

  return next
}

function isInsideRoot(root: string, candidate: string): boolean {
  const rel = relative(root, candidate)
  return rel !== ".." && !rel.startsWith(`..${sep}`) && !isAbsolute(rel)
}

const MAX_SYMLINK_DEPTH = 40

function lstatSafe(target: string): ReturnType<typeof lstatSync> | undefined {
  try {
    return lstatSync(target)
  } catch {
    return undefined
  }
}

function resolveRealWithMissingTail(target: string, depth = 0): string {
  if (depth > MAX_SYMLINK_DEPTH) {
    throw new RequestError(-32602, `Path "${target}" exceeded symlink resolution depth`)
  }
  const missing: string[] = []
  let cursor = target
  let stat = lstatSafe(cursor)

  while (!stat) {
    const parent = dirname(cursor)
    if (parent === cursor) break
    missing.unshift(cursor.slice(parent.length + (parent.endsWith(sep) ? 0 : 1)))
    cursor = parent
    stat = lstatSafe(cursor)
  }

  let realBase = cursor
  if (stat) {
    if (stat.isSymbolicLink() && !existsSync(cursor)) {
      const linkTarget = readlinkSync(cursor)
      const parentDir = dirname(cursor)
      const realParentDir = existsSync(parentDir) ? realpathSync(parentDir) : parentDir
      const resolvedTarget = resolve(realParentDir, linkTarget)
      realBase = resolveRealWithMissingTail(resolvedTarget, depth + 1)
    } else {
      realBase = existsSync(cursor) ? realpathSync(cursor) : cursor
    }
  }

  return missing.length === 0 ? realBase : join(realBase, ...missing)
}

export function resolveContainedPath(input: {
  readonly rootCwd: string
  readonly requestedPath: string
  readonly allowOutsideCwd: boolean
}): string {
  const normalizedRoot = resolve(input.rootCwd)
  const resolved = isAbsolute(input.requestedPath)
    ? resolve(input.requestedPath)
    : resolve(normalizedRoot, input.requestedPath)

  if (input.allowOutsideCwd) {
    return resolved
  }

  const realRoot = existsSync(normalizedRoot)
    ? realpathSync(normalizedRoot)
    : resolveRealWithMissingTail(normalizedRoot)
  const realCandidate = resolveRealWithMissingTail(resolved)
  if (!isInsideRoot(realRoot, realCandidate)) {
    throw new RequestError(-32602, `Path "${input.requestedPath}" escapes workspace root "${realRoot}"`)
  }

  return resolved
}

async function readContainedTextFile(input: {
  readonly filePath: string
  readonly line?: number | null
  readonly limit?: number | null
}): Promise<string> {
  const file = Bun.file(input.filePath)
  if (input.line == null && input.limit == null) {
    if (file.size > MAX_READ_TEXT_BYTES) {
      throw new RequestError(-32602, `File "${input.filePath}" exceeds ${MAX_READ_TEXT_BYTES} byte read limit`)
    }
    return file.text()
  }

  const start = Math.max(0, Math.floor(input.line ?? 1) - 1)
  const end = input.limit != null ? start + Math.max(0, Math.floor(input.limit)) : undefined
  if (end !== undefined && end <= start) {
    return ""
  }

  const reader = file.stream().getReader()
  const decoder = new TextDecoder("utf-8", { fatal: false })
  const selected: string[] = []
  let outputBytes = 0
  let lineIndex = 0
  let currentLine = ""
  let stoppedEarly = false

  const pushSegment = (text: string) => {
    let cursor = 0
    while (cursor < text.length) {
      const nl = text.indexOf("\n", cursor)
      if (nl < 0) {
        if (lineIndex >= start && (end === undefined || lineIndex < end)) {
          currentLine += text.slice(cursor)
          if (outputBytes + currentLine.length > MAX_READ_TEXT_BYTES) {
            throw new RequestError(
              -32602,
              `Requested slice of "${input.filePath}" exceeds ${MAX_READ_TEXT_BYTES} bytes`,
            )
          }
        }
        break
      }
      const tail =
        lineIndex >= start && (end === undefined || lineIndex < end) ? currentLine + text.slice(cursor, nl) : ""
      currentLine = ""
      if (lineIndex >= start && (end === undefined || lineIndex < end)) {
        outputBytes += tail.length + 1
        if (outputBytes > MAX_READ_TEXT_BYTES) {
          throw new RequestError(-32602, `Requested slice of "${input.filePath}" exceeds ${MAX_READ_TEXT_BYTES} bytes`)
        }
        selected.push(tail)
      }
      lineIndex++
      cursor = nl + 1
      if (end !== undefined && lineIndex >= end) {
        stoppedEarly = true
        return
      }
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      if (!value) continue
      pushSegment(decoder.decode(value, { stream: true }))
      if (stoppedEarly) {
        await reader.cancel().catch(() => {})
        break
      }
    }
    if (!stoppedEarly) {
      const rest = decoder.decode()
      if (rest.length > 0) {
        pushSegment(rest)
      }
      if (!stoppedEarly && lineIndex >= start && (end === undefined || lineIndex < end)) {
        outputBytes += currentLine.length
        if (outputBytes > MAX_READ_TEXT_BYTES) {
          throw new RequestError(-32602, `Requested slice of "${input.filePath}" exceeds ${MAX_READ_TEXT_BYTES} bytes`)
        }
        selected.push(currentLine)
      }
    }
    return selected.join("\n")
  } catch (error) {
    await reader.cancel().catch(() => {})
    throw error
  } finally {
    reader.releaseLock()
  }
}

export function sliceTextLines(input: {
  readonly content: string
  readonly line?: number | null
  readonly limit?: number | null
}): string {
  if (input.line == null && input.limit == null) {
    return input.content
  }
  const lines = input.content.split("\n")
  const start = Math.max(0, Math.floor(input.line ?? 1) - 1)
  const end = input.limit != null ? start + Math.max(0, Math.floor(input.limit)) : undefined
  return lines.slice(start, end).join("\n")
}

export function selectPermissionOutcome(
  options: readonly PermissionOptionItem[],
  decision: PermissionDecision,
): PermissionOutcome {
  if (decision === "cancelled") {
    return { outcome: { outcome: "cancelled" } }
  }
  const preferredKinds = decision === "allow" ? ["allow_once", "allow_always"] : ["reject_once", "reject_always"]

  for (const kind of preferredKinds) {
    const match = options.find((opt) => opt.kind === kind)
    if (match) {
      return { outcome: { outcome: "selected", optionId: match.optionId } }
    }
  }

  const prefix = decision === "allow" ? "allow" : "reject"
  const fallback = options.find((opt) => opt.kind.startsWith(prefix))
  if (fallback) {
    return { outcome: { outcome: "selected", optionId: fallback.optionId } }
  }

  return { outcome: { outcome: "cancelled" } }
}

type TerminalExitStatus = {
  readonly exitCode: number | null
  readonly signal: string | null
}

type TerminalEntry = {
  readonly id: string
  readonly sessionId: string | undefined
  readonly proc: ReturnType<typeof Bun.spawn>
  readonly outputByteLimit: number
  chunks: Uint8Array[]
  totalBytes: number
  truncated: boolean
  exitStatus: TerminalExitStatus | undefined
  released: boolean
  readers: ReadableStreamDefaultReader<Uint8Array>[]
  done: Promise<TerminalExitStatus>
}

const SHELL_META_PATTERN = /[\s|&;<>()$`\\'"*?[\]{}]/

export function hasProcessExited(proc: ReturnType<typeof Bun.spawn>): boolean {
  return proc.exitCode !== null || proc.signalCode != null
}

export function killProcessTree(proc: ReturnType<typeof Bun.spawn>, signal: "SIGTERM" | "SIGKILL"): void {
  if (hasProcessExited(proc)) return
  if (process.platform !== "win32" && typeof proc.pid === "number" && proc.pid > 0) {
    try {
      process.kill(-proc.pid, signal)
      return
    } catch {}
  }
  try {
    proc.kill(signal)
  } catch {}
}

function buildSpawnCommand(command: string, args: readonly string[] | null | undefined): [string, ...string[]] {
  if (args !== undefined && args !== null && args.length > 0) {
    return [command, ...args]
  }
  if (SHELL_META_PATTERN.test(command)) {
    return ["sh", "-c", command]
  }
  return [command]
}

function appendBoundedChunk(entry: TerminalEntry, chunk: Uint8Array): void {
  if (chunk.byteLength === 0 || entry.outputByteLimit <= 0) {
    if (chunk.byteLength > 0 && entry.outputByteLimit <= 0) {
      entry.truncated = true
    }
    return
  }

  entry.chunks.push(chunk)
  entry.totalBytes += chunk.byteLength

  if (entry.totalBytes <= entry.outputByteLimit) {
    return
  }

  entry.truncated = true
  let excess = entry.totalBytes - entry.outputByteLimit
  while (excess > 0 && entry.chunks.length > 0) {
    const head = entry.chunks[0]
    if (!head) break
    if (head.byteLength <= excess) {
      entry.chunks.shift()
      entry.totalBytes -= head.byteLength
      excess -= head.byteLength
    } else {
      entry.chunks[0] = head.subarray(excess)
      entry.totalBytes -= excess
      excess = 0
    }
  }

  while (entry.chunks.length > 0) {
    const head = entry.chunks[0]
    if (!head || head.byteLength === 0) {
      entry.chunks.shift()
      continue
    }
    let start = 0
    while (start < head.byteLength && ((head[start] ?? 0) & 0xc0) === 0x80) {
      start++
    }
    if (start === head.byteLength) {
      entry.chunks.shift()
      entry.totalBytes -= head.byteLength
    } else {
      if (start > 0) {
        entry.chunks[0] = head.subarray(start)
        entry.totalBytes -= start
      }
      break
    }
  }
}

function decodeChunks(chunks: readonly Uint8Array[], totalBytes: number): string {
  if (totalBytes === 0) return ""
  const merged = new Uint8Array(totalBytes)
  let offset = 0
  for (const chunk of chunks) {
    merged.set(chunk, offset)
    offset += chunk.byteLength
  }
  return new TextDecoder("utf-8", { fatal: false }).decode(merged)
}

async function pumpReadable(
  stream: ReadableStream<Uint8Array> | number | undefined,
  entry: TerminalEntry,
): Promise<void> {
  if (!stream || typeof stream === "number") return
  const reader = stream.getReader()
  entry.readers.push(reader)
  try {
    while (!entry.released) {
      const { value, done } = await reader.read()
      if (done) break
      if (value) appendBoundedChunk(entry, value)
    }
  } catch {
  } finally {
    const idx = entry.readers.indexOf(reader)
    if (idx >= 0) {
      entry.readers.splice(idx, 1)
    }
    reader.releaseLock()
  }
}

export class TerminalRegistry {
  private readonly entries = new Map<string, TerminalEntry>()

  create(input: {
    readonly sessionId?: string
    readonly command: string
    readonly args?: readonly string[] | null
    readonly cwd: string
    readonly env: Record<string, string>
    readonly outputByteLimit?: number | null
  }): string {
    const id = `term_${crypto.randomUUID()}`
    const cmd = buildSpawnCommand(input.command, input.args)
    const proc = Bun.spawn(cmd, {
      cwd: input.cwd,
      env: input.env,
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
      detached: process.platform !== "win32",
    })

    const limit =
      input.outputByteLimit != null && Number.isFinite(input.outputByteLimit) && input.outputByteLimit >= 0
        ? Math.floor(input.outputByteLimit)
        : DEFAULT_OUTPUT_BYTE_LIMIT

    const entry: TerminalEntry = {
      id,
      sessionId: input.sessionId,
      proc,
      outputByteLimit: limit,
      chunks: [],
      totalBytes: 0,
      truncated: false,
      exitStatus: undefined,
      released: false,
      readers: [],
      done: Promise.resolve({ exitCode: null, signal: null }),
    }

    const stdoutDone = pumpReadable(proc.stdout, entry)
    const stderrDone = pumpReadable(proc.stderr, entry)

    entry.done = Promise.all([proc.exited, stdoutDone, stderrDone]).then(([exitCode]) => {
      const rawSignal = proc.signalCode
      const status: TerminalExitStatus = {
        exitCode: typeof exitCode === "number" ? exitCode : null,
        signal: rawSignal == null ? null : String(rawSignal),
      }
      entry.exitStatus = status
      return status
    })

    this.entries.set(id, entry)
    void entry.done.catch(() => {})
    return id
  }

  output(
    terminalId: string,
    sessionId?: string,
  ): {
    readonly output: string
    readonly truncated: boolean
    readonly exitStatus?: TerminalExitStatus
  } {
    const entry = this.require(terminalId, sessionId)
    return {
      output: decodeChunks(entry.chunks, entry.totalBytes),
      truncated: entry.truncated,
      ...(entry.exitStatus ? { exitStatus: entry.exitStatus } : {}),
    }
  }

  async waitForExit(terminalId: string, sessionId?: string): Promise<TerminalExitStatus> {
    const entry = this.require(terminalId, sessionId)
    return entry.done
  }

  kill(terminalId: string, sessionId?: string): void {
    const entry = this.require(terminalId, sessionId)
    if (entry.exitStatus === undefined) {
      killProcessTree(entry.proc, "SIGTERM")
    }
  }

  release(terminalId: string, sessionId?: string): void {
    const entry = sessionId !== undefined ? this.require(terminalId, sessionId) : this.entries.get(terminalId)
    if (!entry) return
    entry.released = true
    this.entries.delete(terminalId)
    for (const reader of [...entry.readers]) {
      void reader.cancel().catch(() => {})
    }
    if (entry.exitStatus === undefined) {
      killProcessTree(entry.proc, "SIGKILL")
    }
  }

  releaseForSession(sessionId: string): void {
    for (const [id, entry] of [...this.entries.entries()]) {
      if (entry.sessionId === sessionId) {
        this.release(id)
      }
    }
  }

  releaseAll(): void {
    for (const id of [...this.entries.keys()]) {
      this.release(id)
    }
  }

  private require(terminalId: string, sessionId?: string): TerminalEntry {
    const entry = this.entries.get(terminalId)
    if (!entry || (sessionId !== undefined && entry.sessionId !== undefined && entry.sessionId !== sessionId)) {
      throw RequestError.invalidParams(undefined, `Unknown or released terminal "${terminalId}"`)
    }
    return entry
  }
}

export function registerClientHandlers(input: {
  readonly app: ClientApp
  readonly resolveCwd: (acpSessionId: string) => string
  readonly onPermissionRequest: PermissionHandler
  readonly onAuthorizeOperation?: OperationAuthorizeHandler
  readonly terminals: TerminalRegistry
  readonly baseEnv: Readonly<Record<string, string | undefined>>
  readonly stripEnv: readonly string[]
  readonly serverEnv: Readonly<Record<string, string>>
  readonly allowOutsideCwd: boolean
  readonly capabilities: { readonly fs: boolean; readonly terminal: boolean }
}): void {
  input.app.onRequest("session/request_permission", async (ctx) => {
    const params = decodeRequestPermission(ctx.params)
    if (ctx.signal?.aborted) {
      return { outcome: { outcome: "cancelled" } }
    }

    let onAbort: (() => void) | undefined
    const abortOutcome = new Promise<PermissionDecision>((resolve) => {
      if (!ctx.signal) return
      onAbort = () => resolve("cancelled")
      ctx.signal.addEventListener("abort", onAbort, { once: true })
    })

    try {
      const decisionPromise = input
        .onPermissionRequest(
          {
            sessionId: params.sessionId,
            toolCall: {
              ...(params.toolCall.toolCallId !== undefined ? { toolCallId: params.toolCall.toolCallId } : {}),
              ...(params.toolCall.title != null ? { title: params.toolCall.title } : {}),
              ...(params.toolCall.kind != null ? { kind: params.toolCall.kind } : {}),
              ...(params.toolCall.locations != null ? { locations: params.toolCall.locations } : {}),
              ...(params.toolCall.rawInput !== undefined ? { rawInput: params.toolCall.rawInput } : {}),
            },
            options: params.options,
          },
          ctx.signal,
        )
        .catch((): PermissionDecision => "reject")

      const decision = await Promise.race([decisionPromise, abortOutcome])
      return selectPermissionOutcome(params.options, decision)
    } finally {
      if (onAbort && ctx.signal) {
        ctx.signal.removeEventListener("abort", onAbort)
      }
    }
  })

  if (input.capabilities.fs) {
    input.app.onRequest("fs/read_text_file", async (ctx) => {
      const params = decodeReadTextFile(ctx.params)
      const rootCwd = input.resolveCwd(params.sessionId)
      const filePath = resolveContainedPath({
        rootCwd,
        requestedPath: params.path,
        allowOutsideCwd: input.allowOutsideCwd,
      })
      if (input.onAuthorizeOperation) {
        await input.onAuthorizeOperation({
          sessionId: params.sessionId,
          action: "read",
          resources: [filePath],
          title: `Read ${params.path}`,
          rawInput: { path: params.path },
          ...(ctx.signal ? { signal: ctx.signal } : {}),
        })
      }
      return {
        content: await readContainedTextFile({
          filePath,
          line: params.line,
          limit: params.limit,
        }),
      }
    })

    input.app.onRequest("fs/write_text_file", async (ctx) => {
      const params = decodeWriteTextFile(ctx.params)
      const rootCwd = input.resolveCwd(params.sessionId)
      const filePath = resolveContainedPath({
        rootCwd,
        requestedPath: params.path,
        allowOutsideCwd: input.allowOutsideCwd,
      })
      if (input.onAuthorizeOperation) {
        await input.onAuthorizeOperation({
          sessionId: params.sessionId,
          action: "edit",
          resources: [filePath],
          title: `Write ${params.path}`,
          rawInput: { path: params.path },
          ...(ctx.signal ? { signal: ctx.signal } : {}),
        })
      }
      await mkdir(dirname(filePath), { recursive: true })
      await Bun.write(filePath, params.content)
      return {}
    })
  }

  if (input.capabilities.terminal) {
    input.app.onRequest("terminal/create", async (ctx) => {
      const params = decodeTerminalCreate(ctx.params)
      const rootCwd = input.resolveCwd(params.sessionId)
      const cwd =
        params.cwd != null
          ? resolveContainedPath({
              rootCwd,
              requestedPath: params.cwd,
              allowOutsideCwd: input.allowOutsideCwd,
            })
          : rootCwd

      if (input.onAuthorizeOperation) {
        const commandText =
          params.args && params.args.length > 0 ? `${params.command} ${params.args.join(" ")}` : params.command
        await input.onAuthorizeOperation({
          sessionId: params.sessionId,
          action: "bash",
          resources: [commandText],
          title: `Execute ${params.command}`,
          rawInput: { command: params.command, ...(params.args ? { args: params.args } : {}), cwd },
          ...(ctx.signal ? { signal: ctx.signal } : {}),
        })
      }

      const extraEnv: Record<string, string> = { ...input.serverEnv }
      for (const entry of params.env ?? []) {
        extraEnv[entry.name] = entry.value
      }

      const terminalId = input.terminals.create({
        sessionId: params.sessionId,
        command: params.command,
        args: params.args,
        cwd,
        env: buildChildEnv({
          baseEnv: input.baseEnv,
          stripEnv: input.stripEnv,
          overrideEnv: extraEnv,
        }),
        outputByteLimit: params.outputByteLimit,
      })
      return { terminalId }
    })

    input.app.onRequest("terminal/output", async (ctx) => {
      const params = decodeTerminalId(ctx.params)
      return input.terminals.output(params.terminalId, params.sessionId)
    })

    input.app.onRequest("terminal/wait_for_exit", async (ctx) => {
      const params = decodeTerminalId(ctx.params)
      return input.terminals.waitForExit(params.terminalId, params.sessionId)
    })

    input.app.onRequest("terminal/kill", async (ctx) => {
      const params = decodeTerminalId(ctx.params)
      input.terminals.kill(params.terminalId, params.sessionId)
      return {}
    })

    input.app.onRequest("terminal/release", async (ctx) => {
      const params = decodeTerminalId(ctx.params)
      input.terminals.release(params.terminalId, params.sessionId)
      return {}
    })
  }
}
