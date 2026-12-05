import { existsSync } from "node:fs"
import { homedir } from "node:os"
import { join, resolve } from "node:path"

const DOCKER_IMAGE = "oven/bun:1-alpine"
const REPO_ROOT = resolve(import.meta.dir, "..")

function findOpenCodeMuslBinary(): string {
  const fromEnv = process.env.OPENCODE_MUSL_BIN
  if (fromEnv && existsSync(fromEnv)) {
    return fromEnv
  }
  const defaultPath = join(
    homedir(),
    ".cache/.bun/install/global/node_modules/@opencode/cli-linux-x64-musl/bin/opencode",
  )
  if (existsSync(defaultPath)) {
    return defaultPath
  }
  throw new Error(`Could not locate musl opencode binary at "${defaultPath}". Set OPENCODE_MUSL_BIN to override.`)
}

async function runCommand(
  cmd: string[],
): Promise<{ readonly exitCode: number; readonly stdout: string; readonly stderr: string }> {
  const proc = Bun.spawn(cmd, {
    stdout: "pipe",
    stderr: "pipe",
  })
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  return { exitCode, stdout, stderr }
}

async function ensureDockerReady(): Promise<void> {
  const dockerCheck = await runCommand(["docker", "version", "--format", "{{.Server.Version}}"])
  if (dockerCheck.exitCode !== 0) {
    throw new Error(`Docker daemon is not reachable: ${dockerCheck.stderr.trim() || dockerCheck.stdout.trim()}`)
  }

  const imageCheck = await runCommand(["docker", "image", "inspect", DOCKER_IMAGE])
  if (imageCheck.exitCode !== 0) {
    throw new Error(`Required Docker image "${DOCKER_IMAGE}" is missing locally`)
  }
}

async function main(): Promise<void> {
  if (!existsSync(join(REPO_ROOT, "dist/index.js"))) {
    throw new Error("Built dist/index.js not found; run bun run bundle first")
  }

  const opencodeBin = findOpenCodeMuslBinary()
  await ensureDockerReady()

  process.stdout.write(`Running Dockerized opencode acp integration suite using ${DOCKER_IMAGE}\n`)

  const proc = Bun.spawn(
    [
      "docker",
      "run",
      "--rm",
      "--init",
      "--tmpfs",
      "/tmp:rw,exec,size=512m",
      "-e",
      "HOME=/tmp/test-home",
      "-e",
      "ACP_DOCKER_LIVE=1",
      "-e",
      "ACP_REPO_ROOT=/workspace",
      "-v",
      `${REPO_ROOT}:/workspace:ro`,
      "-v",
      `${opencodeBin}:/usr/local/bin/opencode:ro`,
      "-w",
      "/tmp",
      DOCKER_IMAGE,
      "sh",
      "-c",
      "mkdir -p /tmp/test-home && bun test /workspace/test/opencode-acp.docker.ts",
    ],
    {
      stdout: "inherit",
      stderr: "inherit",
    },
  )

  const exitCode = await proc.exited
  if (exitCode !== 0) {
    process.stderr.write(`Docker integration test failed with exit code ${exitCode}\n`)
    process.exit(exitCode)
  }
}

await main()
