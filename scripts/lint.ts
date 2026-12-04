import { readdirSync, readFileSync, statSync } from "node:fs"
import { join, relative } from "node:path"

type Finding = {
  readonly file: string
  readonly line: number
  readonly rule: string
  readonly text: string
}

const ROOT = process.cwd()
const CODE_DIRS = ["src", "test", "scripts"]
const TEXT_FILES = ["README.md", "package.json", "tsconfig.json", "tsconfig.build.json", "biome.json"]
const SUPPRESSION_PATTERN = new RegExp(`@${"ts-"}|${"eslint-"}disable|${"biome-"}ignore`)

function collectTsFiles(dir: string): string[] {
  const results: string[] = []
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) {
      results.push(...collectTsFiles(full))
    } else if (entry.endsWith(".ts") || entry.endsWith(".tsx")) {
      results.push(full)
    }
  }
  return results.sort()
}

function stripStringLiterals(line: string): string {
  return line
    .replace(/"(?:\\.|[^"\\])*"/g, '""')
    .replace(/'(?:\\.|[^'\\])*'/g, "''")
    .replace(/`(?:\\.|[^`\\])*`/g, "``")
}

function checkTextFile(filePath: string, findings: Finding[]): void {
  const rel = relative(ROOT, filePath)
  const lines = readFileSync(filePath, "utf8").split("\n")
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i] ?? ""
    if (/[\u2014\u2013]/.test(line)) {
      findings.push({ file: rel, line: i + 1, rule: "no-em-or-en-dash", text: line.trim() })
    }
  }
}

function checkTsFile(filePath: string, findings: Finding[]): void {
  checkTextFile(filePath, findings)
  const rel = relative(ROOT, filePath)
  const lines = readFileSync(filePath, "utf8").split("\n")

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i] ?? ""
    const trimmed = raw.trim()
    const codeOnly = stripStringLiterals(raw)

    if (
      /^\s*\/\//.test(raw) ||
      /^\s*\/\*/.test(raw) ||
      /^\s*\*/.test(raw) ||
      /(^|\s)\/\//.test(codeOnly) ||
      /\/\*/.test(codeOnly)
    ) {
      findings.push({ file: rel, line: i + 1, rule: "no-comments", text: trimmed })
    }
    if (SUPPRESSION_PATTERN.test(raw)) {
      findings.push({ file: rel, line: i + 1, rule: "no-lint-suppression", text: trimmed })
    }
  }
}

const findings: Finding[] = []

for (const dir of CODE_DIRS) {
  for (const file of collectTsFiles(join(ROOT, dir))) {
    checkTsFile(file, findings)
  }
}

for (const name of TEXT_FILES) {
  checkTextFile(join(ROOT, name), findings)
}

if (findings.length > 0) {
  for (const item of findings) {
    process.stderr.write(`${item.file}:${item.line} [${item.rule}] ${item.text}\n`)
  }
  process.exit(1)
}
