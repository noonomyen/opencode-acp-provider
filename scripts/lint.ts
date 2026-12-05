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

function stripLiteralsForCommentCheck(
  line: string,
  prevState: { readonly inBlockComment: boolean; readonly inTemplate: boolean },
): {
  readonly codeOnly: string
  readonly startsWithLeadingStar: boolean
  readonly inBlockComment: boolean
  readonly inTemplate: boolean
} {
  let codeOnly = ""
  let inSingle = false
  let inDouble = false
  let inTemplate = prevState.inTemplate
  let inRegex = false
  let inRegexClass = false
  let escaped = false
  let block = prevState.inBlockComment
  let leadingStar = false
  let seenNonSpace = false

  for (let i = 0; i < line.length; i++) {
    const ch = line[i] ?? ""
    const next = line[i + 1] ?? ""

    if (block) {
      if (!seenNonSpace && ch !== " " && ch !== "\t") {
        seenNonSpace = true
        if (ch === "*") leadingStar = true
      }
      if (ch === "*" && next === "/") {
        block = false
        codeOnly += "  "
        i++
      }
      continue
    }

    if (!seenNonSpace && ch !== " " && ch !== "\t") {
      seenNonSpace = true
      if (ch === "*") leadingStar = true
    }

    if (escaped) {
      escaped = false
      continue
    }

    if (inSingle) {
      if (ch === "\\") escaped = true
      else if (ch === "'") inSingle = false
      continue
    }

    if (inDouble) {
      if (ch === "\\") escaped = true
      else if (ch === '"') inDouble = false
      continue
    }

    if (inTemplate) {
      if (ch === "\\") escaped = true
      else if (ch === "`") inTemplate = false
      continue
    }

    if (inRegex) {
      if (ch === "\\") escaped = true
      else if (ch === "[") inRegexClass = true
      else if (ch === "]" && inRegexClass) inRegexClass = false
      else if (ch === "/" && !inRegexClass) inRegex = false
      continue
    }

    if (ch === "'") {
      inSingle = true
      codeOnly += "''"
      continue
    }
    if (ch === '"') {
      inDouble = true
      codeOnly += '""'
      continue
    }
    if (ch === "`") {
      inTemplate = true
      codeOnly += "``"
      continue
    }
    if (ch === "/" && next === "/") {
      codeOnly += "//"
      break
    }
    if (ch === "/" && next === "*") {
      block = true
      codeOnly += "/*"
      i++
      continue
    }
    if (ch === "/") {
      const trimmedBefore = codeOnly.trimEnd()
      const last = trimmedBefore[trimmedBefore.length - 1]
      const canStartRegex =
        last === undefined ||
        "(=[,:!&|?{};~+-*%^<>".includes(last) ||
        /\b(?:return|throw|case|in|of|typeof|void|delete|await|yield)$/.test(trimmedBefore)
      if (canStartRegex) {
        inRegex = true
        codeOnly += "REGEX"
        continue
      }
    }

    codeOnly += ch
  }

  return { codeOnly, startsWithLeadingStar: leadingStar, inBlockComment: block, inTemplate }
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
  let scanState = { inBlockComment: false, inTemplate: false }

  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i] ?? ""
    const trimmed = raw.trim()
    const scanned = stripLiteralsForCommentCheck(raw, scanState)
    const wasInBlock = scanState.inBlockComment
    const wasInTemplate = scanState.inTemplate
    scanState = { inBlockComment: scanned.inBlockComment, inTemplate: scanned.inTemplate }

    const isWorkaroundComment = trimmed.startsWith("// WORKAROUND:") && !wasInBlock && !wasInTemplate

    if (
      !isWorkaroundComment &&
      (/(^|\s)\/\//.test(scanned.codeOnly) ||
        /\/\*/.test(scanned.codeOnly) ||
        (wasInBlock && scanned.startsWithLeadingStar))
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
