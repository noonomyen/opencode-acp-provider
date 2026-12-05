# opencode-acp-provider

OpenCode v2 provider plugin that exposes Agent Client Protocol (ACP) CLI agents as OpenCode providers backed by `@agentclientprotocol/sdk` and `LanguageModelV3`.

## Install

Install directly from a Git repository with OpenCode v2:

```sh
opencode plugin add git+https://github.com/noonomyen/opencode-acp-provider.git
```

Or install dependencies locally with Bun and run checks/bundle:

```sh
bun install
bun run typecheck
bun run bundle
```

## Configure OpenCode

Add `opencode-acp-provider` under `plugins` in `opencode.jsonc` (using the installed package name or a `git+https://` / local `file://` path):

```jsonc
{
	"plugins": [
		{
			"package": "git+https://github.com/noonomyen/opencode-acp-provider.git",
			"options": {
				"defaultStripEnv": ["MISTRAL_API_KEY"],
				"servers": {
					"vibe-acp": {
						"command": "vibe-acp",
						"args": [],
						"name": "Mistral Vibe",
						"stripEnv": ["MISTRAL_API_KEY"]
					},
					"agy": {
						"command": "agy",
						"args": ["acp"],
						"name": "Antigravity"
					},
					"codex-acp": {
						"command": "bunx",
						"args": ["-g", "@agentclientprotocol/codex-acp"],
						"name": "Codex ACP"
					}
				}
			}
		}
	]
}
```

Shorthand entries work too:

```jsonc
{
	"servers": {
		"vibe-acp": "vibe-acp",
		"agy": ["agy", "acp"],
		"codex-acp": ["bunx", "-g", "@agentclientprotocol/codex-acp"]
	}
}
```

Each server registers as provider `acp:<server-id>` unless `providerId` is set.

## Vibe Plan and `stripEnv`

`vibe-acp` switches to API-key billing when `MISTRAL_API_KEY` is present in its environment. Add `"MISTRAL_API_KEY"` to `defaultStripEnv` or the server's `stripEnv` array so `vibe-acp` ignores any inherited shell key and uses your Vibe Plan OAuth login.

## Configuration options

| Field | Default | Description |
| --- | --- | --- |
| `defaultStripEnv` | `[]` | Environment variable names removed from every spawned ACP subprocess. |
| `command` | Required | Executable path or binary name. |
| `args` | `[]` | Command arguments passed to the executable. |
| `name` | Server key | Display name in OpenCode provider and integration menus (prefixed with `ACP: `). |
| `providerId` | `acp:<id>` | Custom OpenCode provider ID. |
| `cwd` | Workspace directory (`ctx.location.directory`) | Workspace root for the ACP session and file/terminal containment. |
| `env` | `{}` | Extra environment variables added after `stripEnv` removal. |
| `stripEnv` | `[]` | Server-specific environment variable names removed from `process.env`. |
| `models` | `[{ id: "default", name: "Default" }]` | Fallback models before ACP `configOptions` discovery. Each model object also accepts `contextLimit` (positive integer). |
| `modelConfigOptionId` | Auto (`category === "model"` or `"model"`) | ACP config option ID used for model discovery and switching. |
| `idleTimeoutMs` | `300000` | Idle timeout before closing inactive ACP connections. |
| `capabilities` | `{ fs: true, terminal: true }` | Advertised ACP client `fs/*` and `terminal/*` capabilities. |
| `allowOutsideCwd` | `false` | Permits `fs/*` and `terminal/*` access outside `cwd` when `true`. |
| `forwardSystemPrompt` | `false` | Forwards host system messages on primary turns when `true` (ephemeral turns always forward system messages). |

## Tests

Run offline unit and in-process ACP protocol tests:

```sh
bun test
```

Run the Docker-isolated `opencode acp` integration test:

```sh
bun run test:docker
```
