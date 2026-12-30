# Pi + Slowave

Integration for the [Pi coding agent](https://pi.dev). It needs Pi **0.99.0 or newer**, the first release with built-in MCP support.

## Setup

```bash
slowave setup --client pi
```

`slowave setup` also configures Pi among all detected clients. Use `--dry-run` to preview changes. Setup starts the shared Slowave services unless `--no-worker` is specified.

Pi is detected when `~/.pi/agent/` exists, or when the `pi` command on PATH belongs to the npm package `@earendil-works/pi-coding-agent`. Install Pi and sign in to a model provider separately, following [Pi's quickstart](https://pi.dev/docs/latest/quickstart).

| What | Global path |
|---|---|
| MCP server | `~/.pi/agent/mcp.json` → `mcpServers.slowave` |
| Lifecycle instructions | `~/.pi/agent/AGENTS.md` |

On Windows, `~/.pi/agent` means `%USERPROFILE%\.pi\agent`. If you set `PI_CODING_AGENT_DIR`, it replaces this directory for both files. Use the same value for setup, doctor, uninstall and Pi itself. Slowave cannot see a directory passed only through Pi's `--agent-dir` option.

Restart Pi, or run `/reload` in an open session, after setup.

## Tool exposure

By default, Pi reaches MCP tools through its `codemode` tool and does not show them to the model. Setup therefore writes `"exposure": "direct"`, so the model sees all five Slowave tools:

```json
{
  "mcpServers": {
    "slowave": {
      "url": "http://127.0.0.1:8766/mcp",
      "exposure": "direct"
    }
  }
}
```

The port is assigned per user; `slowave serve status` prints the actual endpoint. Setup keeps other options on the entry, including an `exposure` you chose yourself. `slowave doctor` warns when the exposure or a disabled server prevents the lifecycle from working.

## Instruction files

Pi loads only the first file it finds among `AGENTS.override.md`, `AGENTS.md` and `CLAUDE.md` in its agent directory. If you have a `CLAUDE.md` there and no `AGENTS.md`, setup adds the lifecycle block to `CLAUDE.md` so your own instructions stay active. An `AGENTS.override.md` hides the block; `slowave doctor` reports it.

## Verify

```bash
pi mcp list
slowave doctor
```

`pi mcp list` should show `slowave: connected, 5 tools (direct, global)`.

Start Pi in a project, ask it to remember a project fact, then open a new session in the same project and ask for that fact. The lifecycle should activate memory, save useful claims, assess retrievals and commit before answering. Small local models may follow the lifecycle less reliably.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Pi is not detected | Run `pi` once so it creates `~/.pi/agent/`, and check `PI_CODING_AGENT_DIR` |
| No MCP commands in Pi | Update Pi to 0.99.0 or newer; check for `--no-mcp` or a disabled built-in `mcp` extension in `pi config` |
| Tools connected but never used | Check that `pi mcp list` says `direct`, and that no `AGENTS.override.md` or `--no-context-files` hides the instructions |
| Works in one project but not another | Look for a `slowave` entry in that project's `.pi/mcp.json`; it overrides the global one |

## Removal

Run `slowave uninstall` to remove the integration while keeping memories, or `slowave purge` to remove Slowave data too. Both remove the lifecycle block from `AGENTS.md` and `CLAUDE.md` in the agent directory, whichever is active. Other MCP servers and instructions are preserved. See the [installation guide](../../docs/install.md), [Pi's MCP documentation](https://pi.dev/docs/latest/mcp) and [Pi's configuration documentation](https://pi.dev/docs/latest/configuration).

Live validation: Pi 1.12.0 on macOS with a local model, using an isolated Slowave HTTP daemon. A fact saved in one session was retrieved and used in a fresh session, with complete feedback and a successful commit. Setup, `slowave doctor`, saving and recalling a fact across sessions, and uninstall were also run with Pi 1.12.0 on Linux, macOS and Windows, using a scripted model and no background worker.
