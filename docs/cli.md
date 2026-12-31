# Slowave CLI

For the recommended commands and complete workflows, see
[Install, upgrade, run, and remove Slowave](install.md).

The Slowave CLI is for local setup, inspection, maintenance, backups, and
manual experiments. Its JSON output makes it useful in scripts and CI:

```bash
slowave --json status
```

Slowave stores data in a local SQLite database beneath the OS user's native
application-data directory. Set `SLOWAVE_HOME` to move the complete runtime
tree. Legacy `SLOWAVE_DB` selects an exact database file; do not set both.

> [!IMPORTANT]
> The database is plaintext by default. Store it on an encrypted volume or
> protect it with operating-system permissions if its contents are sensitive.

## MCP lifecycle versus CLI workflow

Agents integrated through MCP use the current five-verb lifecycle:
`activate → remember → recall → feedback → commit`. See
[Architecture](architecture.md#the-public-cognitive-cycle) for that contract.

The CLI has older, manual lifecycle commands that use
`activate → remember → recall → reinforce → commit`. In particular,
`slowave reinforce` is a CLI compatibility and experimentation command; it is
**not** an MCP tool and does not replace MCP `feedback`. Do not use CLI
examples below as an agent integration contract.

## Manual lifecycle commands

These commands are helpful when testing a local database or building a
scripted workflow. Prefer an MCP client for normal agent use.

### Activate

Open a task session and retrieve relevant context:

```bash
slowave --json activate \
  --query "fix the session reaper race condition" \
  --scope "project:my-repo" \
  --initial-goal "Fix the session reaper race" \
  --mode strict_scope
```

The response includes a `session_id` and `retrieval_id`. `--query` is
required. Use `--scope` to isolate memory; `--task-type`, `--situation`,
repeatable `--requirement`, `--topic`, and `--entity` flags add retrieval
cues. `--mode` accepts `default`, `strict_scope`, `broad`, or `debug`;
`strict_scope` is the default. `--limit` defaults to 8.

### Remember and recall

```bash
slowave --json remember "SQLite is preferred for small local deployments." \
  --type decision --scope "project:my-repo" --session sess_abc123

slowave --json recall "database choice" \
  --scope "project:my-repo" --top-k 5 --evidence
```

`remember` records a typed durable claim. Its `--session` flag is optional.
`recall` is a semantic lookup; `--scope` is strongly recommended, and
`--evidence` includes raw-event citations. Its default `--top-k` is 20.

### Reinforce and commit

```bash
slowave --json reinforce ctx_abc123 \
  --feedback useful --outcome success --used sch_5 --irrelevant sch_7

slowave --json commit sess_abc123 \
  --outcome success \
  --final-goal "Fix the session reaper race" \
  --outcome-summary "Added the lock and verified concurrent cleanup."
```

`reinforce` records feedback for a CLI `activate` or `recall` retrieval.
It accepts `useful`, `partially_useful`, `irrelevant`, `stale`, `wrong`,
`missing`, and `too_much_context`, plus repeatable `--used`,
`--irrelevant`, `--stale`, and `--wrong` schema references.

`commit` closes the session. Supply an accurate `--outcome`
(`success`, `partial`, `failure`, or `unknown`) and, when available,
`--final-goal`, `--outcome-summary`, `--step`, and `--procedure-json`.

## Lower-level session controls

For raw event ingestion, use `session` and `event` directly:

```bash
SID=$(slowave --json session start --scope "project:my-repo" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')

slowave event --session "$SID" --type user_message \
  --content "I prefer SQLite for MVPs."
slowave session end "$SID"
```

`session end` is a lower-level close operation; use `commit` for the
manual lifecycle above. `context` produces a working-memory brief and may
open an implicit session when given a scope. It also belongs to the legacy CLI
workflow and returns a retrieval ID for `reinforce`.

## Operations and maintenance

| Command | Purpose |
|---|---|
| `slowave status` | Check database, memory health, and local process status. |
| `slowave stats [--scope S] [--verbose] [--graph]` | Inspect storage and graph statistics. |
| `slowave schema [--needs-review]` | List schemas. |
| `slowave show sch_N\|epi_N\|evt_N` | Inspect one schema, episode, or raw event. |
| `slowave dashboard` | Start the local dashboard (default `127.0.0.1:8765`). Use `--no-open` for a headless host. |
| `slowave consolidate` | Run one replay and latent-consolidation pass. |
| `slowave worker --once` | Run one consolidation pass; omit `--once` for the background loop. |
| `slowave dedup-schemas` | Preview exact duplicate schemas; add `--apply` to merge them. |
| `slowave rebuild --force` | Force a rebuild of derived state from raw events. Support/debugging only; normal version upgrades rebuild automatically. |
| `slowave migrate-data [--dry-run] [--yes]` | Explicitly migrate legacy `~/.slowave` runtime data to the native per-user root; preserves the source for rollback. |

Use `slowave dashboard --no-allow-actions` when the dashboard must be
strictly read-only. When enabled, the dashboard offers previewed, permanent
deletion for individual memories and procedures.

## Setup and diagnostics

```bash
slowave setup --client codex
slowave doctor --verbose
slowave status --services
```

`setup` configures detected clients, lifecycle instructions, and daemon/worker/backup
services. It does not install hooks. Choose one client with
`--client claude-code|copilot|codex|cursor|opencode|antigravity|windsurf|cline|pi|claude-desktop|all`.
Use `--dry-run` before changing configuration, or `--no-worker` to skip
daemon, worker, and backup service installation. `doctor` verifies the local environment.
For Copilot CLI installation, verification and usage, see the
[Copilot guide](../integrations/copilot/README.md).

Use `slowave start|stop|restart` for installed daemon, worker, and backup
schedule. `slowave status --services` reports supervisor state and daemon
version; `slowave doctor` diagnoses setup and runtime issues.

`serve start` runs a foreground daemon for advanced use. Legacy `serve stop`
and `serve restart` control only the registered daemon through its supervisor.
`serve status` remains available for daemon-only inspection. The MCP URL uses
the assigned per-user port (8766 upward).

## Backups, removal, and recovery

```bash
slowave backup --keep 14
slowave restore /path/to/runtime/backups/slowave-YYYYMMDD_HHMMSS.db.gz
slowave migrate-data --dry-run
```

`backup` uses SQLite's online backup API and is safe while Slowave services
run. It writes gzip-compressed database snapshots, retaining seven by default.
`restore` stops registered services through their OS supervisor and replaces the
database atomically. Close foreground runtimes and MCP clients first. Services
remain stopped; run `slowave start` after success. The temporary `.bak` snapshot
is removed after a successful restore. Review the target
backup carefully; add `--yes` only in an unattended script.

`migrate-data` explicitly moves an older `~/.slowave` installation to the
native per-user root through a staged SQLite online backup and integrity check.
It refuses a non-empty destination and preserves the legacy tree for rollback.

Slowave and its package manager have separate responsibilities. Slowave removes
the client integrations and local state it owns; the package manager removes the
installed executable and its dependencies. Two Slowave removal commands have
deliberately different scopes:

| Command | What it removes |
|---|---|
| `slowave uninstall [--dry-run]` | Slowave MCP entries, generated lifecycle instructions, and daemon, worker, and backup services. It preserves the runtime root, database archives, setup backups, and the installed package. |
| `slowave purge [--dry-run]` | Everything removed by `uninstall`, plus local data in the runtime root and setup-created `*.bak.*` configuration backups. Database archives in `backups/` are retained. This is destructive and asks for confirmation. With legacy `SLOWAVE_DB`, only known Slowave artifacts are removed from its potentially shared parent directory. |

`slowave cleanup` remains a compatibility alias for `slowave purge`; use
`purge` in new scripts and documentation. To remove the Python application
after either command, use the same installer that installed it, for example
`pipx uninstall slowave`.

## Environment variables

| Variable | Default | Purpose |
|---|---:|---|
| `SLOWAVE_HOME` | Native per-user application-data root | Complete runtime-data root |
| `SLOWAVE_DB` | — | Legacy exact SQLite database override |
| `SLOWAVE_MCP_HTTP_PORT` | `8766` | HTTP MCP daemon port |
| `SLOWAVE_MCP_HOST` | `127.0.0.1` | HTTP MCP bind host |
| `SLOWAVE_DAEMON_PID` | `<runtime-root>/daemon.pid` | Exact daemon PID-file override |
| `SLOWAVE_SESSION_IDLE_TIMEOUT` | `3600` | Idle-session timeout in seconds |
| `SLOWAVE_BACKUP_DIR` | `<runtime-root>/backups` | Exact backup-directory override |
| `SLOWAVE_BACKUP_KEEP` | `7` | Number of backups retained |
| `KMP_DUPLICATE_LIB_OK` | — | Set to `TRUE` on macOS only if FAISS and ONNX otherwise segfault |

Run `slowave <command> --help` for the complete, installed-version reference.
