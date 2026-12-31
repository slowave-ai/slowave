"""slowave setup — one-command post-install wiring.

Automates:
  1. Patching MCP client configs (Claude Code, Claude Desktop, Cline, Cursor, Windsurf)
     to point to the Slowave HTTP MCP daemon at http://127.0.0.1:8766/mcp.
  2. Injecting lifecycle instructions (CLAUDE.md, .clinerules, etc.) into client
     rule files.
  3. Installing the background worker as a user service
     (launchd on macOS, systemd on Linux, Task Scheduler on Windows).
  4. Checking that the daemon responds (run `slowave doctor` for a full report).

All steps are idempotent — re-running is always safe.
The HTTP MCP daemon and background worker are installed as system services and started automatically.
"""

from __future__ import annotations

import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import click

from slowave.cli.output import detect_caps, glyph, style
from slowave.cli.services import (
    DAEMON_HEALTH_TIMEOUT,
    wait_for_daemon_health,
    windows_task_context,
)
from slowave.lifecycle import LIFECYCLE_VERSION
from slowave.mcp.activation_catalog import DEFAULT_MEMORY_PAGE_SIZE

# ---------------------------------------------------------------------------
# Change tracking for summary
# ---------------------------------------------------------------------------


class ChangeType(str, Enum):
    """Types of changes that can be tracked."""

    MCP_CONFIG = "mcp_config"
    LIFECYCLE_BLOCK = "lifecycle_block"
    WORKER_SERVICE = "worker_service"
    MANUAL_STEP = "manual_step"


class ChangeStatus(str, Enum):
    """Status of a change."""

    NEW = "new"
    UPDATE = "update"
    SKIP = "skip"  # Already present, no change needed


@dataclass
class Change:
    """Represents a single change to be applied."""

    change_type: ChangeType
    client: str  # e.g., "claude-code", "claude-desktop", etc.
    status: ChangeStatus
    path: str  # File path or service name
    description: str  # Human-readable description
    details: dict[str, Any] | None = None  # Extra context


class Summary:
    """Collects and formats changes for display."""

    def __init__(self):
        self.changes: list[Change] = []
        self.binaries: dict[str, str] = {}  # name -> path
        self.manual_steps: list[str] = []

    def add_binary(self, name: str, path: str) -> None:
        """Record a binary location."""
        self.binaries[name] = path

    def add_change(self, change: Change) -> None:
        """Add a change to the summary."""
        self.changes.append(change)

    def add_manual_step(self, step: str) -> None:
        """Add a manual step required after setup."""
        self.manual_steps.append(step)

    def has_changes(self) -> bool:
        """Return True if any change has status other than SKIP."""
        return any(c.status != ChangeStatus.SKIP for c in self.changes)

    def _group_changes(self) -> dict[ChangeType, list[Change]]:
        """Group changes by type."""
        grouped: dict[ChangeType, list[Change]] = {}
        for change_type in ChangeType:
            grouped[change_type] = [c for c in self.changes if c.change_type == change_type]
        return grouped

    def format(self) -> str:
        """Format summary as a human-readable string."""
        lines: list[str] = []

        # Header
        lines.append(click.style("\n" + "━" * 70, fg="cyan"))
        lines.append(click.style("SUMMARY: Changes to be applied", bold=True, fg="cyan"))
        lines.append(click.style("━" * 70, fg="cyan"))
        lines.append("")

        # Binaries
        if self.binaries:
            lines.append(click.style(f"Binaries", bold=True))
            for name, path in self.binaries.items():
                lines.append(f"  ✓ {name}: {path}")
            lines.append("")

        # Group by change type
        grouped = self._group_changes()

        # MCP Configs
        if grouped[ChangeType.MCP_CONFIG]:
            configs = grouped[ChangeType.MCP_CONFIG]
            lines.append(
                click.style(
                    f"MCP Configurations ({len(configs)} file{'s' if len(configs) != 1 else ''})",
                    bold=True,
                )
            )
            for change in configs:
                status_label = f"({change.status.value.upper()})"
                lines.append(
                    f"  ✓ {change.client} → {change.path} {click.style(status_label, fg='bright_black')}"
                )
            lines.append("")

        # Lifecycle Blocks
        if grouped[ChangeType.LIFECYCLE_BLOCK]:
            blocks = grouped[ChangeType.LIFECYCLE_BLOCK]
            lines.append(
                click.style(
                    f"Lifecycle Blocks ({len(blocks)} file{'s' if len(blocks) != 1 else ''})",
                    bold=True,
                )
            )
            for change in blocks:
                status_label = f"({change.status.value.upper()})"
                lines.append(
                    f"  ✓ {change.client} → {change.path} {click.style(status_label, fg='bright_black')}"
                )
            lines.append("")

        # Worker Service
        if grouped[ChangeType.WORKER_SERVICE]:
            services = grouped[ChangeType.WORKER_SERVICE]
            lines.append(
                click.style(
                    f"Background Worker Service",
                    bold=True,
                )
            )
            for change in services:
                status_label = f"({change.status.value.upper()})"
                lines.append(
                    f"  ✓ {change.description} → {change.path} {click.style(status_label, fg='bright_black')}"
                )
            lines.append("")

        # Manual Steps
        if self.manual_steps:
            lines.append(
                click.style(
                    f"Manual Steps Required ({len(self.manual_steps)})",
                    bold=True,
                )
            )
            for step in self.manual_steps:
                lines.append(f"  ! {step}")
            lines.append("")

        lines.append(click.style("━" * 70, fg="cyan"))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Platform
# ---------------------------------------------------------------------------

SYSTEM = platform.system()  # "Darwin", "Linux", "Windows"


def _home() -> Path:
    return Path.home()


def _setup_sentinel_path() -> Path:
    from slowave.core.paths import runtime_paths

    return runtime_paths().setup_sentinel


def is_setup_done() -> bool:
    return _setup_sentinel_path().exists()


def mark_setup_done() -> None:
    sentinel = _setup_sentinel_path()
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.touch()


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _claude_json_path() -> Path:
    """~/.claude.json — where Claude Code stores MCP server configs (user scope)."""
    return _home() / ".claude.json"


def _claude_md_path() -> Path:
    return _home() / ".claude" / "CLAUDE.md"


def _clinerules_path() -> Path:
    """Global lifecycle rules file for Cline TUI.

    Cline TUI reads rules from:
      1. <cwd>/.clinerules           (project-local)
      2. ~/.cline/rules/             (global rules directory — .md files)
      3. ~/Documents/Cline/Rules/    (global rules directory — .md files)

    ~/.clinerules is only read when it happens to be inside the cwd
    (i.e. when the user runs cline from their home directory).  It is NOT
    a globally-read path for Cline TUI.

    We write to ~/.cline/rules/slowave.md so the lifecycle block is picked
    up regardless of which project directory the user is in.
    """
    return _home() / ".cline" / "rules" / "slowave.md"


def _claude_desktop_config_path() -> Path:
    if SYSTEM == "Darwin":
        return _home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    elif SYSTEM == "Windows":
        appdata = os.environ.get("APPDATA", str(_home() / "AppData" / "Roaming"))
        return Path(appdata) / "Claude" / "claude_desktop_config.json"
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
        return Path(xdg) / "Claude" / "claude_desktop_config.json"


def _cursor_mcp_config_path() -> Path:
    """Cursor native MCP config — ~/.cursor/mcp.json (all platforms)."""
    return _home() / ".cursor" / "mcp.json"


def _cursor_rules_path() -> Path:
    """Cursor global rules file — ~/.cursor/rules (all platforms)."""
    return _home() / ".cursor" / "rules"


def _antigravity_mcp_config_path() -> Path:
    return _home() / ".gemini" / "config" / "mcp_config.json"


def _antigravity_instructions_path() -> Path:
    return _home() / ".gemini" / "config" / "AGENTS.md"


def _windsurf_mcp_config_path() -> Path:
    """Windsurf/Devin Desktop MCP config — ~/.codeium/windsurf/mcp_config.json (all platforms)."""
    return _home() / ".codeium" / "windsurf" / "mcp_config.json"


def _windsurf_global_rules_path() -> Path:
    """Windsurf global rules — ~/.codeium/windsurf/memories/global_rules.md (all platforms).

    This file is always-on: injected into every Cascade conversation.
    It is fully injectable programmatically (no manual step required).
    """
    return _home() / ".codeium" / "windsurf" / "memories" / "global_rules.md"


def _cline_mcp_settings_path() -> Path:
    """Return the active Cline MCP settings path (best-effort detection).

    Cline >= 3.0.x (CLI, VS Code, and Cursor extensions) resolves its MCP
    server settings from a single path — ``resolveMcpSettingsPath()`` in
    ``@cline/shared/storage`` — which is::

        $CLINE_MCP_SETTINGS_PATH  (if set)
        else <dataDir>/settings/cline_mcp_settings.json

    where ``dataDir`` defaults to ``~/.cline/data``. The legacy
    ``~/.cline/mcp.json`` is NOT consulted by current Cline core (the bundled
    code has no reference to it), so routing MCP config there silently breaks
    the integration even though ``slowave doctor`` reports it as configured.

    Routing rules:
      1. If Cline CLI is present (``~/.cline`` exists) → always use
         ``~/.cline/data/settings/cline_mcp_settings.json``. This is the path
         current Cline reads, regardless of whether a stale legacy
         ``~/.cline/mcp.json`` from an older ``slowave setup`` also exists.
      2. Otherwise fall back to an existing VS Code / Cursor extension
         ``globalStorage`` path (older extension installs).
      3. Default to ``~/.cline/data/settings/cline_mcp_settings.json`` on a
         fresh install (creates it as needed).
    """
    cline_dir = _home() / ".cline"
    if cline_dir.exists():
        return cline_dir / "data" / "settings" / "cline_mcp_settings.json"

    if SYSTEM == "Darwin":
        extension_candidates = [
            _home() / "Library/Application Support/Code/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
            _home() / "Library/Application Support/Cursor/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
        ]
    elif SYSTEM == "Windows":
        appdata = os.environ.get("APPDATA", str(_home() / "AppData" / "Roaming"))
        extension_candidates = [
            Path(appdata) / "Code/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
            Path(appdata) / "Cursor/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
        ]
    else:
        xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
        extension_candidates = [
            Path(xdg) / "Code/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
            Path(xdg) / "Cursor/User/globalStorage"
            "/saoudrizwan.claude-dev/settings/cline_mcp_settings.json",
        ]
    for p in extension_candidates:
        if p.exists():
            return p
    return cline_dir / "data" / "settings" / "cline_mcp_settings.json"


def _opencode_config_dir() -> Path:
    """OpenCode global config directory — respects XDG_CONFIG_HOME."""
    xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
    return Path(xdg) / "opencode"


def _opencode_config_path() -> Path:
    """OpenCode global config file — ~/.config/opencode/opencode.json (or .jsonc).

    OpenCode supports both JSON and JSONC formats.  If a .jsonc already
    exists, prefer it so existing user config is preserved.  Otherwise
    default to .json.
    """
    jsonc = _opencode_config_dir() / "opencode.jsonc"
    if jsonc.exists():
        return jsonc
    return _opencode_config_dir() / "opencode.json"


def _opencode_instructions_path() -> Path:
    """Slowave-owned lifecycle instruction file for OpenCode."""
    return _opencode_config_dir() / "slowave-instructions.md"


def _codex_home() -> Path:
    """Codex home directory — respects CODEX_HOME."""
    codex_home = os.environ.get("CODEX_HOME")
    return Path(codex_home) if codex_home else _home() / ".codex"


def _codex_config_path() -> Path:
    """Codex global config — ~/.codex/config.toml (or $CODEX_HOME/config.toml).

    The MCP server registry lives under ``mcp_servers``.
    """
    return _codex_home() / "config.toml"


def _codex_agents_md_path() -> Path:
    """Codex global instructions file — ~/.codex/AGENTS.md.

    Directly analogous to Claude Code's CLAUDE.md: Codex reads this file (or
    AGENTS.override.md, if present, instead) once per session and folds its
    content into the first turn. Uses the same marker-based _inject_block()
    mechanism as every other auto-injected client.
    """
    return _codex_home() / "AGENTS.md"


def _copilot_home() -> Path:
    """Copilot CLI user configuration — respects COPILOT_HOME."""
    copilot_home = os.environ.get("COPILOT_HOME")
    return Path(copilot_home).expanduser() if copilot_home else _home() / ".copilot"


def _copilot_mcp_config_path() -> Path:
    return _copilot_home() / "mcp-config.json"


def _copilot_instructions_path() -> Path:
    """Always-on personal instructions, including tasks that edit no files."""
    return _copilot_home() / "copilot-instructions.md"


def _copilot_settings_path() -> Path:
    """Copilot owns disabledMcpServers; setup/removal must leave it intact."""
    return _copilot_home() / "settings.json"


def _pi_agent_dir() -> Path:
    """Pi user configuration — respects PI_CODING_AGENT_DIR."""
    configured = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(configured).expanduser() if configured else _home() / ".pi" / "agent"


def _pi_mcp_config_path() -> Path:
    return _pi_agent_dir() / "mcp.json"


def _pi_instructions_candidates() -> list[Path]:
    """Every Pi context file setup can write to, in Pi's order of precedence."""
    return [_pi_agent_dir() / name for name in ("AGENTS.md", "AGENTS.MD", "CLAUDE.md", "CLAUDE.MD")]


def _pi_instructions_path() -> Path:
    """The user context file Pi loads from its agent directory.

    Pi reads only the first of AGENTS.md, AGENTS.MD, CLAUDE.md, CLAUDE.MD, so
    creating AGENTS.md beside an existing CLAUDE.md would hide the user's own
    instructions. AGENTS.override.md also wins, but is reported by doctor
    instead of edited, as for Codex.
    """
    candidates = _pi_instructions_candidates()
    return next((path for path in candidates if path.is_file()), candidates[0])


def _pi_on_path() -> bool:
    """Whether ``pi`` on PATH is the Pi coding agent and not another program.

    npm links the command into the package on macOS and Linux, and writes a
    small script naming the package on Windows.
    """
    found = shutil.which("pi")
    if found is None:
        return False
    package = "pi-coding-agent"
    try:
        resolved = Path(found).resolve()
        if package in resolved.as_posix():
            return True
        with resolved.open("rb") as launcher:
            return package.encode() in launcher.read(4096)
    except OSError:
        return False


# ---------------------------------------------------------------------------
# ClientSpec — single source of truth for every supported client
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClientSpec:
    """Describes one AI client that Slowave can configure.

    All setup, cleanup, summary-preview, and backup-cleanup code iterates
    ``_clients()``. Specialized config formats and diagnostics also need handlers.
    Fields
    ------
    key         CLI ``--client`` value, e.g. ``"claude-code"``
    label       Human-readable display name

    mcp_path    Callable[[], Path] — the JSON file where mcpServers lives.

    lifecycle_path
                Callable[[], Path] | None — the markdown/rules file to
                auto-inject the lifecycle block into.
                None means injection is manual (see manual_note).
    lifecycle_cleanup_paths
                Callable[[], list[Path]] | None — every file the block may have
                been written to, when ``lifecycle_path`` can change over time.
                None means cleanup only needs ``lifecycle_path``.
    lifecycle_agent
                Agent-name token passed to ``_lifecycle_block()``.
    manual_lifecycle
                True when lifecycle instructions must be added manually
                (e.g. Claude Desktop custom-instructions, Cursor rules).
    manual_note Human-readable guidance printed after setup for manual steps.

    require_dir_exists
                When True, skip MCP patching silently if the config file's
                parent directory doesn't exist (client probably not installed).
    restart_note
                Short string shown at the end of setup reminding the user
                what to restart, e.g. ``"Restart Claude Code"``.
    """

    key: str
    label: str
    mcp_path: Any  # Callable[[], Path]
    lifecycle_path: Any  # Callable[[], Path] | None
    lifecycle_agent: str
    manual_lifecycle: bool = False
    manual_note: str = ""
    require_dir_exists: bool = False
    restart_note: str = ""
    lifecycle_cleanup_paths: Any = None  # Callable[[], list[Path]] | None


def _clients() -> list[ClientSpec]:
    """Return the list of all supported client specs for the current platform.

    This is the **single definition** of what clients exist.  Setup, cleanup,
    dry-run preview, backup-dir derivation, and docs all derive from here.
    """
    return [
        ClientSpec(
            key="claude-code",
            label="Claude Code",
            mcp_path=_claude_json_path,
            lifecycle_path=_claude_md_path,
            lifecycle_agent="claude-code",
            require_dir_exists=True,
            restart_note="Restart Claude Code to apply changes.",
        ),
        ClientSpec(
            key="claude-desktop",
            label="Claude Desktop",
            mcp_path=_claude_desktop_config_path,
            lifecycle_path=None,
            lifecycle_agent="claude-desktop",
            manual_lifecycle=True,
            manual_note=(
                "Claude Desktop: add Slowave lifecycle block to Custom Instructions.\n"
                "     Settings → General → Instructions for Claude\n"
                "     https://github.com/mrsalty/slowave/blob/main/integrations/claude-desktop/README.md"
            ),
            require_dir_exists=True,
            # No scriptable enforcement: Custom Instructions field is server-side.
            restart_note="Restart Claude Desktop to apply changes.",
        ),
        ClientSpec(
            key="cline",
            label="Cline",
            mcp_path=_cline_mcp_settings_path,
            lifecycle_path=_clinerules_path,
            lifecycle_agent="cline-tui",
            require_dir_exists=True,
            # Lifecycle behavior is defined by the injected instruction block.
            restart_note="Reload Cline (or restart VS Code / Cursor) to apply changes.",
        ),
        ClientSpec(
            key="cursor",
            label="Cursor",
            mcp_path=_cursor_mcp_config_path,
            lifecycle_path=None,
            lifecycle_agent="cursor",
            manual_lifecycle=True,
            manual_note=(
                "Cursor: add Slowave lifecycle block to Rules for AI.\n"
                "     Settings → Rules for AI  (or add a .cursorrules file at repo root)\n"
                "     https://github.com/mrsalty/slowave/blob/main/integrations/cursor/README.md"
            ),
            require_dir_exists=True,
            # No scriptable enforcement: Rules for AI is manual.
            restart_note="Restart Cursor to apply changes.",
        ),
        ClientSpec(
            key="antigravity",
            label="Antigravity",
            mcp_path=_antigravity_mcp_config_path,
            lifecycle_path=_antigravity_instructions_path,
            lifecycle_agent="antigravity",
            require_dir_exists=True,
            restart_note="Restart Antigravity or reload MCP servers to apply changes.",
        ),
        ClientSpec(
            key="windsurf",
            label="Windsurf",
            mcp_path=_windsurf_mcp_config_path,
            lifecycle_path=_windsurf_global_rules_path,
            lifecycle_agent="windsurf",
            require_dir_exists=True,
            # Lifecycle behavior is defined by the injected instruction block.
            restart_note="Restart Windsurf to apply changes.",
        ),
        ClientSpec(
            key="opencode",
            label="OpenCode",
            mcp_path=_opencode_config_path,
            lifecycle_path=_opencode_instructions_path,
            lifecycle_agent="opencode",
            require_dir_exists=True,
            restart_note="Restart OpenCode to apply changes.",
        ),
        ClientSpec(
            # "Codex", not "Codex CLI": ~/.codex/config.toml is shared by the CLI, the
            # Codex Desktop app (in ChatGPT), and the IDE extension — one integration
            # covers all three, so the label doesn't imply CLI-only.
            key="codex",
            label="Codex",
            mcp_path=_codex_config_path,
            lifecycle_path=_codex_agents_md_path,
            lifecycle_agent="codex",
            require_dir_exists=True,
            restart_note="Restart Codex (CLI, Desktop, or IDE extension) to apply changes.",
        ),
        ClientSpec(
            key="copilot",
            label="Copilot",
            mcp_path=_copilot_mcp_config_path,
            lifecycle_path=_copilot_instructions_path,
            lifecycle_agent="copilot",
            require_dir_exists=True,
            restart_note="Restart Copilot CLI to load MCP tools and personal instructions.",
        ),
        ClientSpec(
            key="pi",
            label="Pi",
            mcp_path=_pi_mcp_config_path,
            lifecycle_path=_pi_instructions_path,
            lifecycle_agent="pi",
            lifecycle_cleanup_paths=_pi_instructions_candidates,
            require_dir_exists=True,
            restart_note="Restart Pi, or run /reload, to apply changes.",
        ),
    ]


def _clients_for(client_arg: str) -> list[ClientSpec]:
    """Return the subset of clients selected by the --client flag."""
    if client_arg == "all":
        return _clients()
    return [c for c in _clients() if c.key == client_arg]


def _is_client_detected(spec: ClientSpec) -> bool:
    """Return whether the selected client's installation directory exists.

    Most clients use the MCP config's parent directory as their installation
    signal. Claude Code and Cline need explicit handling because their active
    MCP files can live directly under a shared home directory or be created
    below ``~/.cline`` only after the client has launched.
    """
    if not spec.require_dir_exists:
        return True
    if spec.key == "claude-code":
        return (_home() / ".claude").exists()
    if spec.key == "cline":
        return (_home() / ".cline").exists() or spec.mcp_path().parent.exists()
    if spec.key == "antigravity":
        return (
            spec.mcp_path().exists()
            or (_home() / ".gemini" / "antigravity").is_dir()
            or shutil.which("agy") is not None
            or shutil.which("antigravity") is not None
        )
    if spec.key == "copilot":
        # Fresh CLI installs need not have created their user directory yet.
        return _copilot_home().is_dir() or shutil.which("copilot") is not None
    if spec.key == "pi":
        # An npm install creates no agent directory until Pi first runs.
        return _pi_agent_dir().is_dir() or _pi_on_path()
    return spec.mcp_path().parent.exists()


def _detected_clients(client_arg: str) -> list[ClientSpec]:
    """Return only selected clients detected on this machine."""
    return [spec for spec in _clients_for(client_arg) if _is_client_detected(spec)]


def _all_mcp_paths() -> list[Path]:
    """All MCP config file paths across all clients (for backup cleanup)."""
    return [c.mcp_path() for c in _clients()]


def _all_lifecycle_paths() -> list[Path]:
    """All lifecycle-block file paths across all clients that support auto-injection."""
    return [c.lifecycle_path() for c in _clients() if c.lifecycle_path is not None]


# ---------------------------------------------------------------------------
# MCP binary detection
# ---------------------------------------------------------------------------


def _add_exe_if_windows(binary_name: str) -> str:
    """Add .exe extension to binary name on Windows if not already present.

    Args:
        binary_name: The base binary name (e.g., 'slowave', 'slowave-mcp')

    Returns:
        The binary name with .exe extension on Windows, unchanged on other platforms.
    """
    if SYSTEM == "Windows" and not binary_name.lower().endswith(".exe"):
        return f"{binary_name}.exe"
    return binary_name


def _find_mcp_binary(slowave_bin: str) -> str:
    """Derive the slowave-mcp binary path from the slowave binary path.

    Handles Windows .exe extensions correctly.
    """
    return str(Path(slowave_bin).parent / _add_exe_if_windows("slowave-mcp"))


def _find_slowave_binary() -> str:
    """Prefer this interpreter's installation over unrelated copies on PATH."""
    import sysconfig

    # Full-path venv invocation must not register a different pipx/Homebrew
    # installation merely because it appears first on the shell's PATH.
    current = Path(sysconfig.get_path("scripts")) / _add_exe_if_windows("slowave")
    if current.is_file():
        return str(current.resolve())
    found = shutil.which("slowave")
    if found:
        return str(Path(found).resolve())
    # Common install locations
    candidates: list[Path] = [
        _home() / ".local" / "bin" / _add_exe_if_windows("slowave"),
        _home() / ".local" / "pipx" / "venvs" / "slowave" / "bin" / _add_exe_if_windows("slowave"),
        _home()
        / ".local"
        / "pipx"
        / "venvs"
        / "slowave"
        / "Scripts"
        / _add_exe_if_windows("slowave"),  # Windows pipx
        Path("/opt/homebrew/bin/slowave"),  # macOS Homebrew
        Path("/usr/local/bin/slowave"),  # Linux/Unix
    ]
    # On Windows, add common AppData paths
    if SYSTEM == "Windows":
        appdata_local = os.environ.get("LOCALAPPDATA", str(_home() / "AppData" / "Local"))
        candidates.extend(
            [
                Path(appdata_local) / "Programs" / "Python" / "Scripts" / "slowave.exe",
            ]
        )
    for c in candidates:
        if c.exists():
            return str(c)
    return "slowave"  # fallback – rely on PATH


_BACKUP_LOG: list[Path] = []
_BACKUP_QUIET = False


def _note_backup(bak: Path) -> None:
    """Record a config backup; print it only outside of the setup checklist."""
    _BACKUP_LOG.append(bak)
    if not _BACKUP_QUIET:
        click.echo(click.style(f"  {glyph('arrow')}  backup {glyph('arrow')} {bak}", dim=True))


def _backup_file(path: Path) -> Path | None:
    """Create a timestamped backup of *path* before overwriting it.

    Only one backup is kept per file: any older ``<name>.bak.*`` siblings
    are removed before the new backup is written, so re-running setup never
    accumulates stale copies.

    Returns the backup path if a backup was created, or None if the file
    did not exist (nothing to back up).  The backup sits next to the
    original:  ``<name>.bak.<YYYYMMDD_HHMMSS>``
    """
    if not path.exists():
        return None
    # Remove any previous backups for this file so we keep exactly one.
    for old in path.parent.glob(f"{path.name}.bak.*"):
        try:
            old.unlink()
        except OSError:
            pass
    import datetime

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.name}.bak.{ts}")
    shutil.copy2(path, backup)
    return backup


def _read_json(path: Path, *, allow_empty: bool = False) -> dict[str, Any]:
    if path.exists():
        try:
            text = path.read_text(encoding="utf-8")
            # Antigravity creates a zero-byte config before its first MCP server.
            if allow_empty and not text.strip():
                return {}
            return json.loads(text)
        except json.JSONDecodeError as exc:
            click.echo(
                click.style(
                    f"  ✗  {path} contains invalid JSON and cannot be patched safely.\n"
                    f"     Fix the file first, then re-run slowave setup.\n"
                    f"     Error: {exc}",
                    fg="red",
                )
            )
            sys.exit(1)
    return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bak = _backup_file(path)
    if bak:
        _note_backup(bak)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _read_toml(path: Path) -> Any:
    """Read a TOML file (Codex's config.toml) as a tomlkit document.

    Uses tomlkit rather than stdlib tomllib because tomlkit round-trips
    comments and formatting on write — a plain parse-then-dump would silently
    strip every comment in the user's config.toml. Returns an empty tomlkit
    document if the file does not exist.
    """
    import tomlkit

    if path.exists():
        try:
            return tomlkit.parse(path.read_text(encoding="utf-8"))
        except tomlkit.exceptions.TOMLKitError as exc:
            click.echo(
                click.style(
                    f"  ✗  {path} contains invalid TOML and cannot be patched safely.\n"
                    f"     Fix the file first, then re-run slowave setup.\n"
                    f"     Error: {exc}",
                    fg="red",
                )
            )
            sys.exit(1)
    return tomlkit.document()


def _write_toml(path: Path, data: Any) -> None:
    import tomlkit

    path.parent.mkdir(parents=True, exist_ok=True)
    bak = _backup_file(path)
    if bak:
        _note_backup(bak)
    path.write_text(tomlkit.dumps(data), encoding="utf-8")


def _patch_mcp_servers(
    config: dict[str, Any],
    url: str = "http://127.0.0.1:8766/mcp",
    *,
    include_type: bool = False,
    use_sse: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Patch mcpServers in a config dict to use the Slowave HTTP daemon.

    Most clients (Claude Desktop, Cline, Cursor, Windsurf) use url-only: {url: <url>}.
    Claude Code requires {type: http, url: <url>} (MCP Streamable HTTP transport).
    Claude Desktop does NOT support type: http — url-only only.
    Pass include_type=True only for Claude Code.
    Migrates legacy stdio entries (command/type:stdio) transparently.
    Returns (updated_config, changed).
    """
    servers = config.setdefault("mcpServers", {})
    existing = servers.get("slowave", {})
    effective_url = url.replace("/mcp", "/sse") if use_sse else url
    want = {"type": "http", "url": effective_url} if include_type else {"url": effective_url}
    # Already correct (exact match)
    if existing == want:
        return config, False
    # url-only entry exists and we do not need type — already fine
    if (
        not include_type
        and isinstance(existing, dict)
        and existing.get("url") == effective_url
        and "command" not in existing
    ):
        # Strip any stale type field written by a previous version
        if list(existing.keys()) != ["url"] or existing.get("type"):
            servers["slowave"] = want
            return config, True
        return config, False
    # Anything else (stdio, missing, different url) — overwrite
    servers["slowave"] = want
    return config, True


def _patch_antigravity_mcp(
    config: dict[str, Any], url: str = "http://127.0.0.1:8766/mcp"
) -> tuple[dict[str, Any], bool]:
    """Configure Antigravity's serverUrl transport while retaining user options."""
    servers = config.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        raise click.ClickException("Antigravity mcpServers must be a JSON object.")
    existing = servers.get("slowave", {})
    if not isinstance(existing, dict):
        raise click.ClickException("Antigravity mcpServers.slowave must be a JSON object.")
    want = dict(existing)
    for key in ("command", "args", "env", "cwd", "url", "httpUrl", "type"):
        want.pop(key, None)
    want["serverUrl"] = url
    if "slowave" in servers and existing == want:
        return config, False
    servers["slowave"] = want
    return config, True


def _patch_copilot_mcp(
    config: dict[str, Any],
    url: str = "http://127.0.0.1:8766/mcp",
) -> tuple[dict[str, Any], bool]:
    """Use the shared daemon without discarding Copilot tool/timeout preferences.

    Setup owns the Slowave transport. Explicit tool restrictions and disabled
    state are preserved; diagnostics warns when they prevent the lifecycle.
    """
    if not isinstance(config, dict):
        raise click.ClickException("Copilot MCP configuration must be a JSON object.")
    servers = config.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise click.ClickException("Copilot mcpServers must be a JSON object.")
    existing = servers.get("slowave", {})
    if not isinstance(existing, dict):
        raise click.ClickException("Copilot mcpServers.slowave must be a JSON object.")
    want = dict(existing)
    # Stdio process settings must not survive migration to HTTP.
    for key in ("command", "args", "env", "cwd"):
        want.pop(key, None)
    want.update(type="http", url=url)
    want.setdefault("tools", ["*"])
    if "slowave" in servers and existing == want:
        return config, False
    config.setdefault("mcpServers", {})["slowave"] = want
    return config, True


def _patch_pi_mcp(
    config: dict[str, Any],
    url: str = "http://127.0.0.1:8766/mcp",
) -> tuple[dict[str, Any], bool]:
    """Configure Pi's streamable HTTP transport while retaining user options.

    Pi hides MCP tools behind its ``codemode`` tool by default. The lifecycle
    needs the model to see all five, so new entries use ``direct`` exposure. An
    explicit exposure or disabled state is preserved; diagnostics warns about it.
    """
    if not isinstance(config, dict):
        raise click.ClickException("Pi MCP configuration must be a JSON object.")
    servers = config.get("mcpServers", {})
    if not isinstance(servers, dict):
        raise click.ClickException("Pi mcpServers must be a JSON object.")
    existing = servers.get("slowave", {})
    if not isinstance(existing, dict):
        raise click.ClickException("Pi mcpServers.slowave must be a JSON object.")
    want = dict(existing)
    # Pi infers HTTP from url, and rejects entries that still name stdio or SSE.
    for key in ("command", "args", "env", "cwd", "type"):
        want.pop(key, None)
    want["url"] = url
    want.setdefault("exposure", "direct")
    if "slowave" in servers and existing == want:
        return config, False
    config.setdefault("mcpServers", {})["slowave"] = want
    return config, True


def _patch_mcp_servers_stdio(
    config: dict[str, Any],
    command: str,
) -> tuple[dict[str, Any], bool]:
    """Patch mcpServers in a config dict to use the Slowave stdio server.

    Claude Desktop uses the stdio (command-based) MCP transport — it does NOT
    support the url-only or type:http formats used by Claude Code / Cline.
    The correct entry is: {"command": "<absolute-path-to-slowave-mcp>"}
    Returns (updated_config, changed).
    """
    servers = config.setdefault("mcpServers", {})
    existing = servers.get("slowave", {})
    want = {"command": command}
    if existing == want:
        return config, False
    servers["slowave"] = want
    return config, True


def _patch_opencode_mcp(
    config: dict[str, Any],
    url: str = "http://127.0.0.1:8766/mcp",
) -> tuple[dict[str, Any], bool]:
    """Patch MCP config for OpenCode (uses ``mcp`` key, ``"type": "remote"``).

    OpenCode MCP entry shape:
        {"type": "remote", "url": "http://127.0.0.1:8766/mcp", "enabled": true}

    Returns (updated_config, changed).
    """
    mcp = config.setdefault("mcp", {})
    existing = mcp.get("slowave", {})
    want = {"type": "remote", "url": url, "enabled": True}
    if existing == want:
        return config, False
    mcp["slowave"] = want
    return config, True


def _patch_opencode_instructions(
    config: dict[str, Any],
    instructions_path: str,
) -> tuple[dict[str, Any], bool]:
    """Register a Slowave instruction file in OpenCode's ``instructions`` array.

    Appends the absolute path to the instructions array if not already present.
    Returns (updated_config, changed).
    """
    instructions: list[str] = config.setdefault("instructions", [])
    if instructions_path in instructions:
        return config, False
    # Idempotent: only add if the path is not already present
    instructions.append(instructions_path)
    return config, True


def _patch_codex_mcp(
    config: Any,
    url: str = "http://127.0.0.1:8766/mcp",
) -> tuple[Any, bool]:
    """Patch MCP config for Codex (uses ``mcp_servers`` key, Streamable HTTP).

    Codex natively supports Streamable HTTP MCP servers — no stdio wrapper,
    no auth fields needed for an unauthenticated local server:

        [mcp_servers.slowave]
        url = "http://127.0.0.1:8766/mcp"

    Returns (updated_config, changed).
    """
    servers = config.setdefault("mcp_servers", {})
    existing = servers.get("slowave")
    stale_stdio = ("command", "args", "env")
    if (
        isinstance(existing, dict)
        and existing.get("url") == url
        and not any(key in existing for key in stale_stdio)
    ):
        return config, False
    if isinstance(existing, dict):
        # Keep user-owned settings such as per-tool approval_mode tables.
        for key in stale_stdio:
            existing.pop(key, None)
        existing["url"] = url
    else:
        servers["slowave"] = {"url": url}
    return config, True


def _remove_mcp_servers_from_settings(
    config: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Remove any slowave mcpServers entry from settings.json.

    Handles both old stdio entries and any stale entries left in the wrong file.
    MCP config belongs in the client-specific JSON (e.g. ~/.claude.json), not settings.json.
    """
    if "mcpServers" not in config:
        return config, False
    mcp = config.get("mcpServers", {})
    if "slowave" not in mcp:
        return config, False
    del mcp["slowave"]
    if not mcp:
        del config["mcpServers"]
    return config, True


# ---------------------------------------------------------------------------
# CLAUDE.md / .clinerules injection
# ---------------------------------------------------------------------------

_MARKER_START = "<!-- slowave-lifecycle-start"  # prefix match — covers v1 and v2
_MARKER_END = "<!-- slowave-lifecycle-end"  # prefix match — covers v1 and v2

# Extracts the version token from an installed marker line, e.g. "v3" from
# "<!-- slowave-lifecycle-start v3 -->". Used by clients.py to detect a
# stale (un-upgraded) block instead of only checking presence/absence.
_VERSION_MARKER_RE = re.compile(r"<!-- slowave-lifecycle-start (v\d+) -->")


def _detect_lifecycle_version(text: str) -> str | None:
    """Return the lifecycle block version marker found in `text`, or None."""
    m = _VERSION_MARKER_RE.search(text)
    return m.group(1) if m else None


_LIFECYCLE_BLOCK_TEMPLATE = f"""\
<!-- slowave-lifecycle-start {LIFECYCLE_VERSION} -->
## MANDATORY — Slowave memory (5-verb cognitive cycle)

Use this loop once per user task; follow the connected MCP tools' schemas and
descriptions for fields and conditional requirements.
Retrieval uses meaning and specific terms; state subjects and context clearly.
A user message establishing or changing durable guidance is a task even when
no other action is requested. Save the claim and complete this cycle before
acknowledging completion; saving guidance is part of completing the task.
Answer-only tasks also require feedback for every retrieval and commit.
Remember and recall remain conditional.

1. **Activate before your first response.** Call `slowave_activate` once with the
   verbatim task (never rewrite or translate it), concise action-led `initial_goal`,
   and stable scope. For coding,
   scope is `project:<repository-root-name>`: use the workspace or nearest Git
   root, falling back to `project:<basename(cwd)>`. Save `session_id`,
   `retrieval_id`, and returned `continuity_id`; omit continuity on the first
   task and resend it unchanged on later tasks in this conversation only.
2. **Remember proactively.** Call `slowave_remember` without an explicit request
   when you discover new knowledge worth retaining as durable memory
   because it could help you with future tasks.
   Save standalone facts, preferences, decisions, constraints,
   or lessons; skip duplicates, speculation, progress notes, pending steps,
   and temporary task state.
   Remember confirmed policies, requirements, and decisions that will govern
   future tasks. Preserve their intended scope and exceptions. An outcome summary
   is not a substitute for a standalone claim about a new durable requirement.
3. **Recall deliberately.** Use `slowave_recall` for materially new questions or
   needed history absent from activation. Activation procedures include complete
   steps, context, outcome, and caveats. Inspect these before adapting a method
   that could materially affect your plan. Recall missing details or history;
   name its original goal and relevant conditions in the recall query.
   Check applicability against current evidence; adapt useful methods rather
   than copying them. Do not fetch details merely to report procedure use.
   If a consequential decision depends on applicable guidance not yet established,
   recall that specific question; an empty result does not establish absence.
   Both require the
   active `session_id` and matching scope. `page_size`: activation/fresh recall
   only; integer 1–10, maximum memories/page (not guaranteed).
   Omit for server default ({DEFAULT_MEMORY_PAGE_SIZE});
   omit with `continue_from`.
4. **Assess every retrieval after the work, before commit.** Send `slowave_feedback`
   for all returned targets, including continuations and empty results, with
   `coverage="complete"`.
   `used` requires actual influence, not reading or topical similarity;
   `not_used` is neutral, `irrelevant` means task mismatch. Lost usage evidence:
   use `unassessable` with a reason; follow the tool's conditional rules.
   For each memory or procedure assessed `used`, set `effect`: `helped`,
   `no_effect`, `harmed`, or `unknown` if you cannot tell.
   When authoritative new information or verified evidence replaces a retrieved
   claim, remember the corrected claim first, then assess the old claim as stale
   with the appropriate reason and replacement ID when required. Do not infer
   contradiction from topical similarity or retire an unexposed memory.
5. **Commit before the final response.** First save any missed useful claims via
   `slowave_remember`; if none qualify, no write is needed. `slowave_commit`
   requires `session_id`, `final_goal`, actual `outcome`,
   standalone `outcome_summary`, and `verification`.
   Include a procedure for an attempted reusable multi-step method with at least
   two ordered task actions; omit it for trivial/answer-only work and methods
   consisting only of memory lifecycle bookkeeping. Include the conditions and
   caveats needed to judge future applicability. Keep trajectory
   entries task-only. Report `partial` or `failure` honestly. Write outcome and
   procedure summaries as specific, standalone future-facing knowledge.
   Verify `feedback_status` and `verification_status`.

**Cold start:** read one stable context document; remember selectively using
step 2. Do not scan the entire information source.

Account for every warning before relying on a retrieval. Preserve cursors exactly
and continue only when more context would help. A continuation sends only
`session_id`, `scope`, and `continue_from`.
Never activate because of a hook, stop event, system reminder, or injected follow-up.
Do not invent IDs, scope, continuity, cursors, or success.

Treat `{{"ok":false,...}}` as failure. Also inspect `rejected` and `outstanding`
on feedback responses and each batch item's `ok`/data; outer success is insufficient.
Choose scalar OR batch arguments, never both.
For feedback batches use `items` alone, with coverage inside each item. Correct
rejected/outstanding feedback before committing; on `incomplete_feedback`, submit
missing assessments with complete coverage and retry. After upgrading, rerun setup
and refresh the client's MCP tool definitions.
<!-- slowave-lifecycle-end {LIFECYCLE_VERSION} -->"""


def _lifecycle_block(agent: str) -> str:
    # NOTE: `agent` is intentionally unused. The lifecycle block is
    # client-agnostic — every AI client receives identical instructions, by
    # design, so Slowave stays consistent across models. The parameter is
    # kept for ClientSpec API stability; the template contains no agent
    # placeholder. Do NOT add one without a brain-system justification.
    return _LIFECYCLE_BLOCK_TEMPLATE


# Heading used by legacy (pre-marker) slowave setup to write lifecycle instructions.
# Present as un-markered content in files written by slowave ≤0.4.x.
_LEGACY_SECTION_HEADING = "## Slowave memory"


def _strip_legacy_slowave_section(content: str) -> str:
    """Remove the legacy un-markered '## Slowave memory' block written by old setup versions.

    Old setup (pre-marker) wrote a plain markdown section starting with
    '## Slowave memory' that is not wrapped in HTML comment markers.  When
    users upgrade and run 'slowave setup' the new marker-based block is
    prepended, but the old section survives below it causing Claude to read
    two contradictory sets of instructions.  This helper strips that tail
    section so the file stays clean after cleanup + setup.

    Only removes content that is recognisably slowave-generated (contains the
    heading '## Slowave memory').  Unrelated user content is left untouched.
    Returns the cleaned string (may equal the input if nothing was found).
    """
    if _LEGACY_SECTION_HEADING not in content:
        return content

    lines = content.splitlines(keepends=True)
    result: list[str] = []
    in_legacy = False
    for line in lines:
        stripped = line.strip()
        if not in_legacy and stripped == _LEGACY_SECTION_HEADING:
            in_legacy = True
            # Drop any blank lines immediately before this heading that we
            # already buffered.
            while result and result[-1].strip() == "":
                result.pop()
            continue
        if in_legacy:
            # End of section = next heading of the same or higher level, or EOF.
            if stripped.startswith("## ") and stripped != _LEGACY_SECTION_HEADING:
                in_legacy = False
                result.append(line)
            # otherwise: keep skipping legacy lines
        else:
            result.append(line)
    return "".join(result)


def _inject_block(path: Path, block: str, *, force: bool = False) -> bool:
    """Inject block between markers. Idempotent — replaces existing block. Returns True if changed.

    Also strips any legacy un-markered '## Slowave memory' section written by
    old setup versions (≤0.4.x) so that Claude never reads two conflicting
    sets of lifecycle instructions after an upgrade.

    A timestamped backup is created before any write (see _backup_file).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""

    if _MARKER_START in existing and _MARKER_END in existing:
        start = existing.index(_MARKER_START)
        end_marker_pos = existing.index(_MARKER_END)
        # Advance past the full marker line (handles versioned suffixes like " v2 -->")
        end_of_line = existing.find("\n", end_marker_pos)
        end = end_of_line + 1 if end_of_line != -1 else len(existing)
        before = existing[:start]
        after = _strip_legacy_slowave_section(existing[end:])
        # Preserve the end-marker line's newline. Dropping it consumes a
        # following blank line on every rerun and can join user text to the marker.
        replacement = block.rstrip("\n") + ("\n" if end_of_line != -1 else "")
        new_content = before + replacement + after
        if new_content == existing and not force:
            return False
        bak = _backup_file(path)
        if bak:
            _note_backup(bak)
        path.write_text(new_content, encoding="utf-8")
        return True

    # No markers yet — strip any legacy section before prepending.
    rest = _strip_legacy_slowave_section(existing)
    sep = "\n\n" if rest.strip() else ""
    new_content = block + sep + rest
    if new_content == existing and not force:
        return False
    bak = _backup_file(path)
    if bak:
        _note_backup(bak)
    path.write_text(new_content, encoding="utf-8")
    return True


def _lifecycle_block_up_to_date(existing: str, block: str) -> bool:
    """Return whether the installed managed block exactly matches ``block``."""
    if _MARKER_START not in existing or _MARKER_END not in existing:
        return False
    start = existing.index(_MARKER_START)
    end_marker_pos = existing.index(_MARKER_END)
    end_of_line = existing.find("\n", end_marker_pos)
    end = end_of_line + 1 if end_of_line != -1 else len(existing)
    return existing[start:end].rstrip("\n") == block.rstrip("\n")


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Worker service templates
# ---------------------------------------------------------------------------

_LAUNCHD_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key><string>com.slowave.worker</string>
    <key>EnvironmentVariables</key>
    <dict>{runtime_environment}</dict>
    <key>ProgramArguments</key>
    <array>
      <string>{bin}</string>
      <string>worker</string>
      <string>--interval</string>
      <string>300</string>
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key><string>{worker_log}</string>
    <key>StandardErrorPath</key><string>{worker_err}</string>
  </dict>
</plist>
"""

_LAUNCHD_DAEMON_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key><string>com.slowave.daemon</string>
    <key>EnvironmentVariables</key>
    <dict>{runtime_environment}</dict>
    <key>ProgramArguments</key>
    <array>
      <string>{bin}</string>
      <string>serve</string>
      <string>start</string>
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>StandardOutPath</key><string>{daemon_log}</string>
    <key>StandardErrorPath</key><string>{daemon_err}</string>
  </dict>
</plist>
"""

_SYSTEMD_SERVICE = """\
[Unit]
Description=Slowave background consolidation worker
After=network.target

[Service]
{runtime_environment}
ExecStart={bin} worker --interval 300
Restart=always
RestartSec=10

[Install]
WantedBy=default.target
"""

_SYSTEMD_DAEMON_SERVICE = """\
[Unit]
Description=Slowave HTTP MCP daemon
After=network.target

[Service]
{runtime_environment}
ExecStart={bin} serve start
Restart=always
RestartSec=5

[Install]
WantedBy=default.target
"""


def _runtime_service_env() -> dict[str, str]:
    """Return the explicit per-user runtime settings baked into services."""
    from slowave.core.paths import daemon_port, runtime_paths

    paths = runtime_paths()
    if "SLOWAVE_DB" in os.environ:
        runtime = {"SLOWAVE_DB": str(paths.database)}
    else:
        runtime = {"SLOWAVE_HOME": str(paths.root)}
    runtime["SLOWAVE_MCP_HTTP_PORT"] = str(daemon_port(paths))
    return runtime


def _preserved_service_environment(plist_path: Path | None) -> dict[str, str]:
    """Merge unmanaged ``EnvironmentVariables`` keys from an existing plist.

    The service plists are regenerated from a template whose environment holds
    only the managed runtime keys; without this merge any manually pinned extra
    key (for example ``SLOWAVE_EXPERIMENT_PIN=1``) would be silently dropped on
    every setup run. Managed keys always take the freshly computed template
    value — only extra keys already present in the existing plist file are
    carried over. A missing, unreadable, or malformed plist yields the template
    environment unchanged.
    """
    merged = _runtime_service_env()
    if plist_path is None:
        return merged
    try:
        existing = plistlib.loads(plist_path.read_bytes())
    except Exception:  # noqa: BLE001 - any read/parse failure falls back to the template
        return merged
    env = existing.get("EnvironmentVariables") if isinstance(existing, dict) else None
    if not isinstance(env, dict):
        return merged
    for key, value in env.items():
        if not isinstance(key, str) or key in merged:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            continue
        merged[key] = str(value)
    return merged


def _format_launchd_environment(env: dict[str, str]) -> str:
    from xml.sax.saxutils import escape

    return "".join(
        f"<key>{escape(key)}</key><string>{escape(value)}</string>" for key, value in env.items()
    )


def _launchd_runtime_environment(preserve_from: Path | None = None) -> str:
    return _format_launchd_environment(_preserved_service_environment(preserve_from))


def _launchctl_service_commands(plist_path: Path, *, force: bool) -> tuple[list[str], ...]:
    """Build launchctl commands without assuming Unix identity APIs on test hosts."""
    if not force:
        return (["launchctl", "unload", str(plist_path)], ["launchctl", "load", str(plist_path)])
    getuid = getattr(os, "getuid", None)
    if not callable(getuid):
        # The macOS installer is also exercised on Windows to validate plist
        # generation. There is no launchd GUI domain to address on that host.
        return ()
    domain = f"gui/{getuid()}"
    return (
        ["launchctl", "bootout", domain, str(plist_path)],
        ["launchctl", "bootstrap", domain, str(plist_path)],
    )


def _apply_launchd_service(plist_path: Path, content: str, *, force: bool) -> None:
    import plistlib

    from slowave.cli.services import launchd_pid, wait_for_process_exit

    label = plistlib.loads(content.encode("utf-8"))["Label"]
    for command in _launchctl_service_commands(plist_path, force=force):
        pid = None
        if command[1] in ("bootout", "unload") and callable(getattr(os, "getuid", None)):
            state = subprocess.run(
                ["launchctl", "print", f"gui/{os.getuid()}/{label}"],
                capture_output=True,
                text=True,
            )
            if state is not None and isinstance(state.stdout, str):
                pid = launchd_pid(state.stdout)
        subprocess.run(command, capture_output=True, check=command[1] not in ("bootout", "unload"))
        if pid is not None:
            wait_for_process_exit(pid)


def _systemd_executable(binary: str) -> str:
    escaped = binary.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{escaped}"'


def _systemd_runtime_environment() -> str:
    lines = []
    for key, value in _runtime_service_env().items():
        escaped = value.replace("%", "%%").replace('"', '\\"')
        lines.append(f'Environment="{key}={escaped}"')
    return "\n".join(lines)


def _windows_runtime_action(slowave_bin: str, arguments: str) -> tuple[str, str]:
    """Launch windowless Python directly, with an explicit runtime root."""
    environment = _runtime_service_env()
    pythonw = _find_pythonw()
    if pythonw:
        import shlex

        # Set the environment before importing slowave (including its log-path
        # setup). Keep pythonw as the scheduled process for its whole lifetime,
        # so IgnoreNew can suppress recovery ticks while it is running.
        bootstrap = (
            "import os,runpy,sys;"
            f"os.environ.update({environment!r});"
            f"sys.argv={['slowave', *shlex.split(arguments)]!r};"
            "runpy.run_module('slowave',run_name='__main__',alter_sys=True)"
        )
        return pythonw, subprocess.list2cmdline(["-c", bootstrap])

    # Custom installations without pythonw retain the console launcher fallback.
    command = (
        " ".join(f"$env:{key}='{_ps_squote(value)}';" for key, value in environment.items())
        + f" & '{_ps_squote(slowave_bin)}' {arguments}"
    )
    escaped_command = command.replace('"', '`"')
    return (
        "powershell.exe",
        f'-NoProfile -NonInteractive -WindowStyle Hidden -Command "{escaped_command}"',
    )


def _install_worker_macos(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    from xml.sax.saxutils import escape

    from slowave.core.paths import ensure_runtime_dirs, runtime_paths

    plist_dir = _home() / "Library" / "LaunchAgents"
    plist_path = plist_dir / "com.slowave.worker.plist"
    paths = runtime_paths()
    ensure_runtime_dirs(paths)
    content = _LAUNCHD_PLIST.format(
        bin=escape(slowave_bin),
        runtime_environment=_launchd_runtime_environment(preserve_from=plist_path),
        worker_log=escape(str(paths.logs_dir / "worker.log")),
        worker_err=escape(str(paths.logs_dir / "worker.err")),
    )
    if not force and plist_path.exists() and plist_path.read_text(encoding="utf-8") == content:
        return str(plist_path), False
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path.write_text(content, encoding="utf-8")
    try:
        _apply_launchd_service(plist_path, content, force=force)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(plist_path), True


def _install_worker_linux(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    from slowave.core.paths import runtime_paths

    xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
    svc_dir = Path(xdg) / "systemd" / "user"
    svc_path = svc_dir / "slowave-worker.service"
    content = _SYSTEMD_SERVICE.format(
        bin=_systemd_executable(slowave_bin), runtime_environment=_systemd_runtime_environment()
    )
    if not force and svc_path.exists() and svc_path.read_text(encoding="utf-8") == content:
        return str(svc_path), False
    svc_dir.mkdir(parents=True, exist_ok=True)
    svc_path.write_text(content, encoding="utf-8")
    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, check=True)
        subprocess.run(
            ["systemctl", "--user", "enable", "--now", "slowave-worker"],
            capture_output=True,
            check=True,
        )
        if force:
            subprocess.run(
                ["systemctl", "--user", "restart", "slowave-worker"],
                capture_output=True,
                check=True,
            )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(svc_path), True


def _find_pythonw() -> str | None:
    """Return the path to pythonw.exe (no-console Python launcher) on Windows.

    pythonw.exe lives in the same directory as python.exe and is shipped with
    every Python Windows installer.  Using it instead of slowave.EXE for the
    Task Scheduler action prevents a visible console window from opening.
    """
    import os as _os

    py_dir = _os.path.dirname(sys.executable)
    candidate = _os.path.join(py_dir, "pythonw.exe")
    if Path(candidate).exists():
        return candidate
    return None


# Description marker: bump the version to force re-registration of tasks
# created by older slowave versions (v3 launches pythonw directly).
_WINDOWS_TASK_MARKER = "Managed by slowave setup (v3)"


def _ps_squote(s: str) -> str:
    """Escape a string for a single-quoted PowerShell literal."""
    return s.replace("'", "''")


def _register_windows_task(
    task_name: str, execute: str, argument: str, *, force: bool = False
) -> tuple[bool, str]:
    """Register (or upgrade) a keep-alive Slowave task in Task Scheduler.

    Reliability settings (all absent from pre-v2 registrations):
    - -AllowStartIfOnBatteries / -DontStopIfGoingOnBatteries: the Task
      Scheduler DEFAULT is to skip the logon trigger on battery and kill the
      task when unplugging — the main reason services "never start" on laptops.
    - A second trigger repeating every 5 minutes indefinitely, with
      -MultipleInstances IgnoreNew: while the process runs, ticks are ignored;
      if it dies, the next tick relaunches it. This is the Windows equivalent
      of launchd KeepAlive / systemd Restart=always.

    Returns (ok, detail). Registration failures are surfaced with the
    PowerShell error text instead of being swallowed.
    """
    exe_q, arg_q, name_q = (
        _ps_squote(execute),
        _ps_squote(argument),
        _ps_squote(task_name),
    )

    # Task Scheduler's root namespace is machine-wide. Suffixing with the SID
    # gives each account its own task while permitting safe migration of its
    # former root-level registration.

    task_context = windows_task_context(task_name, include_legacy=True)

    # Idempotency: skip only when this account's task matches the current action.
    try:
        check = subprocess.run(
            [
                "powershell",
                "-NonInteractive",
                "-Command",
                task_context
                + "if ($currentTask) { $currentTask.Description + '|' + $currentTask.Actions[0].Execute + '|' + $currentTask.Actions[0].Arguments }",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        parts = check.stdout.strip().split("|")
        if (
            not force
            and len(parts) == 3
            and parts[0].strip() == _WINDOWS_TASK_MARKER
            and parts[1].strip().lower() == execute.lower()
            and parts[2].strip().lower() == argument.lower()
        ):
            return True, "already up-to-date"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, "powershell not available"

    ps = (
        "$ErrorActionPreference='Stop';"
        + task_context
        + "$oldTasks=@(); if ($legacyTask) { $oldTasks+=@($legacyTask) };"
        + "$currentTask=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue;"
        + "if ($currentTask) { $oldTasks+=@($currentTask) };"
        + "foreach ($old in $oldTasks) { Disable-ScheduledTask -InputObject $old | Out-Null;"
        + "Stop-ScheduledTask -InputObject $old;"
        + "$deadline=(Get-Date).AddSeconds(30);"
        + "while ((Get-ScheduledTask -TaskPath $old.TaskPath -TaskName $old.TaskName).State -eq 'Running') {"
        + "if ((Get-Date) -gt $deadline) { throw 'Task did not stop' };"
        + "Start-Sleep -Milliseconds 200 };"
        + "Unregister-ScheduledTask -InputObject $old -Confirm:$false };"
        + f"$a=New-ScheduledTaskAction -Execute '{exe_q}' -Argument '{arg_q}';"
        + "$logon=New-ScheduledTaskTrigger -AtLogOn;"
        + "$tick=New-ScheduledTaskTrigger -Once -At (Get-Date) "
        + "-RepetitionInterval (New-TimeSpan -Minutes 5) "
        + "-RepetitionDuration (New-TimeSpan -Days 3650);"
        + "$s=New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0 -RestartCount 3 "
        + "-RestartInterval (New-TimeSpan -Minutes 1) "
        + "-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
        + "-MultipleInstances IgnoreNew;"
        + "$p=New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited;"
        + f"Register-ScheduledTask -TaskName $taskName -Description '{_WINDOWS_TASK_MARKER}' "
        + "-Action $a -Trigger $logon,$tick -Settings $s -Principal $p -Force | Out-Null;"
        + "Enable-ScheduledTask -TaskName $taskName | Out-Null;"
        + "Start-ScheduledTask -TaskName $taskName"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NonInteractive", "-Command", ps],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False, "powershell not available"
    if result.returncode != 0:
        err = (result.stderr or result.stdout).strip().replace("\r\n", " ")
        return False, f"registration failed: {err[:400]}"
    return True, "registered and started"


def _install_worker_windows(slowave_bin: str, *, force: bool = False) -> tuple[bool, str]:
    """Register SlowaveWorker in Task Scheduler.

    Uses ``pythonw.exe -m slowave worker`` so the worker runs without opening a
    visible console window.  Falls back to ``slowave_bin`` if pythonw.exe is not
    found (rare custom installs without the no-console launcher).
    """
    execute, argument = _windows_runtime_action(slowave_bin, "worker --interval 300")
    return _register_windows_task(
        "SlowaveWorker", execute, argument, **({"force": True} if force else {})
    )


def _install_daemon_macos(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    """Install the HTTP MCP daemon as a launchd user agent (macOS)."""
    from xml.sax.saxutils import escape

    from slowave.core.paths import ensure_runtime_dirs, runtime_paths

    plist_dir = _home() / "Library" / "LaunchAgents"
    plist_path = plist_dir / "com.slowave.daemon.plist"
    paths = runtime_paths()
    ensure_runtime_dirs(paths)
    content = _LAUNCHD_DAEMON_PLIST.format(
        bin=escape(slowave_bin),
        runtime_environment=_launchd_runtime_environment(preserve_from=plist_path),
        daemon_log=escape(str(paths.logs_dir / "daemon.log")),
        daemon_err=escape(str(paths.logs_dir / "daemon.err")),
    )
    if not force and plist_path.exists() and plist_path.read_text(encoding="utf-8") == content:
        return str(plist_path), False
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path.write_text(content, encoding="utf-8")
    try:
        _apply_launchd_service(plist_path, content, force=force)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(plist_path), True


def _install_daemon_linux(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    """Install the HTTP MCP daemon as a systemd user service (Linux)."""
    from slowave.core.paths import runtime_paths

    xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
    svc_dir = Path(xdg) / "systemd" / "user"
    svc_path = svc_dir / "slowave-daemon.service"
    content = _SYSTEMD_DAEMON_SERVICE.format(
        bin=_systemd_executable(slowave_bin), runtime_environment=_systemd_runtime_environment()
    )
    if not force and svc_path.exists() and svc_path.read_text(encoding="utf-8") == content:
        return str(svc_path), False
    svc_dir.mkdir(parents=True, exist_ok=True)
    svc_path.write_text(content, encoding="utf-8")
    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, check=True)
        subprocess.run(
            ["systemctl", "--user", "enable", "--now", "slowave-daemon"],
            capture_output=True,
            check=True,
        )
        if force:
            subprocess.run(
                ["systemctl", "--user", "restart", "slowave-daemon"],
                capture_output=True,
                check=True,
            )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(svc_path), True


def _install_daemon_windows(slowave_bin: str, *, force: bool = False) -> tuple[bool, str]:
    """Register the HTTP MCP daemon as a Windows Scheduled Task.

    Uses ``pythonw.exe -m slowave serve start`` so the daemon runs without a
    visible console window (closing that window would kill the daemon).
    """
    execute, argument = _windows_runtime_action(slowave_bin, "serve start")
    return _register_windows_task(
        "SlowaveDaemon", execute, argument, **({"force": True} if force else {})
    )


# Task dispatch, cold imports and antivirus scanning can delay startup on any OS.
_DAEMON_HEALTH_TIMEOUT = DAEMON_HEALTH_TIMEOUT


def _verify_daemon_health(port: int, timeout: float = _DAEMON_HEALTH_TIMEOUT) -> bool:
    """Verify the same daemon identity and deadline used by start/restart."""
    return wait_for_daemon_health(port, timeout, require_retrieval_ready=True) is None


def _migrate_legacy_embeddings(
    view: Any,
    database: str,
    *,
    dry_run: bool,
    restart_after: bool,
    encoder: Any = None,
) -> None:
    """Move a database whose vectors came from another model into the current space.

    Search only reads the passage and procedure vectors that ``_prepare_search_vectors`` builds,
    but memory vectors, cue matching and neighbour expansion read the rest, and the stored
    vectors of an older model are the same width as the current ones, so they compare without
    error and match nothing useful. A database already in the current space is left untouched.
    """
    import sqlite3

    from slowave.storage import embedding_migration as migration
    from slowave.symbolic.bekko_encoder import model_available_offline
    from slowave.symbolic.encoder import TextEncoder

    if not Path(database).is_file():
        return
    conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        has_vectors = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schemas'"
            ).fetchone()
            and conn.execute("SELECT 1 FROM schemas WHERE embedding IS NOT NULL").fetchone()
        )
        if not has_vectors:
            return
        if dry_run and encoder is None and not model_available_offline():
            view.row("Embeddings", "ok", "checked for an older model when applied")
            return
        encoder = encoder or TextEncoder()
        if not migration.needs_migration(conn, encoder):
            return
    finally:
        conn.close()
    if dry_run:
        view.row("Embeddings", "warn", "stored by an older model; would be migrated")
        return

    from slowave.cli.backup import _default_backup_dir, run_backup
    from slowave.cli.services import control, require_stopped_runtime, stop_registered_services
    from slowave.storage.sqlite_db import SQLiteConfig, SQLiteDB

    stopped = stop_registered_services()
    require_stopped_runtime("Embedding migration")
    try:
        backup = run_backup(
            db_path=database,
            backup_dir=_default_backup_dir(),
            keep=0,
            label="pre-embedding-migration",
        )["backup_path"]
    except Exception as exc:
        raise click.ClickException(
            f"Embedding migration not started: the database could not be backed up ({exc}). "
            "Nothing was changed."
        ) from exc
    view.row("Embeddings", "warn", f"stored by an older model; backed up to {backup}")
    try:
        result = migration.migrate_embeddings(
            SQLiteDB(SQLiteConfig(path=database)),
            formation_encoder=encoder,
            search_encoder=encoder,
            prune_retired=True,
        )
    except Exception as exc:
        raise click.ClickException(
            f"Embedding migration failed: {exc}\n  Setup stopped before changing anything else "
            f"and Slowave stays stopped. The database as it was is saved at {backup}.\n"
            f"  To put it back, run: slowave restore {backup}"
        ) from exc
    view.row("Embeddings", "ok", f"{result['counts']['schemas']:,} memories migrated")
    if result["prune_error"]:
        view.row("Old vectors", "warn", f"not removed ({result['prune_error']})")
    if stopped and restart_after:
        control("start", tuple(stopped))


def _prepare_search_vectors(database: str, progress: Any = None) -> None:
    """Provision derived search state without holding a migration transaction."""
    from slowave.core.config import SlowaveConfig
    from slowave.core.engine import SlowaveEngine

    engine = SlowaveEngine(SlowaveConfig(db_path=database))
    try:
        result = engine.prepare_retrieval(
            progress=progress or (lambda message: _ok(message)),
            wait=True,
            timeout=_DAEMON_HEALTH_TIMEOUT,
        )
        if not result["ready"]:
            raise click.ClickException(
                f"Search preparation incomplete: {result.get('reason')}. Run slowave setup again."
            )
        if progress is None:
            _ok("Search embeddings ready")
    except Exception as exc:
        raise click.ClickException(
            f"Search preparation failed: {exc}. Run slowave setup again."
        ) from exc
    finally:
        engine.close()


def _build_summary(
    client: str,
    worker: bool,
    slowave_bin: str,
    specs: list[ClientSpec] | None = None,
    mcp_url: str = "http://127.0.0.1:8766/mcp",
) -> Summary:
    """Build a summary of changes without modifying any files."""
    summary = Summary()
    summary.add_binary("slowave", slowave_bin)

    for spec in _detected_clients(client) if specs is None else specs:
        mcp_file = spec.mcp_path()
        if not _is_client_detected(spec):
            continue

        cfg = (
            _read_toml(mcp_file)
            if spec.key == "codex"
            else _read_json(mcp_file, allow_empty=spec.key == "antigravity")
        )
        if spec.key == "claude-desktop":
            slowave_mcp_bin = _find_mcp_binary(slowave_bin)
            _, changed_mcp = _patch_mcp_servers_stdio(cfg, command=slowave_mcp_bin)
        elif spec.key == "opencode":
            cfg, changed_mcp_only = _patch_opencode_mcp(cfg, mcp_url)
            # Also check instructions registration
            _, changed_instructions = _patch_opencode_instructions(
                cfg, str(_opencode_instructions_path().resolve())
            )
            changed_mcp = changed_mcp_only or changed_instructions
        elif spec.key == "codex":
            _, changed_mcp = _patch_codex_mcp(cfg, mcp_url)
        elif spec.key == "antigravity":
            _, changed_mcp = _patch_antigravity_mcp(cfg, mcp_url)
        elif spec.key == "copilot":
            _, changed_mcp = _patch_copilot_mcp(cfg, mcp_url)
        elif spec.key == "pi":
            _, changed_mcp = _patch_pi_mcp(cfg, mcp_url)
        else:
            _, changed_mcp = _patch_mcp_servers(
                cfg,
                mcp_url,
                include_type=spec.key == "claude-code",
                use_sse=spec.key == "cline",
            )
        summary.add_change(
            Change(
                change_type=ChangeType.MCP_CONFIG,
                client=spec.label,
                status=ChangeStatus.UPDATE if changed_mcp else ChangeStatus.SKIP,
                path=str(mcp_file),
                description="MCP server configuration",
            )
        )
        if spec.lifecycle_path is not None:
            lc_file = spec.lifecycle_path()
            existing = lc_file.read_text(encoding="utf-8") if lc_file.exists() else ""
            needs_update = not _lifecycle_block_up_to_date(
                existing, _lifecycle_block(spec.lifecycle_agent)
            )
            summary.add_change(
                Change(
                    change_type=ChangeType.LIFECYCLE_BLOCK,
                    client=spec.label,
                    status=ChangeStatus.UPDATE if needs_update else ChangeStatus.SKIP,
                    path=str(lc_file),
                    description="Lifecycle instruction block",
                )
            )
        elif spec.manual_lifecycle and spec.manual_note:
            summary.add_manual_step(spec.manual_note)

    # Worker service
    if worker:
        if SYSTEM == "Darwin":
            from xml.sax.saxutils import escape

            from slowave.core.paths import runtime_paths

            plist_dir = _home() / "Library" / "LaunchAgents"
            plist_path = plist_dir / "com.slowave.worker.plist"
            paths = runtime_paths()
            plist_content = _LAUNCHD_PLIST.format(
                bin=escape(slowave_bin),
                runtime_environment=_launchd_runtime_environment(),
                worker_log=escape(str(paths.logs_dir / "worker.log")),
                worker_err=escape(str(paths.logs_dir / "worker.err")),
            )
            changed = not (
                plist_path.exists() and plist_path.read_text(encoding="utf-8") == plist_content
            )
            status = ChangeStatus.UPDATE if changed else ChangeStatus.SKIP
            summary.add_change(
                Change(
                    change_type=ChangeType.WORKER_SERVICE,
                    client="macOS",
                    status=status,
                    path=str(plist_path),
                    description="launchd service",
                )
            )
        elif SYSTEM == "Linux":
            xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
            svc_path = Path(xdg) / "systemd" / "user" / "slowave-worker.service"
            svc_content = _SYSTEMD_SERVICE.format(
                bin=_systemd_executable(slowave_bin),
                runtime_environment=_systemd_runtime_environment(),
            )
            changed = not (
                svc_path.exists() and svc_path.read_text(encoding="utf-8") == svc_content
            )
            status = ChangeStatus.UPDATE if changed else ChangeStatus.SKIP
            summary.add_change(
                Change(
                    change_type=ChangeType.WORKER_SERVICE,
                    client="Linux",
                    status=status,
                    path=str(svc_path),
                    description="systemd service",
                )
            )
        elif SYSTEM == "Windows":
            # Check if the task already exists with the current binary

            task_exists = False
            try:
                check = subprocess.run(
                    [
                        "powershell",
                        "-NonInteractive",
                        "-Command",
                        windows_task_context("SlowaveWorker")
                        + "if ($currentTask) { $currentTask.Actions[0].Execute }",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                existing_exe = check.stdout.strip()
                task_exists = bool(existing_exe and existing_exe.lower() == slowave_bin.lower())
            except FileNotFoundError:
                pass
            status = ChangeStatus.SKIP if task_exists else ChangeStatus.UPDATE
            summary.add_change(
                Change(
                    change_type=ChangeType.WORKER_SERVICE,
                    client="Windows",
                    status=status,
                    path="Task Scheduler",
                    description="SlowaveWorker task",
                )
            )

    return summary


# Output helpers
# ---------------------------------------------------------------------------


def _ok(msg: str) -> None:
    click.echo(style(f"  {glyph('ok')}  {msg}", detect_caps(), fg="green"))


def _skip(msg: str) -> None:
    click.echo(style(f"  {glyph('skip')}  {msg}", detect_caps(), dim=True))


def _warn(msg: str) -> None:
    click.echo(style(f"  {glyph('warn')}  {msg}", detect_caps(), fg="yellow"))


def _err(msg: str) -> None:
    click.echo(style(f"  {glyph('fail')}  {msg}", detect_caps(), fg="red"))


def _section(title: str) -> None:
    click.echo(f"\n{style(title, detect_caps(), bold=True)}")


_SERVICE_PLATFORM_LABEL = {
    "Darwin": "launchd",
    "Linux": "systemd user service",
    "Windows": "Task Scheduler",
}


def _apply_service(view: Any, kind: str, label: str, slowave_bin: str, dry_run: bool) -> None:
    """Install or reapply one managed service and render a single row for it."""
    mechanism = _SERVICE_PLATFORM_LABEL.get(SYSTEM)
    if mechanism is None:
        view.row(label, "warn", f"unsupported platform '{SYSTEM}'")
        return
    if dry_run:
        view.row(label, "ok", "would be installed", note=mechanism)
        return
    suffix_by_system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}
    installer = globals()[f"_install_{kind}_{suffix_by_system[SYSTEM]}"]
    if SYSTEM == "Windows":
        if kind == "backup":
            task, _ = installer(slowave_bin, force=True)
            view.row(label, "ok", "installed", note=f"{mechanism}: {task}")
            return
        ok, detail = installer(slowave_bin, force=True)
        if not ok:
            task_name = "SlowaveDaemon" if kind == "daemon" else "SlowaveWorker"
            sid = "-<current-user-SID>" if kind == "daemon" else ""
            raise click.ClickException(f"Task Scheduler task {task_name}{sid}: {detail}")
        view.row(label, "ok", "installed", note=f"{mechanism}: {detail}")
        return
    path, changed = installer(slowave_bin, force=True)
    view.row(label, "ok", "installed" if changed else "up to date", note=f"{mechanism}: {path}")


# ---------------------------------------------------------------------------
# `slowave setup` Click command
# ---------------------------------------------------------------------------


@click.command("setup")
@click.option(
    "--client",
    type=click.Choice(
        [spec.key for spec in _clients()] + ["all"],
        case_sensitive=False,
    ),
    default="all",
    show_default=True,
    help="Which client(s) to configure.",
)
@click.option(
    "--worker/--no-worker",
    default=True,
    show_default=True,
    help="Install/reapply daemon, worker, and backup user services; --no-worker skips all three.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Explicitly reapply client configuration. Services are always reapplied and restarted.",
)
@click.option("--dry-run", is_flag=True, help="Preview changes without writing any files.")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable JSON output.")
@click.option("--verbose", is_flag=True, help="Show file paths and service mechanisms.")
def setup_cmd(
    client: str,
    worker: bool,
    dry_run: bool,
    as_json: bool = False,
    force: bool = False,
    verbose: bool = False,
) -> None:
    """One-command post-install wiring for Claude Code, Copilot CLI, Codex, Cursor, OpenCode, Antigravity, Windsurf, Cline, Pi, and Claude Desktop.

    Configures every detected client to connect to the Slowave HTTP MCP daemon
    at http://127.0.0.1:8766/mcp.  The daemon and background worker start
    automatically as system services — no manual steps needed.

    Automates MCP config, lifecycle instruction injection, and the daemon +
    worker services. Services are reapplied and restarted on each run.

    \b
    Examples:
      slowave setup                       # wire everything
      slowave setup --client cline        # Cline only
      slowave setup --no-worker           # skip service install
      slowave setup --dry-run             # preview without writing
      slowave setup --force               # reapply configuration and services
    """
    from slowave import __version__
    from slowave.cli.setup_output import SetupView

    global _BACKUP_QUIET
    _BACKUP_QUIET = True
    _BACKUP_LOG.clear()
    view = SetupView(verbose=verbose)
    view.banner(
        __version__, "Memory for AI coding agents", link="https://github.com/mrsalty/slowave"
    )
    if dry_run:
        view.notice("Dry run: no files will be changed.")

    # Migration must be offered before services can populate the new
    # root; once populated, the migration command intentionally refuses to merge.
    from slowave.cli.migrate_data import (
        _destination_is_empty,
        execute_migration,
        plan_migration,
    )

    migration = plan_migration()
    has_runtime_override = "SLOWAVE_HOME" in os.environ or "SLOWAVE_DB" in os.environ
    if (
        not has_runtime_override
        and migration.needed
        and _destination_is_empty(migration.destination_root)
    ):
        view.group("Legacy data")
        if dry_run:
            view.row(
                "Migration",
                "ok",
                "would be offered",
                note=f"{migration.source_root} {glyph('arrow')} {migration.destination_root}",
            )
        elif click.confirm(
            f"  Migrate legacy data from {migration.source_root} to "
            f"{migration.destination_root} now?",
            default=True,
        ):
            execute_migration(migration)
            view.row("Migration", "ok", "done; source kept for rollback")
        else:
            raise click.ClickException(
                "Setup stopped before creating the new runtime root. Run "
                "'slowave migrate-data', then run setup again."
            )

    from slowave.core.paths import assign_daemon_port, daemon_port, runtime_paths

    paths = runtime_paths()
    selected_daemon_port = daemon_port(paths) if dry_run else assign_daemon_port(paths)
    mcp_url = f"http://127.0.0.1:{selected_daemon_port}/mcp"
    slowave_bin = _find_slowave_binary()
    detected_specs = _detected_clients(client)

    # Plan: decide what would change, then ask once before touching anything.
    summary = _build_summary(client, worker, slowave_bin, detected_specs, mcp_url=mcp_url)
    if force:
        for change in summary.changes:
            if change.status == ChangeStatus.SKIP:
                change.status = ChangeStatus.UPDATE
    changed_labels = {c.client for c in summary.changes if c.status != ChangeStatus.SKIP}

    view.group("Detected")
    if detected_specs:
        view.row("Clients", "ok", ", ".join(spec.label for spec in detected_specs))
    else:
        view.row("Clients", "warn", "none found; services only")
    view.row("MCP endpoint", "ok", mcp_url)

    if not dry_run:
        if not force and not worker and not summary.has_changes():
            view.success("Everything already configured. Nothing to do.")
            sys.exit(0)
        if not click.confirm(
            (
                "\n  Apply configuration and restart managed services?"
                if worker
                else "\n  Configure detected clients?"
            ),
            default=True,
        ):
            click.echo(click.style("\n  Setup cancelled.", fg="yellow"))
            sys.exit(0)

    verb_updated = "would update" if dry_run else "updated"

    view.group("Preparing retrieval")
    if dry_run:
        _migrate_legacy_embeddings(view, str(paths.database), dry_run=True, restart_after=False)
        view.row("Search index", "ok", "would be prepared")
    else:
        paths.root.mkdir(parents=True, exist_ok=True)
        _migrate_legacy_embeddings(
            view, str(paths.database), dry_run=False, restart_after=not worker
        )
        counts: dict[str, int] = {}

        def _on_progress(message: str) -> None:
            match = re.search(r"for (\d+) (memories|procedures)", message)
            if match and int(match.group(1)) > 0:
                counts[match.group(2)] = int(match.group(1))

        _prepare_search_vectors(str(paths.database), progress=_on_progress)
        view.row("Search models", "ok", "loaded")
        if "memories" in counts:
            view.row("Memories", "ok", f"{counts['memories']:,} indexed")
        if "procedures" in counts:
            view.row("Procedures", "ok", f"{counts['procedures']:,} indexed")

    # Clients (shared spec registry with format-specific patchers)
    view.group("Connecting clients")
    restart_specs: list[ClientSpec] = []
    for spec in detected_specs:
        mcp_file = spec.mcp_path()

        # Skip if the config directory doesn't exist and client marks require_dir_exists
        if not _is_client_detected(spec):
            continue

        if spec.key == "codex":
            cfg = _read_toml(mcp_file)
            cfg, mcp_changed = _patch_codex_mcp(cfg, mcp_url)
            changed = mcp_changed or force
            if changed and not dry_run:
                _write_toml(mcp_file, cfg)
        else:
            cfg = _read_json(mcp_file, allow_empty=spec.key == "antigravity")
            if spec.key == "claude-desktop":
                slowave_mcp_bin = _find_mcp_binary(slowave_bin)
                cfg, mcp_changed = _patch_mcp_servers_stdio(cfg, command=slowave_mcp_bin)
            elif spec.key == "opencode":
                cfg, mcp_only = _patch_opencode_mcp(cfg, mcp_url)
                # Also register the instructions file in the config
                instructions_path = str(_opencode_instructions_path().resolve())
                cfg, instructions_changed = _patch_opencode_instructions(cfg, instructions_path)
                mcp_changed = mcp_only or instructions_changed
            elif spec.key == "antigravity":
                cfg, mcp_changed = _patch_antigravity_mcp(cfg, mcp_url)
            elif spec.key == "copilot":
                cfg, mcp_changed = _patch_copilot_mcp(cfg, mcp_url)
            elif spec.key == "pi":
                cfg, mcp_changed = _patch_pi_mcp(cfg, mcp_url)
            else:
                cfg, mcp_changed = _patch_mcp_servers(
                    cfg,
                    mcp_url,
                    include_type=spec.key == "claude-code",
                    use_sse=spec.key == "cline",
                )
            changed = mcp_changed or force
            if changed and not dry_run:
                _write_json(mcp_file, cfg)

        # Lifecycle block: auto-inject, or flag a manual step.
        lifecycle_changed = False
        lifecycle_file: Path | None = None
        if spec.lifecycle_path is not None:
            lifecycle_file = spec.lifecycle_path()
            block = _lifecycle_block(spec.lifecycle_agent)
            if dry_run:
                existing = (
                    lifecycle_file.read_text(encoding="utf-8", errors="ignore")
                    if lifecycle_file.exists()
                    else ""
                )
                lifecycle_changed = force or not _lifecycle_block_up_to_date(existing, block)
            else:
                lifecycle_changed = _inject_block(lifecycle_file, block, force=force)

        notes = [f"MCP config  {mcp_file}"]
        if lifecycle_file is not None:
            notes.append(f"Instructions  {lifecycle_file}")
        note = "\n      ".join(notes)

        touched = [
            name
            for name, did in (("MCP config", changed), ("instructions", lifecycle_changed))
            if did
        ]
        if touched:
            view.row(spec.label, "ok", f"{verb_updated} ({', '.join(touched)})", note=note)
            restart_specs.append(spec)
        elif spec.manual_lifecycle and spec.manual_note:
            view.row(spec.label, "skip", f"up to date {glyph('dot')} add rules manually", note=note)
        else:
            view.row(spec.label, "skip", "up to date", note=note)

    # Services. Reconcile running code even when definitions are unchanged.
    view.group("Starting services")
    if worker:
        _apply_service(view, "daemon", "Memory daemon", slowave_bin, dry_run)
        _apply_service(view, "worker", "Background worker", slowave_bin, dry_run)
        _apply_service(view, "backup", "Daily backup", slowave_bin, dry_run)
        if not dry_run:
            if _verify_daemon_health(selected_daemon_port):
                view.row("Health check", "ok", f"daemon responding on :{selected_daemon_port}")
            else:
                raise click.ClickException(
                    f"Daemon did not respond with the installed version on http://127.0.0.1:{selected_daemon_port}/health "
                    f"within {_DAEMON_HEALTH_TIMEOUT:g}s. Service registrations were applied; "
                    "the daemon may still be starting. Run slowave status --services and "
                    "slowave doctor before retrying slowave start; see docs/troubleshooting.md."
                )
    else:
        view.row("Services", "skip", "skipped (--no-worker)")

    _BACKUP_QUIET = False
    if _BACKUP_LOG and not dry_run:
        view.line(
            f"Previous versions of {len(_BACKUP_LOG)} edited file"
            f"{'s' if len(_BACKUP_LOG) != 1 else ''} were saved as *.bak.<timestamp>.",
            dim=True,
        )
        if verbose:
            for bak in _BACKUP_LOG:
                view.line(str(bak), dim=True, indent=4)

    if dry_run:
        pending = len(changed_labels)
        view.success(
            f"Dry run complete. {pending} change{'s' if pending != 1 else ''} would be applied."
        )
    else:
        view.success("Setup complete.")
        if restart_specs:
            names = ", ".join(spec.label for spec in restart_specs)
            view.line(f"Restart {names} to pick up the new configuration.", dim=True, indent=2)
        mark_setup_done()
    steps = [
        ("slowave doctor", "verify your install"),
        ("slowave dashboard", "explore your memory"),
    ]
    if dry_run:
        steps.insert(0, ("slowave setup", "apply these changes"))
    view.next_steps(steps)


# ---------------------------------------------------------------------------
# Backup service templates
# ---------------------------------------------------------------------------

_LAUNCHD_BACKUP_PLIST = """\
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key><string>com.slowave.backup</string>
    <key>EnvironmentVariables</key>
    <dict>{runtime_environment}</dict>
    <key>ProgramArguments</key>
    <array>
      <string>{bin}</string>
      <string>backup</string>
    </array>
    <key>StartCalendarInterval</key>
    <dict>
      <key>Hour</key><integer>3</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <key>StandardOutPath</key><string>{backup_log}</string>
    <key>StandardErrorPath</key><string>{backup_err}</string>
  </dict>
</plist>
"""

_SYSTEMD_BACKUP_SERVICE = """\
[Unit]
Description=Slowave daily database backup

[Service]
Type=oneshot
{runtime_environment}
ExecStart={bin} backup
"""

_SYSTEMD_BACKUP_TIMER = """\
[Unit]
Description=Daily Slowave database backup timer

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
"""


def _install_backup_macos(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    """Install the daily database backup as a launchd user agent (macOS).

    Uses StartCalendarInterval to run once per day at 03:00.
    """
    from xml.sax.saxutils import escape

    from slowave.core.paths import ensure_runtime_dirs, runtime_paths

    plist_dir = _home() / "Library" / "LaunchAgents"
    plist_path = plist_dir / "com.slowave.backup.plist"
    paths = runtime_paths()
    ensure_runtime_dirs(paths)
    content = _LAUNCHD_BACKUP_PLIST.format(
        bin=escape(slowave_bin),
        runtime_environment=_launchd_runtime_environment(preserve_from=plist_path),
        backup_log=escape(str(paths.logs_dir / "backup.log")),
        backup_err=escape(str(paths.logs_dir / "backup.err")),
    )
    if not force and plist_path.exists() and plist_path.read_text(encoding="utf-8") == content:
        return str(plist_path), False
    plist_dir.mkdir(parents=True, exist_ok=True)
    plist_path.write_text(content, encoding="utf-8")
    try:
        _apply_launchd_service(plist_path, content, force=force)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(plist_path), True


def _install_backup_linux(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    """Install the daily database backup as a systemd timer + oneshot service (Linux)."""
    from slowave.core.paths import runtime_paths

    xdg = os.environ.get("XDG_CONFIG_HOME", str(_home() / ".config"))
    svc_dir = Path(xdg) / "systemd" / "user"
    svc_path = svc_dir / "slowave-backup.service"
    timer_path = svc_dir / "slowave-backup.timer"
    svc_content = _SYSTEMD_BACKUP_SERVICE.format(
        bin=_systemd_executable(slowave_bin), runtime_environment=_systemd_runtime_environment()
    )
    timer_content = _SYSTEMD_BACKUP_TIMER
    svc_changed = not svc_path.exists() or svc_path.read_text(encoding="utf-8") != svc_content
    timer_changed = (
        not timer_path.exists() or timer_path.read_text(encoding="utf-8") != timer_content
    )
    if not force and not svc_changed and not timer_changed:
        return str(timer_path), False
    svc_dir.mkdir(parents=True, exist_ok=True)
    svc_path.write_text(svc_content, encoding="utf-8")
    timer_path.write_text(timer_content, encoding="utf-8")
    try:
        subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, check=True)
        subprocess.run(
            ["systemctl", "--user", "enable", "--now", "slowave-backup.timer"],
            capture_output=True,
            check=True,
        )
        if force:
            subprocess.run(
                ["systemctl", "--user", "restart", "slowave-backup.timer"],
                capture_output=True,
                check=True,
            )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"Could not apply service: {exc}. Run slowave doctor.") from exc
    return str(timer_path), True


def _install_backup_windows(slowave_bin: str, *, force: bool = False) -> tuple[str, bool]:
    """Register a daily database backup as a Windows Scheduled Task."""
    task_name = "SlowaveBackup"
    execute, argument = _windows_runtime_action(slowave_bin, "backup")

    task_context = windows_task_context(task_name, include_legacy=True)
    already_registered = False
    try:
        check = subprocess.run(
            [
                "powershell",
                "-NonInteractive",
                "-Command",
                task_context
                + "if ($currentTask) { $currentTask.Actions[0].Execute + '|' + $currentTask.Actions[0].Arguments }",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        existing = check.stdout.strip()
        if existing:
            existing_exe, _, existing_args = existing.partition("|")
            if (
                existing_exe.strip().lower() == execute.lower()
                and existing_args.strip().lower() == argument.lower()
            ):
                already_registered = True
    except FileNotFoundError:
        pass

    if already_registered and not force:
        return f"{task_name}-<current-user-SID>", False

    # Daily trigger at 03:00
    ps = (
        "$ErrorActionPreference='Stop';"
        + task_context
        + "$oldTasks=@(); if ($legacyTask) { $oldTasks+=@($legacyTask) };"
        + "$currentTask=Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue;"
        + "if ($currentTask) { $oldTasks+=@($currentTask) };"
        + "foreach ($old in $oldTasks) { Disable-ScheduledTask -InputObject $old | Out-Null;"
        + "Stop-ScheduledTask -InputObject $old;"
        + "$deadline=(Get-Date).AddSeconds(30);"
        + "while ((Get-ScheduledTask -TaskPath $old.TaskPath -TaskName $old.TaskName).State -eq 'Running') {"
        + "if ((Get-Date) -gt $deadline) { throw 'Task did not stop' };"
        + "Start-Sleep -Milliseconds 200 };"
        + "Unregister-ScheduledTask -InputObject $old -Confirm:$false };"
        + f"$a=New-ScheduledTaskAction -Execute '{_ps_squote(execute)}' "
        f"-Argument '{_ps_squote(argument)}';"
        f"$t=New-ScheduledTaskTrigger -Daily -At 03:00;"
        f"$s=New-ScheduledTaskSettingsSet -ExecutionTimeLimit 0;"
        f"$p=New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited;"
        "Register-ScheduledTask -TaskName $taskName -Action $a -Trigger $t -Settings $s "
        "-Principal $p -Force | Out-Null;"
        "Enable-ScheduledTask -TaskName $taskName | Out-Null"
    )
    try:
        subprocess.run(
            ["powershell", "-NonInteractive", "-Command", ps],
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise click.ClickException(
            f"Could not apply backup task: {exc}. Run slowave doctor."
        ) from exc
    return f"{task_name}-<current-user-SID>", True
