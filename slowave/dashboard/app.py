"""Local Slowave dashboard.

Dependency-free at runtime: stdlib HTTP server + SQLite read APIs + packaged
React UI assets.
The dashboard is local-only by default. Its optional mutating actions provide
explicit, previewed hard deletion of memories and procedures.
"""

from __future__ import annotations

import json
import mimetypes
import os
import re
import sqlite3
import statistics
import subprocess
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from slowave import __version__
from slowave.dashboard.clients import client_info, schema_clients, session_clients
from slowave.dashboard.metrics import (
    MEMORY_ASSESSMENTS,
    activity_bucket_seconds,
    assessed,
    bounds,
    complete_request_sql,
    delivered_sql,
    history,
    occasions,
    projection,
)
from slowave.dashboard.metrics import reuse as reuse_metrics
from slowave.lifecycle import LIFECYCLE_VERSION
from slowave.mcp.activation_catalog import DEFAULT_MEMORY_PAGE_SIZE

VALID_SCHEMA_STATUSES = (
    "active",
    "needs_review",
    "stale",
    "archived",
)
# Contradiction and supersession are client-feedback lifecycle decisions. The
# dashboard displays their resulting statuses; geometry only reports topical
# association (``relates_to``), the sole content-relation type.
# VALID_RELATIONS comment. Kept in sync here since the dashboard is a standalone
# stdlib server with its own copy of this list.
VALID_SCHEMA_RELATIONS = ("relates_to",)

# Dashboard wordmark, copied into the package-owned static output so installed
# wheels do not depend on the repository checkout or current working directory.
_WORDMARK_RELATIVE = Path("img") / "slowave-logo-text-small.jpeg"

_ACTIVITY_SUMMARY_CACHE: dict[tuple[str, str, tuple[Any, ...]], tuple[float, dict[str, int]]] = {}
_ACTIVITY_SUMMARY_CACHE_LOCK = threading.Lock()
_ACTIVITY_SUMMARY_CACHE_TTL = 5.0
_STATIC_DIR = Path(__file__).with_name("static")
_WORDMARK_PATH: Path = _STATIC_DIR / _WORDMARK_RELATIVE
_ICON_PATH: Path = _STATIC_DIR / "img" / "slowave-logo-small.jpeg"

_PRODUCT_LIST_ROUTES = {
    "/",
    "/memory",
    "/retrieval",
    "/procedures",
    "/activity",
    "/sessions",
    "/diagnostics",
    "/graph",
    "/docs",
}
_PRODUCT_DETAIL_ROUTE = re.compile(r"^/(memory|retrieval|procedures|activity|sessions)/[^/]+$")
# Schema routes must be exact.  In particular, an action suffix such as
# ``/delete-preview`` is not a schema id and must never reach ``int()`` in the
# generic detail handler.
_SCHEMA_DELETE_PREVIEW_ROUTE = re.compile(
    r"^/api/schemas/(?:sch_)?(?P<schema_id>\d+)/delete-preview$"
)
_SCHEMA_DETAIL_ROUTE = re.compile(r"^/api/schemas/(?:sch_)?(?P<schema_id>\d+)$")


def _is_product_route(path: str) -> bool:
    """Return whether *path* is an explicitly supported React product route."""

    return path in _PRODUCT_LIST_ROUTES or bool(_PRODUCT_DETAIL_ROUTE.fullmatch(path))


def run_dashboard(
    *,
    db_path: str,
    host: str = "127.0.0.1",
    port: int = 8765,
    refresh_ms: int = 2000,
    allow_actions: bool = True,
    open_browser: bool = True,
) -> None:
    """Run the local dashboard HTTP server."""
    import sys as _sys

    db_path = os.path.abspath(os.path.expanduser(db_path))
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "WARNING: slowave dashboard is intended for localhost use; "
            f"binding to {host!r} may expose private memories on your network.",
            flush=True,
        )

    if os.path.exists(db_path):
        # Additive schema first so no query ever meets a pre-migration database;
        # the session-log backfill then runs in the background.
        try:
            from slowave.storage import session_events

            session_events.ensure_schema(db_path).close()
            session_events.start_backfill_thread(db_path)
        except Exception as exc:  # the dashboard must still start (e.g. read-only DB)
            print(f"warning: could not prepare session log ({exc})", flush=True)

    handler = _make_handler(
        db_path=db_path,
        refresh_ms=int(refresh_ms),
        allow_actions=bool(allow_actions),
    )
    try:
        server = ThreadingHTTPServer((host, int(port)), handler)
    except OSError as exc:
        if exc.errno == 48 or exc.errno == 98:  # EADDRINUSE (macOS=48, Linux=98)
            print(
                f"\n✗  Port {port} is already in use.\n"
                f"   Another slowave dashboard may already be running.\n"
                f"   Open http://{host}:{port} in your browser, or stop it first:\n"
                f"     pkill -f 'slowave dashboard'\n"
                f"   Then re-run: slowave dashboard",
                flush=True,
            )
            _sys.exit(1)
        raise
    url = f"http://{host}:{int(port)}"
    print(f"slowave dashboard: {url}", flush=True)
    print(f"db: {db_path}", flush=True)
    print("Press Ctrl-C to stop.", flush=True)
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nslowave dashboard: stopping", flush=True)
    finally:
        server.server_close()


def _make_handler(*, db_path: str, refresh_ms: int, allow_actions: bool):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "slowave-dashboard/0.2"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            qs = parse_qs(parsed.query)
            try:
                if _is_product_route(path):
                    if (_STATIC_DIR / "index.html").is_file():
                        self._send_static("/index.html")
                    else:
                        self._send_html(render_index_html())
                elif path == "/api/home":
                    self._send_json(_home_payload(db_path, qs))
                elif path == "/api/scopes":
                    self._send_json(_scopes_payload(db_path))
                elif path == "/api/status":
                    self._send_json(_status_payload(db_path))
                elif path == "/api/daemon":
                    self._send_json(_daemon_health())
                elif path == "/api/pulse":
                    self._send_json(_pulse_payload(db_path, qs))
                elif path == "/api/histogram":
                    self._send_json(_histogram_payload(db_path, qs))
                elif path == "/api/db/health":
                    self._send_json(_db_health(db_path))
                elif path == "/api/schemas":
                    self._send_json(_schemas_payload(db_path, qs))
                elif path == "/api/retrievals":
                    self._send_json(_retrievals_payload(db_path, qs))
                elif path.startswith("/api/retrievals/"):
                    self._send_json(_retrieval_detail(db_path, unquote(path.split("/")[-1])))
                elif path in ("/api/activity", "/api/sessions"):
                    self._send_json(_activity_payload(db_path, qs))
                elif path.startswith("/api/sessions/") and path.endswith("/events"):
                    self._send_json(
                        _session_events_payload(db_path, unquote(path.split("/")[-2]), qs)
                    )
                elif path.startswith(("/api/activity/", "/api/sessions/")) and not path.endswith(
                    "/timeline"
                ):
                    self._send_json(_activity_detail(db_path, unquote(path.split("/")[-1])))
                elif path.startswith("/api/procedures/") and path.endswith("/delete-preview"):
                    self._send_json(
                        _procedure_delete_preview(db_path, unquote(path.split("/")[-2]))
                    )
                elif path.startswith("/api/procedures/"):
                    self._send_json(_procedure_detail(db_path, unquote(path.split("/")[-1])))
                elif path == "/api/graph/schemas":
                    self._send_json(_schema_graph_payload(db_path, qs))
                elif schema_preview_match := _SCHEMA_DELETE_PREVIEW_ROUTE.fullmatch(path):
                    self._send_json(
                        _schema_delete_preview(db_path, int(schema_preview_match["schema_id"]))
                    )
                elif schema_detail_match := _SCHEMA_DETAIL_ROUTE.fullmatch(path):
                    self._send_json(_schema_detail(db_path, int(schema_detail_match["schema_id"])))
                elif path == "/api/worker/runs":
                    self._send_json(_worker_runs_payload(db_path, qs))
                elif path == "/api/generalization":
                    self._send_json(_generalization_payload(db_path))
                elif path == "/api/episodes":
                    self._send_json(_episodes_payload(db_path, qs))
                elif path == "/api/procedures":
                    self._send_json(_procedures_payload(db_path, qs))
                elif path == "/api/procedural-memory":
                    self._send_json(_procedural_memory_payload(db_path, qs))
                elif path == "/api/prototypes":
                    self._send_json(_prototypes_payload(db_path, qs))
                elif path.startswith("/api/prototypes/") and path.endswith("/members"):
                    proto_id = int(path.split("/")[-2])
                    self._send_json(_prototype_members(db_path, proto_id))
                elif path.startswith("/api/sessions/") and path.endswith("/timeline"):
                    session_id = path.split("/")[-2]
                    self._send_json(_session_timeline(db_path, session_id))
                elif path.startswith("/api/events/"):
                    event_id = int(path.split("/")[-1])
                    self._send_json(_event_detail(db_path, event_id))
                elif path == "/api/debug/graph":
                    self._send_json(_graph_health_payload(db_path))
                elif path == "/img/slowave-logo-text-small.jpeg":
                    self._send_file(_WORDMARK_PATH, "image/jpeg")
                elif path == "/img/slowave-logo-small.jpeg":
                    self._send_file(_ICON_PATH, "image/jpeg")
                elif path.startswith(("/assets/", "/img/clients/")) or path in {"/favicon.svg"}:
                    self._send_static(path)
                else:
                    self._send_json(
                        {"error": "not found", "path": path},
                        status=HTTPStatus.NOT_FOUND,
                    )
            except ValueError as e:
                # Malformed input (a non-numeric id/limit/offset in the path or
                # query string) is a client error, not a server bug -- and
                # str(ValueError) is already a clean message ("invalid literal
                # for int() with base 10: 'abc'"), safe to return as-is (no
                # traceback, unlike the bare `except Exception` below).
                self._send_json({"error": f"invalid request: {e}"}, status=HTTPStatus.BAD_REQUEST)
            except Exception as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_POST(self) -> None:  # noqa: N802
            if not allow_actions:
                self._send_json(
                    {"error": "mutating actions disabled for this dashboard instance"},
                    status=HTTPStatus.FORBIDDEN,
                )
                return
            parsed = urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path.startswith("/api/schemas/") and path.endswith("/delete"):
                    schema_id = int(path.split("/")[-2])
                    self._send_json(_delete_schema_action(db_path, schema_id))
                elif path.startswith("/api/procedures/") and path.endswith("/delete"):
                    self._send_json(_delete_procedure_action(db_path, unquote(path.split("/")[-2])))
                else:
                    self._send_json(
                        {"error": "not found", "path": path},
                        status=HTTPStatus.NOT_FOUND,
                    )
            except ValueError as e:
                self._send_json({"error": f"invalid request: {e}"}, status=HTTPStatus.BAD_REQUEST)
            except Exception as e:
                self._send_json({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def _send_html(self, html: str) -> None:
            html = html.replace("__REFRESH_MS__", str(refresh_ms)).replace(
                "__ALLOW_ACTIONS__", "true" if allow_actions else "false"
            )
            html = html.replace("__SLOWAVE_VERSION__", __version__)
            html = html.replace("__LIFECYCLE_VERSION__", LIFECYCLE_VERSION)
            data = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_static(self, request_path: str) -> None:
            """Serve only files below the package-owned Vite output directory."""
            relative = unquote(request_path).lstrip("/")
            if ".." in Path(relative).parts:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            root = _STATIC_DIR.resolve()
            candidate = (root / relative).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            if not candidate.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            content_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
            if candidate.name == "index.html":
                html = candidate.read_text(encoding="utf-8")
                html = html.replace("__REFRESH_MS__", str(refresh_ms)).replace(
                    "__ALLOW_ACTIONS__", "true" if allow_actions else "false"
                )
                html = html.replace("__SLOWAVE_VERSION__", __version__)
                html = html.replace("__LIFECYCLE_VERSION__", LIFECYCLE_VERSION)
                data = html.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            else:
                data = candidate.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header(
                "Cache-Control",
                (
                    "no-store"
                    if candidate.name == "index.html"
                    else (
                        "public, max-age=86400"
                        if relative.startswith("img/clients/")
                        else "public, max-age=31536000, immutable"
                    )
                ),
            )
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, *, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, file_path: Path, content_type: str) -> None:
            try:
                data = file_path.read_bytes()
            except OSError:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return DashboardHandler


def _connect(db_path: str) -> sqlite3.Connection:
    # Wait for a writer (MCP daemon, backfill, consolidation) like the daemon
    # does instead of failing instantly with "database is locked".
    conn = sqlite3.connect(db_path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA foreign_keys = ON")
    # SQLite performance pragmas: WAL mode allows concurrent readers while a writer is active
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=-65536")  # 64MB page cache
    conn.execute("PRAGMA temp_store=MEMORY")
    return conn


def _latest_accepted_feedback_sql(alias: str = "f") -> str:
    """Latest accepted row per retrieval/target; rejected refinements are ignored.

    Use the learning projection's (created_at, rowid) ordering, retaining
    independent observations from different retrievals and full audit history.
    """
    return (
        f"{alias}.status = 'accepted' AND NOT EXISTS ("
        "SELECT 1 FROM feedback_events newer "
        f"WHERE newer.retrieval_id = {alias}.retrieval_id "
        f"AND newer.target_kind = {alias}.target_kind "
        f"AND newer.target_id = {alias}.target_id "
        "AND newer.status = 'accepted' "
        f"AND (newer.created_at > {alias}.created_at OR "
        f"(newer.created_at = {alias}.created_at AND newer.rowid > {alias}.rowid)))"
    )


def _table_count(conn: sqlite3.Connection, table: str) -> int:
    try:
        row = conn.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"] if row else 0)
    except sqlite3.Error:
        return 0


def _json_loads(value: Any, default: Any) -> Any:
    if value is None:
        return default
    try:
        return json.loads(str(value))
    except Exception:
        return default


def _ids_from_json(value: Any) -> list[int]:
    payload = _json_loads(value, {})
    if isinstance(payload, dict):
        raw = payload.get("ids", [])
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = []
    out: list[int] = []
    for item in raw:
        try:
            out.append(int(item))
        except Exception:
            continue
    return out


def _tags_from_json(value: Any) -> list[str]:
    payload = _json_loads(value, {})
    raw = payload.get("tags", []) if isinstance(payload, dict) else []
    return [str(x) for x in raw]


def _schema_class(facets: dict[str, Any]) -> str | None:
    value = facets.get("schema_class") or facets.get("class") or facets.get("type")
    return None if value in (None, "") else str(value)


# Keys stored in schema facets that are internal to the retrieval engine.
# Keep in sync with slowave/mcp/tools.py::_INTERNAL_FACET_KEYS.
_INTERNAL_FACET_KEYS: frozenset[str] = frozenset({"vsa_vec"})


def _public_facets(facets: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of *facets* with internal/bulky keys removed."""
    return {k: v for k, v in facets.items() if k not in _INTERNAL_FACET_KEYS}


def _schema_row_to_node(row: sqlite3.Row, prototype_ids: list[int] | None = None) -> dict[str, Any]:
    facets = _json_loads(row["facets_json"], {})
    if not isinstance(facets, dict):
        facets = {}
    facets = _public_facets(facets)
    tags = _tags_from_json(row["tags_json"])
    supporting = _ids_from_json(row["supporting_episode_ids"])
    content = str(row["content_text"])
    # Generalization stage is unavailable for legacy rows without a recorded value.
    try:
        gen_stage = int(row["generalization_stage"])
    except (KeyError, TypeError, IndexError):
        gen_stage = None
    return {
        "id": f"sch_{int(row['id'])}",
        "schema_id": int(row["id"]),
        "label": content if len(content) <= 80 else content[:77] + "...",
        "content": content,
        "scope": row["scope_id"],
        "status": str(row["status"]),
        "stale_reason": row["stale_reason"] if "stale_reason" in row.keys() else None,
        "confidence": float(row["confidence"]),
        "salience": float(row["salience"]),
        "is_labile": bool(row["is_labile"]),
        "facets": facets,
        "schema_class": _schema_class(facets),
        "tags": tags,
        "support_count": len(supporting),
        "prototype_ids": prototype_ids or [],
        "first_formed_ts": int(row["first_formed_ts"]),
        "last_updated_ts": int(row["last_updated_ts"]),
        # Generalization fields (Stage 11)
        "generalization_stage": gen_stage,
        "distinct_scope_count": int(facets.get("distinct_scope_count", 0)),
        "distinct_scope_kind_count": int(facets.get("distinct_scope_kind_count", 0)),
        "scope_breadth_pct": float(facets.get("scope_breadth_pct", 0.0)),
        "scope_kind_breadth_pct": float(facets.get("scope_kind_breadth_pct", 0.0)),
        "cross_scope_recall_count": int(facets.get("cross_scope_recall_count", 0)),
    }


def _count_by_gen_stage(conn: sqlite3.Connection, *, min_stage: int) -> int:
    """Count active schemas with generalization_stage >= min_stage."""
    try:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM schemas WHERE status = 'active' AND generalization_stage >= ?",
            (min_stage,),
        ).fetchone()
        return int(row["n"]) if row else 0
    except sqlite3.Error:
        return 0


def _status_payload(db_path: str) -> dict[str, Any]:
    exists = os.path.exists(db_path)
    db_file = Path(db_path)
    conn = _connect(db_path) if exists else None
    try:
        stats: dict[str, Any] = {}
        schema_health: dict[str, Any] = {}
        scopes: list[dict[str, Any]] = []
        recent_sessions: list[dict[str, Any]] = []
        last_consolidation_ts: int | None = None
        if conn is not None:
            stats = {
                "sessions": _table_count(conn, "sessions"),
                "raw_events": _table_count(conn, "raw_events"),
                "episodes": _table_count(conn, "episodic_memories"),
                "episode_texts": _table_count(conn, "episode_text"),
                "prototypes": _table_count(conn, "semantic_prototypes"),
                "schemas": _table_count(conn, "schemas"),
                "edges": _table_count(conn, "prototype_edges"),
                "schema_relations": _table_count(conn, "schema_relations"),
                "schema_evidence": _table_count(conn, "schema_evidence"),
                "legacy_feedback_events": _table_count(conn, "context_feedback_events"),
                "v9_feedback_events": _table_count(conn, "feedback_events"),
                "feedback_events": _table_count(conn, "context_feedback_events")
                + _table_count(conn, "feedback_events"),
                # Generalization stage counts (Stage 11)
                "promoted_schemas": _count_by_gen_stage(conn, min_stage=1),
                "global_schemas": _count_by_gen_stage(conn, min_stage=3),
                "known_scopes": _table_count(conn, "scope_registry"),
            }
            lifecycle_health = _lifecycle_health(conn)
            schema_health = _schema_health(conn)
            scopes = [
                {"scope": r["scope"], "sessions": int(r["n"])}
                for r in conn.execute(
                    "SELECT COALESCE(scope_id, '(none)') AS scope, COUNT(*) AS n "
                    "FROM sessions GROUP BY COALESCE(scope_id, '(none)') ORDER BY n DESC"
                ).fetchall()
            ]
            raw_sessions = conn.execute("""
                SELECT s.id, s.agent, s.scope_id, s.started_ts, s.ended_ts,
                       COUNT(re.id) AS events,
                       COUNT(DISTINCT et.episode_id) AS episodes
                FROM sessions s
                LEFT JOIN raw_events re ON re.session_id = s.id
                LEFT JOIN episode_text et ON et.session_id = s.id
                GROUP BY s.id
                ORDER BY s.started_ts DESC
                LIMIT 10
                """).fetchall()
            recent_sessions = []
            for r in raw_sessions:
                d = dict(r)
                started = d.get("started_ts") or 0
                ended = d.get("ended_ts")
                d["duration_seconds"] = int(ended) - int(started) if ended else None
                d["client"] = client_info(d.get("agent"))
                recent_sessions.append(d)
            # last consolidation: most recently ended session
            lc = conn.execute(
                "SELECT MAX(ended_ts) AS ts FROM sessions WHERE ended_ts IS NOT NULL"
            ).fetchone()
            if lc and lc["ts"]:
                last_consolidation_ts = int(lc["ts"])
            try:
                worker_lc = conn.execute(
                    "SELECT MAX(ended_ts) AS ts FROM worker_runs WHERE ended_ts IS NOT NULL"
                ).fetchone()
                if worker_lc and worker_lc["ts"]:
                    last_consolidation_ts = int(worker_lc["ts"])
            except sqlite3.Error:
                pass
        daemon = _daemon_health()
        processes = _slowave_processes()
        return {
            "slowave_version": __version__,
            "db_path": db_path,
            "db_exists": exists,
            "db_size_bytes": db_file.stat().st_size if exists else 0,
            "wal_size_bytes": (
                Path(db_path + "-wal").stat().st_size if Path(db_path + "-wal").exists() else 0
            ),
            "shm_size_bytes": (
                Path(db_path + "-shm").stat().st_size if Path(db_path + "-shm").exists() else 0
            ),
            "stats": stats,
            "schema_health": schema_health,
            "lifecycle_health": lifecycle_health if conn is not None else {},
            "scopes": scopes,
            "recent_sessions": recent_sessions,
            "daemon": daemon,
            "processes": processes,
            "warnings": _warnings(daemon),
            "last_consolidation_ts": last_consolidation_ts,
            "now_ts": int(time.time()),
        }
    finally:
        if conn is not None:
            conn.close()


def _pulse_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return zero-filled bucket series for the Home knowledge activity view.

    Channels:
      - raw_events   : incoming observations (raw_events.ts)
      - episodes     : consolidation pulses  (episodic_memories.ts)
      - schemas      : durable memory writes (schemas.first_formed_ts)
      - procedures   : captured procedures (procedure_search_documents.completed_at)

    All channels share the same bucket grid. Retrieval channels count admitted
    memory/procedure delivery occasions and their latest accepted use reports.

    Query params:
        - hours:    look-back window in hours  (default 2, max 8760)
        - bucket_m: bucket size in minutes     (default 5, max 10080)
    """
    requested_hours = (qs.get("hours") or ["2"])[0].strip().lower()
    scope = (qs.get("scope") or [""])[0].strip()
    bucket_m = min(max(_qs_int(qs, "bucket_m", 5), 1), 10080)
    bucket_s = bucket_m * 60
    now = int(time.time())
    if requested_hours == "all":
        window_start = _earliest_memory_history_ts(db_path, fallback=now)
        hours = max(1, (now - window_start + 3599) // 3600)
    else:
        hours = min(max(_qs_int(qs, "hours", 2), 1), 8760)
        window_start = now - hours * 3600
    first_bucket = (window_start // bucket_s) * bucket_s
    last_bucket = (now // bucket_s) * bucket_s

    all_ts: list[int] = []
    t = first_bucket
    while t <= last_bucket:
        all_ts.append(t)
        t += bucket_s

    def _bucketize(rows: list) -> list[dict[str, int]]:
        counts = {int(r["bucket_ts"]): int(r["n"]) for r in rows}
        return [{"ts": ts, "n": counts.get(ts, 0)} for ts in all_ts]

    def _bucket_rows(
        conn: sqlite3.Connection, table: str, ts_col: str, scope_col: str | None = None
    ) -> list:
        # Tables may not exist yet on a brand-new database -- treat that the
        # same as "no rows in range" so the pulse still renders (flatlined)
        # instead of the endpoint 500ing.
        try:
            scope_filter = f" AND {scope_col} = ?" if scope and scope_col else ""
            params: list[Any] = [bucket_s, bucket_s, window_start, now]
            if scope and scope_col:
                params.append(scope)
            return conn.execute(
                f"""SELECT ({ts_col} / ?) * ? AS bucket_ts, COUNT(*) AS n
                   FROM {table} WHERE {ts_col} >= ? AND {ts_col} <= ?{scope_filter}
                   GROUP BY bucket_ts ORDER BY bucket_ts""",
                params,
            ).fetchall()
        except sqlite3.Error:
            return []

    def _retrieval_bucket_rows(conn: sqlite3.Connection, *, kind: str, used: bool) -> list:
        """Count delivered item occasions, optionally limited to reported use."""
        if kind == "memory":
            item_filter = "i.memory_type IN ('schema', 'related') AND i.memory_id LIKE 'sch_%'"
            target_kind = "memory"
        else:
            item_filter = "i.memory_type IN ('procedural_memory', 'procedure')"
            target_kind = "procedure"
        scope_filter = " AND r.scope_id = ?" if scope else ""
        used_filter = (
            f" AND EXISTS (SELECT 1 FROM feedback_events f WHERE f.retrieval_id = r.context_id "
            f"AND f.target_kind = '{target_kind}' AND f.target_id = i.memory_id "
            f"AND f.assessment = 'used' AND {_latest_accepted_feedback_sql('f')})"
            if used
            else ""
        )
        params: list[Any] = [bucket_s, bucket_s, window_start, now]
        if scope:
            params.append(scope)
        try:
            return conn.execute(
                "SELECT (r.created_at / ?) * ? AS bucket_ts, COUNT(*) AS n "
                "FROM context_recall_items i JOIN context_recall_events r ON r.context_id = i.context_id "
                f"WHERE i.admitted = 1 AND {item_filter}{used_filter} "
                f"AND r.created_at >= ? AND r.created_at <= ?{scope_filter} "
                "GROUP BY bucket_ts ORDER BY bucket_ts",
                params,
            ).fetchall()
        except sqlite3.Error:
            return []

    conn = _connect(db_path)
    try:
        raw_rows = _bucket_rows(conn, "raw_events", "ts")
        epi_rows = _bucket_rows(conn, "episodic_memories", "ts")
        sch_rows = _bucket_rows(conn, "schemas", "first_formed_ts", "scope_id")
        procedure_rows = _bucket_rows(
            conn, "procedure_search_documents", "completed_at", "scope_id"
        )
        memory_retrieval_rows = _retrieval_bucket_rows(conn, kind="memory", used=False)
        procedure_retrieval_rows = _retrieval_bucket_rows(conn, kind="procedure", used=False)
        used_memory_rows = _retrieval_bucket_rows(conn, kind="memory", used=True)
        used_procedure_rows = _retrieval_bucket_rows(conn, kind="procedure", used=True)

        channels = {
            "raw_events": _bucketize(raw_rows),
            "episodes": _bucketize(epi_rows),
            "schemas": _bucketize(sch_rows),
            "procedures": _bucketize(procedure_rows),
            "memory_retrievals": _bucketize(memory_retrieval_rows),
            "procedure_retrievals": _bucketize(procedure_retrieval_rows),
            "used_memories": _bucketize(used_memory_rows),
            "used_procedures": _bucketize(used_procedure_rows),
        }
        global_max = max(
            (b["n"] for ch in channels.values() for b in ch),
            default=0,
        )
        return {
            "channels": channels,
            "global_max": global_max,
            "window_hours": hours,
            "bucket_minutes": bucket_m,
            "window_start": window_start,
            "now_ts": now,
            # legacy single-channel keys so old code doesn't break
            "buckets": channels["raw_events"],
            "total_events": sum(b["n"] for b in channels["raw_events"]),
            "max_n": max((b["n"] for b in channels["raw_events"]), default=0),
        }
    finally:
        conn.close()


def _earliest_memory_history_ts(db_path: str, *, fallback: int) -> int:
    """Return the first retained memory or procedure timestamp, if available."""
    if not os.path.exists(db_path):
        return fallback
    conn = _connect(db_path)
    try:
        timestamps: list[int] = []
        for table, column in (
            ("raw_events", "ts"),
            ("episodic_memories", "ts"),
            ("schemas", "first_formed_ts"),
            ("procedure_search_documents", "completed_at"),
        ):
            try:
                row = conn.execute(f"SELECT MIN({column}) AS ts FROM {table}").fetchone()
            except sqlite3.Error:
                continue
            if row and row["ts"] is not None and int(row["ts"]) > 0:
                timestamps.append(int(row["ts"]))
        return min(timestamps, default=fallback)
    except sqlite3.Error:
        return fallback
    finally:
        conn.close()


def _qs_int(qs: dict[str, list[str]], key: str, default: int) -> int:
    """Extract a single int query-string param."""
    try:
        return int(qs.get(key, [str(default)])[0])
    except (ValueError, IndexError):
        return default


_HISTOGRAM_RANGES = {
    "1w": (7 * 86400, 86400),
    "1m": (30 * 86400, 86400),
    "1y": (365 * 86400, 7 * 86400),
}

# Worker chart time-range windows (seconds), mirroring the Overview histogram
# toolbar. "all" (no key here) leaves the run list unbounded in time.
_WORKER_RANGES = {
    "1w": 7 * 86400,
    "1m": 30 * 86400,
    "1y": 365 * 86400,
}

# Worker chart bucket sizes (seconds) per range, so longer ranges stay legible
# instead of plotting one bar per pass. Mirrors _HISTOGRAM_RANGES.
_WORKER_BUCKET_RANGES = {
    "1w": (7 * 86400, 86400),
    "1m": (30 * 86400, 86400),
    "1y": (365 * 86400, 7 * 86400),
}


def _earliest_activity_ts(conn: sqlite3.Connection) -> int | None:
    """Earliest timestamp across the three channels backing the histogram."""
    earliest: int | None = None
    for table, col in (
        ("raw_events", "ts"),
        ("episodic_memories", "ts"),
        ("schemas", "first_formed_ts"),
    ):
        try:
            row = conn.execute(f"SELECT MIN({col}) AS m FROM {table}").fetchone()
        except sqlite3.Error:
            continue
        if row and row["m"] is not None:
            m = int(row["m"])
            earliest = m if earliest is None else min(earliest, m)
    return earliest


def _histogram_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return stacked, zero-filled bucket series for the Overview histogram.

    Same three channels as `/api/pulse` (raw_events, episodes, schemas) but
    bucketed over a much longer, user-selectable window so it can show the
    creation timeline rather than the live short-term pulse.

    Query params:
        - range: one of "1w", "1m", "1y", "all" (default "1w")
    """
    range_key = qs.get("range", ["1w"])[0]
    if range_key not in _HISTOGRAM_RANGES and range_key != "all":
        range_key = "1w"
    now = int(time.time())

    conn = _connect(db_path)
    try:
        if range_key == "all":
            earliest = _earliest_activity_ts(conn)
            window_s = max(now - earliest, 86400) if earliest is not None else 86400
            if window_s <= 60 * 86400:
                bucket_s = 86400
            elif window_s <= 2 * 365 * 86400:
                bucket_s = 7 * 86400
            else:
                bucket_s = 30 * 86400
        else:
            window_s, bucket_s = _HISTOGRAM_RANGES[range_key]

        window_start = now - window_s
        first_bucket = (window_start // bucket_s) * bucket_s

        all_ts: list[int] = []
        t = first_bucket
        while t <= now:
            all_ts.append(t)
            t += bucket_s

        def _bucketize(rows: list) -> list[dict[str, int]]:
            counts = {int(r["bucket_ts"]): int(r["n"]) for r in rows}
            return [{"ts": ts, "n": counts.get(ts, 0)} for ts in all_ts]

        raw_rows = conn.execute(
            """SELECT (ts / ?) * ? AS bucket_ts, COUNT(*) AS n
               FROM raw_events WHERE ts >= ? AND ts <= ?
               GROUP BY bucket_ts ORDER BY bucket_ts""",
            (bucket_s, bucket_s, first_bucket, now),
        ).fetchall()
        epi_rows = conn.execute(
            """SELECT (ts / ?) * ? AS bucket_ts, COUNT(*) AS n
               FROM episodic_memories WHERE ts >= ? AND ts <= ?
               GROUP BY bucket_ts ORDER BY bucket_ts""",
            (bucket_s, bucket_s, first_bucket, now),
        ).fetchall()
        sch_rows = conn.execute(
            """SELECT (first_formed_ts / ?) * ? AS bucket_ts, COUNT(*) AS n
               FROM schemas WHERE first_formed_ts >= ? AND first_formed_ts <= ?
               GROUP BY bucket_ts ORDER BY bucket_ts""",
            (bucket_s, bucket_s, first_bucket, now),
        ).fetchall()

        channels = {
            "raw_events": _bucketize(raw_rows),
            "episodes": _bucketize(epi_rows),
            "schemas": _bucketize(sch_rows),
        }
        stacked_max = max(
            (sum(channels[k][i]["n"] for k in channels) for i in range(len(all_ts))),
            default=0,
        )
        return {
            "channels": channels,
            "stacked_max": stacked_max,
            "range": range_key,
            "bucket_seconds": bucket_s,
            "window_start": first_bucket,
            "now_ts": now,
        }
    finally:
        conn.close()


def _schema_health(conn: sqlite3.Connection) -> dict[str, Any]:
    total = _table_count(conn, "schemas")
    by_status = {
        str(r["status"]): int(r["n"])
        for r in conn.execute(
            "SELECT status, COUNT(*) AS n FROM schemas GROUP BY status"
        ).fetchall()
    }
    active = int(by_status.get("active", 0))
    needs_review = int(by_status.get("needs_review", 0))
    sal = conn.execute(
        "SELECT MIN(salience) AS min_salience, AVG(salience) AS avg_salience, "
        "MAX(salience) AS max_salience FROM schemas WHERE status IN ('active', 'needs_review')"
    ).fetchone()
    dup_rows = 0
    try:
        rows = conn.execute("""
            SELECT scope_id, lower(trim(content_text)) AS norm, COUNT(*) AS n
            FROM schemas
            WHERE status IN ('active', 'needs_review')
            GROUP BY scope_id, lower(trim(content_text))
            HAVING COUNT(*) > 1
            """).fetchall()
        dup_rows = sum(int(r["n"]) - 1 for r in rows)
    except sqlite3.Error:
        dup_rows = 0
    denom = max(1, active + needs_review)
    return {
        "schemas_total": total,
        "schemas_by_status": by_status,
        "active_schemas": active,
        "needs_review_schemas": needs_review,
        "active_exact_duplicate_rows": dup_rows,
        "active_exact_duplicate_ratio": dup_rows / denom,
        "active_salience": {
            "min": (
                0.0 if sal is None or sal["min_salience"] is None else float(sal["min_salience"])
            ),
            "avg": (
                0.0 if sal is None or sal["avg_salience"] is None else float(sal["avg_salience"])
            ),
            "max": (
                0.0 if sal is None or sal["max_salience"] is None else float(sal["max_salience"])
            ),
        },
    }


def _warnings(daemon: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not daemon.get("running"):
        out.append("HTTP MCP daemon is not running. Run: slowave serve start")
    return out


def _daemon_health() -> dict[str, Any]:
    """Fetch live status from the HTTP MCP daemon health endpoint."""
    try:
        import json as _json
        import urllib.error
        import urllib.request

        from slowave.core.paths import daemon_port

        port = daemon_port()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
            data = _json.loads(resp.read())
        return {
            "running": True,
            "version": data.get("version", "?"),
            "active_sessions": data.get("active_sessions", 0),
            "engines_loaded": data.get("engines_loaded", []),
            "url": f"http://127.0.0.1:{port}/mcp",
            "health_url": f"http://127.0.0.1:{port}/health",
        }
    except Exception:
        return {
            "running": False,
            "version": None,
            "active_sessions": 0,
            "engines_loaded": [],
            "url": f"http://127.0.0.1:{daemon_port()}/mcp",
            "health_url": f"http://127.0.0.1:{daemon_port()}/health",
        }


def _slowave_processes() -> list[dict[str, Any]]:
    """List running Slowave worker and dashboard processes (not daemon — managed separately)."""
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid,ppid,stat,etime,rss,command"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []

    # Build a pid→command map for ALL processes in one pass so we can look up
    # parent commands without spawning one ps(1) subprocess per slowave process.
    all_commands: dict[int, str] = {}
    lines = out.splitlines()
    for line in lines[1:]:
        parts = line.strip().split(None, 5)
        if len(parts) >= 6:
            try:
                all_commands[int(parts[0])] = parts[5]
            except (ValueError, IndexError):
                pass

    rows: list[dict[str, Any]] = []
    for line in lines[1:]:
        parts = line.strip().split(None, 5)
        if len(parts) < 6:
            continue
        pid, ppid, stat, etime, rss, command = parts
        is_worker = "slowave worker" in command or (
            "slowave.cli.main" in command and " worker" in command
        )
        is_dashboard = "slowave dashboard" in command or (
            "slowave.cli.main" in command and " dashboard" in command
        )
        if not (is_worker or is_dashboard):
            continue
        all_commands.get(int(ppid)) or None
        rows.append(
            {
                "pid": int(pid),
                "ppid": int(ppid),
                "stat": stat,
                "age_seconds": _parse_etime_seconds(etime),
                "rss_kb": int(rss),
                "command": command,
                "kind": "worker" if is_worker else "dashboard",
            }
        )
    return rows


def _parse_etime_seconds(value: str) -> int:
    """Parse ps(1) elapsed time [[dd-]hh:]mm:ss into seconds."""
    value = str(value).strip()
    days = 0
    if "-" in value:
        day_s, value = value.split("-", 1)
        try:
            days = int(day_s)
        except ValueError:
            days = 0
    parts = value.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = (int(x) for x in parts)
        elif len(parts) == 2:
            hours = 0
            minutes, seconds = (int(x) for x in parts)
        elif len(parts) == 1:
            hours = 0
            minutes = 0
            seconds = int(parts[0])
        else:
            return 0
    except ValueError:
        return 0
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def _db_health(db_path: str) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {
            "db_path": db_path,
            "db_exists": False,
            "checked_at": int(time.time()),
            "integrity_status": "unknown",
        }
    conn = _connect(db_path)
    try:
        pragmas: dict[str, Any] = {}
        for name in (
            "journal_mode",
            "foreign_keys",
            "page_count",
            "page_size",
            "freelist_count",
            "auto_vacuum",
            "synchronous",
            "cache_size",
            "temp_store",
            "busy_timeout",
            "wal_autocheckpoint",
            "user_version",
            "schema_version",
        ):
            try:
                row = conn.execute(f"PRAGMA {name}").fetchone()
                pragmas[name] = row[0] if row is not None else None
            except sqlite3.Error as e:
                pragmas[name] = f"error: {e}"
        integrity_error = None
        try:
            integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        except sqlite3.Error as e:
            integrity_error = str(e)
            integrity = [f"error: {e}"]
        try:
            fk = [dict(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
        except sqlite3.Error as e:
            fk = [{"error": str(e)}]
        tables = [
            {
                "name": r["name"],
                "type": r["type"],
                "count": (
                    _table_count(conn, r["name"])
                    if r["type"] == "table" and not str(r["name"]).startswith("sqlite_")
                    else None
                ),
            }
            for r in conn.execute(
                "SELECT name, type FROM sqlite_master "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                "ORDER BY type, name"
            ).fetchall()
        ]
        page_count = int(pragmas.get("page_count") or 0)
        page_size = int(pragmas.get("page_size") or 0)
        free_pages = int(pragmas.get("freelist_count") or 0)
        allocated_bytes = page_count * page_size
        free_bytes = free_pages * page_size
        object_counts = {
            str(r["type"]): int(r["count"])
            for r in conn.execute(
                "SELECT type, COUNT(*) AS count FROM sqlite_master "
                "WHERE name NOT LIKE 'sqlite_%' GROUP BY type"
            ).fetchall()
        }
        return {
            "db_path": db_path,
            "db_exists": True,
            "checked_at": int(time.time()),
            "file_size_bytes": os.path.getsize(db_path),
            "wal_size_bytes": _file_size_or_zero(f"{db_path}-wal"),
            "shm_size_bytes": _file_size_or_zero(f"{db_path}-shm"),
            "modified_at": os.path.getmtime(db_path),
            "sqlite_version": sqlite3.sqlite_version,
            "pragmas": pragmas,
            "storage": {
                "allocated_bytes": allocated_bytes,
                "used_bytes": max(0, allocated_bytes - free_bytes),
                "free_bytes": free_bytes,
                "utilization_percent": (
                    round((page_count - free_pages) / page_count * 100, 1) if page_count else 0.0
                ),
            },
            "object_counts": object_counts,
            "integrity_check": integrity,
            "integrity_status": (
                "unavailable"
                if integrity_error
                else "ok" if integrity == ["ok"] else "needs_attention"
            ),
            "integrity_error": integrity_error,
            "foreign_key_check": fk,
            "tables": tables,
        }
    finally:
        conn.close()


def _file_size_or_zero(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


# Server-side sort columns for the Schemas table. Keys are the column ids the
# frontend header sorters send; values are fixed, safe SQL expressions. Sorting
# is applied here (not client-side) so the returned page is ranked across the
# full filtered result set in the DB, not just the previously fetched rows.
_SCHEMA_SORT_COLS: dict[str, str] = {
    "id": "id",
    "status": "status",
    "salience": "salience",
    "confidence": "confidence",
    "stage": "generalization_stage",
    "class": (
        "COALESCE("
        "NULLIF(json_extract(facets_json, '$.schema_class'), ''), "
        "NULLIF(json_extract(facets_json, '$.class'), ''), "
        "NULLIF(json_extract(facets_json, '$.type'), ''), ''"
        ")"
    ),
    "scope": "scope_id",
    # supporting_episode_ids is stored as a JSON *object* {"ids": [...]}; a
    # bare json_array_length() returns 0 for objects (not NULL), so branch on
    # the JSON type to mirror _ids_from_json (handles both object and array).
    "support": (
        "CASE WHEN json_type(supporting_episode_ids) = 'array' "
        "THEN json_array_length(supporting_episode_ids) "
        "ELSE COALESCE(json_array_length(json_extract(supporting_episode_ids, '$.ids')), 0) END"
    ),
    "content": "lower(content_text)",
    "changed": "last_updated_ts",
    "formed": "first_formed_ts",
    "evidence": "evidence_count",
    "exposed": "times_exposed",
    "used": "times_used",
    "use_rate": "CASE WHEN times_assessed > 0 THEN CAST(times_used AS REAL) / times_assessed ELSE -1 END",
    "irrelevant": "times_irrelevant",
    "stale": "times_stale",
    "wrong": "times_wrong",
    "related": "related_count",
    "source_activity": "source_activity_count",
    "last_retrieved": "last_retrieved_ts",
    "last_used": "last_used_ts",
}


def _scope_breakdown(conn: sqlite3.Connection) -> dict[str, Any]:
    """Per-scope memory inventory with retrieval-coverage support for Home."""
    scope_rows = conn.execute(
        "SELECT COALESCE(s.scope_id, '(no scope)') AS scope, COUNT(*) AS memories, "
        "SUM(CASE WHEN r.memory_id IS NULL THEN 1 ELSE 0 END) AS never_retrieved "
        "FROM schemas s "
        "LEFT JOIN (SELECT DISTINCT memory_id FROM context_recall_items WHERE admitted = 1) r "
        "ON r.memory_id = 'sch_' || s.id "
        "WHERE s.status IN ('active', 'needs_review') "
        "GROUP BY COALESCE(s.scope_id, '(no scope)') ORDER BY memories DESC"
    ).fetchall()
    entries: list[dict[str, Any]] = []
    total = 0
    for r in scope_rows:
        n = int(r["memories"] or 0)
        total += n
        entries.append(
            {
                "scope": str(r["scope"]),
                "memories": n,
                "never_retrieved": int(r["never_retrieved"] or 0),
            }
        )
    other = None
    if len(entries) > 8:
        rest = entries[8:]
        other = {
            "scope": "Other scopes",
            "memories": sum(e["memories"] for e in rest),
            "never_retrieved": sum(e["never_retrieved"] for e in rest),
            "scope_count": len(rest),
        }
        entries = entries[:8]
    return {"rows": entries, "other": other, "total": total}


def _schemas_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    limit = max(1, min(100, _qs_int(qs, "limit", _qs_int(qs, "per_page", 50))))
    page = max(1, _qs_int(qs, "page", 1))
    offset = (page - 1) * limit
    status = (qs.get("status") or [""])[0]
    states = [item for item in (qs.get("states") or [status])[0].split(",") if item]
    scope = (qs.get("scope") or [""])[0]
    q = (qs.get("q") or [""])[0].strip().lower()
    if any(item not in VALID_SCHEMA_STATUSES for item in states):
        raise ValueError(f"unknown status filter: {','.join(states)!r}")
    args: list[Any] = []
    where = " WHERE 1=1"
    status_clause = ""
    if states:
        status_clause = f" AND status IN ({','.join(['?'] * len(states))})"
        where += status_clause
        args.extend(states)
    if scope:
        where += " AND scope_id = ?"
        args.append(scope)
    if q:
        schema_ref = q.removeprefix("sch_")
        if schema_ref.isdigit():
            where += " AND id = ?"
            args.append(int(schema_ref))
        else:
            where += " AND lower(content_text) LIKE ?"
            args.append(f"%{q}%")
    period_from, period_to = bounds(qs)
    if period_from or (qs.get("to") or [""])[0]:
        where += " AND last_updated_ts >= ? AND last_updated_ts <= ?"
        args.extend((period_from, period_to))
    saved_from = _qs_int(qs, "saved_from", 0)
    saved_to = _qs_int(qs, "saved_to", 0)
    if saved_from:
        where += " AND first_formed_ts >= ?"
        args.append(saved_from)
    if saved_to:
        where += " AND first_formed_ts <= ?"
        args.append(saved_to)
    # Reuse the same latest, delivered-only feedback population for every
    # table value and sort expression, before applying pagination.
    feedback_population = (
        "FROM feedback_events fe "
        "JOIN context_recall_events request ON request.context_id = fe.retrieval_id "
        "WHERE fe.target_kind = 'memory' AND fe.target_id = 'sch_' || schemas.id "
        f"AND {_latest_accepted_feedback_sql('fe')} "
        f"AND EXISTS (SELECT 1 FROM ({delivered_sql()}) delivered "
        "WHERE delivered.context_id = fe.retrieval_id "
        "AND delivered.target_kind = fe.target_kind AND delivered.target_id = fe.target_id)"
    )
    supported_assessments = ",".join(f"'{item}'" for item in sorted(MEMORY_ASSESSMENTS))
    sql = (
        "SELECT schemas.*, (SELECT COUNT(*) FROM schema_evidence se "
        "WHERE se.schema_id = schemas.id) AS evidence_count, "
        # Delivered-occasion definition (delivered_sql): DISTINCT requests that
        # actually delivered this memory; same helper as the session/retrieval counters.
        f"(SELECT COUNT(DISTINCT dx.context_id) FROM ({delivered_sql()}) dx "
        "WHERE dx.target_kind = 'memory' AND dx.target_id = 'sch_' || schemas.id) AS times_exposed, "
        f"(SELECT COUNT(*) {feedback_population} "
        f"AND fe.assessment IN ({supported_assessments})) AS times_assessed, "
        f"(SELECT COUNT(*) {feedback_population} AND fe.assessment = 'used') AS times_used, "
        f"(SELECT COUNT(*) {feedback_population} AND fe.assessment = 'irrelevant') AS times_irrelevant, "
        f"(SELECT COUNT(*) {feedback_population} AND fe.assessment = 'stale') AS times_stale, "
        f"(SELECT COUNT(*) {feedback_population} AND fe.assessment = 'wrong') AS times_wrong, "
        "(SELECT COUNT(*) FROM schema_relations sr "
        "WHERE sr.src_schema_id = schemas.id OR sr.dst_schema_id = schemas.id) AS related_count, "
        "(SELECT COUNT(DISTINCT COALESCE(re.session_id, et.session_id)) FROM schema_evidence se "
        "LEFT JOIN raw_events re ON re.id = se.raw_event_id "
        "LEFT JOIN episode_text et ON et.episode_id = se.episode_id "
        "WHERE se.schema_id = schemas.id "
        "AND COALESCE(re.session_id, et.session_id) IS NOT NULL) AS source_activity_count, "
        f"(SELECT MAX(cre.created_at) FROM ({delivered_sql()}) dx "
        "JOIN context_recall_events cre ON cre.context_id = dx.context_id "
        "WHERE dx.target_kind = 'memory' AND dx.target_id = 'sch_' || schemas.id) AS last_retrieved_ts, "
        f"(SELECT MAX(request.created_at) {feedback_population} "
        "AND fe.assessment = 'used') AS last_used_ts FROM schemas" + where
    )
    # Server-side ordering so the displayed page ranks across the full result set.
    sort_col = (qs.get("sort") or [""])[0]
    sort_dir = (qs.get("dir") or ["asc"])[0].lower()
    order_expr = _SCHEMA_SORT_COLS.get(sort_col)
    if order_expr is not None:
        order_dir = "ASC" if sort_dir == "asc" else "DESC"
        # Tie-break on id in the same direction so that toggling a column visibly
        # reverses the whole page even when the primary value is heavily tied
        # (e.g. status/stage/support where most rows share the same value).
        sql += f" ORDER BY {order_expr} {order_dir}, id {order_dir} LIMIT ? OFFSET ?"
    else:
        sql += " ORDER BY last_updated_ts DESC, id DESC LIMIT ? OFFSET ?"
    args.extend((limit, offset))
    conn = _connect(db_path)
    try:
        rows = conn.execute(sql, tuple(args)).fetchall()
        proto_map = _prototype_map(conn, [int(r["id"]) for r in rows])
        items = [_schema_row_to_node(r, proto_map.get(int(r["id"]), [])) for r in rows]
        clients_by_schema = schema_clients(conn, (int(r["id"]) for r in rows))
        for item, row in zip(items, rows):
            item["clients"] = clients_by_schema.get(int(row["id"]), [])
            item["evidence_count"] = int(row["evidence_count"] or 0)
            item["created_ts"] = item["first_formed_ts"]
            item["times_exposed"] = int(row["times_exposed"] or 0)
            item["times_used"] = int(row["times_used"] or 0)
            item["times_assessed"] = int(row["times_assessed"] or 0)
            item["times_irrelevant"] = int(row["times_irrelevant"] or 0)
            item["times_stale"] = int(row["times_stale"] or 0)
            item["times_wrong"] = int(row["times_wrong"] or 0)
            item["related_count"] = int(row["related_count"] or 0)
            item["source_activity_count"] = int(row["source_activity_count"] or 0)
            item["last_retrieved_ts"] = (
                int(row["last_retrieved_ts"] or 0) if row["last_retrieved_ts"] else None
            )
            item["last_used_ts"] = int(row["last_used_ts"] or 0) if row["last_used_ts"] else None
        count_args = args[:-2]
        total_row = conn.execute("SELECT COUNT(*) AS n FROM schemas" + where, count_args).fetchone()
        # status_counts respects every filter except status itself, so the tabs stay complete.
        status_rows = conn.execute(
            "SELECT status, COUNT(*) AS n FROM schemas"
            + where.replace(status_clause, "", 1)
            + " GROUP BY status",
            count_args[len(states) :],
        ).fetchall()
        metrics = _effectiveness_payload(db_path, {**qs, "library": ["memory"]})
        return {
            "schemas": items,
            "pagination": {
                "page": page,
                "per_page": limit,
                "total": int(total_row["n"] if total_row else 0),
            },
            "status_counts": {str(r["status"]): int(r["n"]) for r in status_rows},
            "metrics": metrics,
            "summary": {
                "active": metrics.get("memory_total"),
                "retrieved": metrics.get("memory_exposed"),
                "used": metrics.get("memory_used"),
                "assessed": metrics.get("memory_assessed"),
            },
        }
    finally:
        conn.close()


def _prototype_map(conn: sqlite3.Connection, schema_ids: list[int]) -> dict[int, list[int]]:
    if not schema_ids:
        return {}
    ph = ",".join(["?"] * len(schema_ids))
    out: dict[int, list[int]] = {sid: [] for sid in schema_ids}
    for r in conn.execute(
        f"SELECT schema_id, prototype_id FROM schema_prototype_map WHERE schema_id IN ({ph})",
        tuple(schema_ids),
    ).fetchall():
        out.setdefault(int(r["schema_id"]), []).append(int(r["prototype_id"]))
    return out


_GRAPH_HARD_CAP = 2000


def _schema_graph_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    limit_raw = str((qs.get("limit") or [120])[0]).strip().lower()
    limit_all = limit_raw in ("all", "*")
    try:
        limit = (
            _GRAPH_HARD_CAP if limit_all else max(1, min(_GRAPH_HARD_CAP, int(limit_raw or "120")))
        )
    except ValueError:
        limit = 120
    scope = (qs.get("scope") or [""])[0]
    statuses_raw = (qs.get("statuses") or ["active,needs_review,stale"])[0]
    relations_raw = (qs.get("relations") or ["relates_to"])[0]
    statuses = [s for s in statuses_raw.split(",") if s in VALID_SCHEMA_STATUSES]
    relations = [
        r
        for r in relations_raw.split(",")
        if r in VALID_SCHEMA_RELATIONS or r == "coactivated_with"
    ]
    if not statuses:
        statuses = ["active", "needs_review"]
    min_salience = _optional_float((qs.get("min_salience") or [""])[0])
    max_salience = _optional_float((qs.get("max_salience") or [""])[0])
    args: list[Any] = []
    ph_status = ",".join(["?"] * len(statuses))
    sql = f"SELECT * FROM schemas WHERE status IN ({ph_status})"
    args.extend(statuses)
    if scope == "(none)":
        sql += " AND scope_id IS NULL"
    elif scope:
        sql += " AND scope_id = ?"
        args.append(scope)
    if min_salience is not None:
        sql += " AND salience >= ?"
        args.append(float(min_salience))
    if max_salience is not None:
        sql += " AND salience <= ?"
        args.append(float(max_salience))
    period_from, period_to = bounds(qs)
    if period_from or (qs.get("to") or [""])[0]:
        sql += " AND last_updated_ts >= ? AND last_updated_ts <= ?"
        args.extend((period_from, period_to))
    sql += " ORDER BY salience DESC, last_updated_ts DESC LIMIT ?"
    args.append(limit)
    conn = _connect(db_path)
    try:
        rows = conn.execute(sql, tuple(args)).fetchall()
        schema_ids = [int(r["id"]) for r in rows]
        proto_map = _prototype_map(conn, schema_ids)
        nodes = [_schema_row_to_node(r, proto_map.get(int(r["id"]), [])) for r in rows]
        edges: list[dict[str, Any]] = []
        schema_id_set = set(schema_ids)
        ph_ids = ",".join(["?"] * len(schema_ids))
        if schema_ids and relations:
            ph_rel = ",".join(["?"] * len(relations))
            edge_rows = [
                r
                for r in conn.execute(
                    f"""
                    SELECT * FROM schema_relations
                    WHERE src_schema_id IN ({ph_ids})
                      AND relation IN ({ph_rel})
                    ORDER BY created_ts DESC
                    """,
                    tuple(schema_ids + relations),
                ).fetchall()
                if int(r["dst_schema_id"]) in schema_id_set
            ]
            for r in edge_rows:
                src = int(r["src_schema_id"])
                dst = int(r["dst_schema_id"])
                rel = str(r["relation"])
                edges.append(
                    {
                        "id": f"rel_{src}_{dst}_{rel}",
                        "source": f"sch_{src}",
                        "target": f"sch_{dst}",
                        "src_schema_id": src,
                        "dst_schema_id": dst,
                        "relation": rel,
                        "confidence": float(r["confidence"]),
                        "reason": r["reason"],
                        "created_ts": int(r["created_ts"]),
                    }
                )
        # Co-activation edges (Phase 2) — usage-based, queried separately from
        # schema_relations because they live in their own table with a different
        # lifecycle (Hebbian strengthen-and-decay, no confidence/reason fields).
        if schema_ids and "coactivated_with" in relations:
            try:
                coact_rows = conn.execute(
                    f"""
                    SELECT src_schema_id, dst_schema_id, weight
                    FROM schema_coactivation
                    WHERE src_schema_id IN ({ph_ids})
                       OR dst_schema_id IN ({ph_ids})
                    """,
                    tuple(schema_ids + schema_ids),
                ).fetchall()
                for r in coact_rows:
                    src = int(r["src_schema_id"])
                    dst = int(r["dst_schema_id"])
                    # Both ends must be visible -- an edge to a node that
                    # didn't make the cut (excluded by scope/status/salience
                    # filters) has no node to attach to. cytoscape() throws
                    # on a dangling source/target reference with no
                    # try/catch around it (_js.py drawGraph()), which kills
                    # the ENTIRE graph render, not just that one edge.
                    # schema_relations' query above already requires this
                    # (dst_schema_id IN schema_id_set); coactivation needs
                    # the same requirement on both ends, not just one.
                    if src not in schema_id_set or dst not in schema_id_set:
                        continue
                    edges.append(
                        {
                            "id": f"coact_{src}_{dst}",
                            "source": f"sch_{src}",
                            "target": f"sch_{dst}",
                            "src_schema_id": src,
                            "dst_schema_id": dst,
                            "relation": "coactivated_with",
                            "confidence": float(r["weight"]),
                            "reason": None,
                            "created_ts": None,
                        }
                    )
            except Exception:
                pass
        return {
            "nodes": nodes,
            "edges": edges,
            "limit": limit,
            "statuses": statuses,
            "relations": list(set(relations) | {"coactivated_with"}),
            "salience_filter": {"min": min_salience, "max": max_salience},
        }
    finally:
        conn.close()


def _optional_float(value: Any) -> float | None:
    try:
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _occurred_at(metadata: Any) -> int | None:
    """Return the client-supplied source time from decoded event metadata."""
    value = metadata.get("occurred_at") if isinstance(metadata, dict) else None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _schema_detail(db_path: str, schema_id: int) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM schemas WHERE id = ?", (schema_id,)).fetchone()
        if row is None:
            return {"error": "schema not found", "schema_id": schema_id}
        proto_map = _prototype_map(conn, [schema_id])
        schema = _schema_row_to_node(row, proto_map.get(schema_id, []))
        schema["clients"] = schema_clients(conn, [schema_id]).get(schema_id, [])
        evidence = [
            dict(r)
            for r in conn.execute(
                "SELECT se.*, re.content AS event_content, re.type AS event_type, "
                "re.ts AS event_ts, re.session_id AS event_session, "
                "re.metadata_json AS event_metadata_json "
                "FROM schema_evidence se "
                "LEFT JOIN raw_events re ON re.id = se.raw_event_id "
                "WHERE se.schema_id = ? ORDER BY se.weight DESC LIMIT 50",
                (schema_id,),
            ).fetchall()
        ]
        # Fill missing quote with event_content or episode metadata
        ep_ids = [e["episode_id"] for e in evidence if e.get("episode_id")]
        ep_meta: dict[int, dict[str, Any]] = {}
        if ep_ids:
            placeholders = ",".join(["?"] * len(ep_ids))
            ep_rows = conn.execute(
                f"SELECT id, metadata_json FROM episodic_memories WHERE id IN ({placeholders})",
                ep_ids,
            ).fetchall()
            for r in ep_rows:
                ep_meta[r["id"]] = _json_loads(r["metadata_json"], {})
        for ev in evidence:
            event_metadata = _json_dict(ev.pop("event_metadata_json", "{}"))
            ev["event_occurred_at"] = _occurred_at(event_metadata)
            eid = ev.get("episode_id")
            if eid and eid in ep_meta:
                meta = ep_meta[eid]
                ev["episode_kind"] = str(meta.get("kind", ""))
                ev["episode_session"] = str(meta.get("session_id", ""))
                if not ev.get("quote"):
                    ev["quote"] = str(meta.get("text", meta.get("content", "")))[:300]
            # Fallback: when episode_id is NULL (e.g. remember() with a live
            # session), use the raw_event's session_id from the LEFT JOIN.
            if not ev.get("episode_session"):
                ev["episode_session"] = str(ev.get("event_session") or "")
            ev["session_id"] = ev.get("session_id") or ev["episode_session"] or None
            ev["has_text"] = bool(str(ev.get("quote") or ev.get("event_content") or "").strip())
        evidence_total = int(
            conn.execute(
                "SELECT COUNT(*) FROM schema_evidence WHERE schema_id = ?", (schema_id,)
            ).fetchone()[0]
        )
        ev_sessions = sorted({e["session_id"] for e in evidence if e.get("session_id")})
        ev_goals: dict[str, str] = {}
        if ev_sessions:
            marks = ",".join("?" * len(ev_sessions))
            for g in conn.execute(
                "SELECT id, COALESCE(NULLIF(final_goal,''), NULLIF(initial_goal,''), NULLIF(goal,''), '') AS g"
                f" FROM sessions WHERE id IN ({marks})",
                ev_sessions,
            ):
                ev_goals[g["id"]] = g["g"]
        for ev in evidence:
            ev["session_goal"] = ev_goals.get(ev.get("session_id") or "", "")
        # Collect scopes this schema was actually recalled in
        schema["recalled_scopes"] = []
        try:
            scope_rows = conn.execute(
                "SELECT DISTINCT cre.scope_id FROM context_recall_items cri "
                "JOIN context_recall_events cre ON cre.context_id = cri.context_id "
                "WHERE cri.memory_id IN (?, ?) AND cri.admitted = 1 AND cre.scope_id IS NOT NULL "
                "ORDER BY cre.scope_id LIMIT 30",
                (str(schema_id), f"sch_{schema_id}"),
            ).fetchall()
            schema["recalled_scopes"] = [str(r["scope_id"]) for r in scope_rows]
        except Exception:
            pass
        outgoing = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM schema_relations WHERE src_schema_id = ? ORDER BY created_ts DESC",
                (schema_id,),
            ).fetchall()
        ]
        incoming = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM schema_relations WHERE dst_schema_id = ? ORDER BY created_ts DESC",
                (schema_id,),
            ).fetchall()
        ]
        # Co-activation edges (Phase 2)
        coact_outgoing: list[dict[str, Any]] = []
        coact_incoming: list[dict[str, Any]] = []
        try:
            coact_outgoing = [
                {
                    "src_schema_id": int(r["src_schema_id"]),
                    "dst_schema_id": int(r["dst_schema_id"]),
                    "relation": "coactivated_with",
                    "weight": float(r["weight"]),
                }
                for r in conn.execute(
                    "SELECT src_schema_id, dst_schema_id, weight FROM schema_coactivation WHERE src_schema_id = ?",
                    (schema_id,),
                ).fetchall()
            ]
            coact_incoming = [
                {
                    "src_schema_id": int(r["src_schema_id"]),
                    "dst_schema_id": int(r["dst_schema_id"]),
                    "relation": "coactivated_with",
                    "weight": float(r["weight"]),
                }
                for r in conn.execute(
                    "SELECT src_schema_id, dst_schema_id, weight FROM schema_coactivation WHERE dst_schema_id = ?",
                    (schema_id,),
                ).fetchall()
            ]
        except Exception:
            pass
        retrievals: list[dict[str, Any]] = []
        feedback: list[dict[str, Any]] = []
        try:
            retrievals = [
                dict(r)
                for r in conn.execute(
                    "SELECT r.context_id AS retrieval_id, r.retrieval_type, r.session_id, "
                    "r.scope_id, r.created_at, i.pathway, i.reason, "
                    "COALESCE(NULLIF(r.query, ''), NULLIF(r.goal, ''), 'Context exposure') AS task_preview "
                    "FROM context_recall_items i JOIN context_recall_events r "
                    "ON r.context_id = i.context_id "
                    "WHERE i.memory_id IN (?, ?) AND i.admitted = 1 "
                    "ORDER BY r.created_at DESC LIMIT 50",
                    (f"sch_{schema_id}", str(schema_id)),
                ).fetchall()
            ]
        except sqlite3.Error:
            pass
        try:
            feedback = [
                dict(r)
                for r in conn.execute(
                    "SELECT event_id, retrieval_id, assessment, effect, stale_reason, "
                    "replacement_target_id, reason, status, created_at "
                    "FROM feedback_events WHERE target_kind = 'memory' "
                    "AND target_id IN (?, ?) ORDER BY created_at DESC LIMIT 50",
                    (f"sch_{schema_id}", str(schema_id)),
                ).fetchall()
            ]
        except sqlite3.Error:
            pass
        latest_feedback: dict[str, dict[str, Any]] = {}
        for item in feedback:
            if item.get("status") == "accepted":
                latest_feedback[str(item["retrieval_id"])] = item
        for item in retrievals:
            item["feedback"] = latest_feedback.get(str(item["retrieval_id"]))
        try:
            schema["use_history_totals"] = history(occasions(conn), "memory", f"sch_{schema_id}")
        except sqlite3.Error as exc:
            schema["use_history_totals"] = {"available": False, "unavailable_reason": str(exc)}
        sessions_linked: list[dict[str, Any]] = []
        sessions_total = 0
        try:
            sessions_linked, sessions_total = _memory_sessions(conn, schema_id)
        except sqlite3.Error:
            pass
        # --- connections: de-duplicated, with preview/status of the other memory ---
        edges: dict[tuple[int, str], dict[str, Any]] = {}
        for direction, rows_ in (
            ("out", outgoing + coact_outgoing),
            ("in", incoming + coact_incoming),
        ):
            for r in rows_:
                other = int(r["dst_schema_id"] if direction == "out" else r["src_schema_id"])
                key = (other, str(r.get("relation")))
                edge = edges.get(key)
                if edge is None:
                    edges[key] = {
                        "schema_id": other,
                        "id": f"sch_{other}",
                        "relation": r.get("relation"),
                        "direction": direction,
                        "weight": r.get("weight", r.get("confidence")),
                        "reason": r.get("reason"),
                    }
                elif edge["direction"] != direction:
                    edge["direction"] = "both"
        previews: dict[int, sqlite3.Row] = {}
        if edges:
            others = sorted({k[0] for k in edges})
            marks = ",".join("?" * len(others))
            for r in conn.execute(
                f"SELECT id, content_text, status FROM schemas WHERE id IN ({marks})", others
            ):
                previews[r["id"]] = r
        connections = []
        for edge in edges.values():
            row_ = previews.get(edge["schema_id"])
            edge["preview"] = _short_preview(row_["content_text"], 100) if row_ else ""
            edge["status"] = row_["status"] if row_ else "deleted"
            connections.append(edge)
        # --- truth maintenance: why a memory is stale / what replaced it ---
        stale_fb = next(
            (
                f
                for f in feedback
                if f.get("status") == "accepted" and f.get("assessment") == "stale"
            ),
            None,
        )
        replacement = next(
            (
                f["replacement_target_id"]
                for f in feedback
                if f.get("status") == "accepted" and f.get("replacement_target_id")
            ),
            None,
        )
        feedback_reasons = [
            {
                "assessment": f.get("assessment"),
                "stale_reason": f.get("stale_reason"),
                "reason": f.get("reason"),
                "retrieval_id": f.get("retrieval_id"),
                "created_at": f.get("created_at"),
            }
            for f in feedback
            if f.get("status") == "accepted" and (f.get("reason") or f.get("stale_reason"))
        ][:20]
        return {
            "schema": schema,
            "evidence": evidence,
            "evidence_total": evidence_total,
            "connections": connections,
            "stale_reason": schema.get("stale_reason") or (stale_fb or {}).get("stale_reason"),
            "replacement_memory_id": replacement,
            "feedback_reasons": feedback_reasons,
            "sessions": sessions_linked,
            "sessions_total": sessions_total,
            "outgoing": outgoing,
            "incoming": incoming,
            "coact_outgoing": coact_outgoing,
            "coact_incoming": coact_incoming,
            "retrievals": retrievals,
            "feedback": feedback,
        }
    finally:
        conn.close()


# Dashboard hard deletion is deliberately local-only and always preceded by a
# preview. Procedures are embedded in task_complete raw-event metadata rather
# than living in their own table, so their definition is removed in-place.
_DROP_REFERENCE = object()
_SNAPSHOT_JSON_FIELDS = [
    ("context_recall_events", "context_id", "memory_ids_json"),
    ("context_recall_events", "context_id", "response_json"),
    ("context_recall_events", "context_id", "suppressed_json"),
    ("retrieval_continuations", "cursor_id", "candidates_json"),
]
_FEEDBACK_JSON_FIELDS = [
    ("context_feedback_events", "id", name)
    for name in (
        "used_memory_ids_json",
        "irrelevant_memory_ids_json",
        "stale_memory_ids_json",
        "wrong_memory_ids_json",
        "used_procedure_ids_json",
        "irrelevant_procedure_ids_json",
        "stale_procedure_ids_json",
        "wrong_procedure_ids_json",
    )
]


def _short_preview(value: Any, limit: int = 180) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else f"{text[:limit - 1]}…"


def _remove_entity_reference(value: Any, entity_id: str) -> tuple[Any, bool]:
    if isinstance(value, list):
        result, changed = [], False
        for item in value:
            if item == entity_id:
                changed = True
                continue
            cleaned, item_changed = _remove_entity_reference(item, entity_id)
            if cleaned is _DROP_REFERENCE:
                changed = True
                continue
            result.append(cleaned)
            changed = changed or item_changed
        return result, changed
    if isinstance(value, dict):
        if any(value.get(key) == entity_id for key in ("id", "memory_id", "procedure_id")):
            return _DROP_REFERENCE, True
        result, changed = {}, False
        for key, item in value.items():
            if item == entity_id and key in {
                "memory_id",
                "procedure_id",
                "target_id",
                "replacement_target_id",
            }:
                changed = True
                continue
            cleaned, item_changed = _remove_entity_reference(item, entity_id)
            if cleaned is _DROP_REFERENCE:
                changed = True
                continue
            result[key] = cleaned
            changed = changed or item_changed
        return result, changed
    return value, False


def _json_reference_rows(
    conn: sqlite3.Connection, entity_id: str, fields: list[tuple[str, str, str]]
) -> list[dict[str, Any]]:
    affected: list[dict[str, Any]] = []
    for table, id_column, json_column in fields:
        for row in conn.execute(f"SELECT {id_column}, {json_column} FROM {table}").fetchall():
            decoded = _json_loads(row[json_column], None)
            if decoded is not None and _remove_entity_reference(decoded, entity_id)[1]:
                affected.append(
                    {
                        "kind": table.replace("_", " "),
                        "id": str(row[id_column]),
                        "action": "reference removed",
                        "preview": _short_preview(decoded),
                    }
                )
    return affected


def _scrub_json_references(
    conn: sqlite3.Connection, entity_id: str, fields: list[tuple[str, str, str]]
) -> None:
    for table, id_column, json_column in fields:
        for row in conn.execute(f"SELECT {id_column}, {json_column} FROM {table}").fetchall():
            decoded = _json_loads(row[json_column], None)
            if decoded is None:
                continue
            cleaned, changed = _remove_entity_reference(decoded, entity_id)
            if changed:
                conn.execute(
                    f"UPDATE {table} SET {json_column}=? WHERE {id_column}=?",
                    (json.dumps(cleaned, ensure_ascii=False), row[id_column]),
                )


def _preview_summary(affected: list[dict[str, Any]]) -> dict[str, int]:
    summary: dict[str, int] = {}
    for item in affected:
        summary[item["action"]] = summary.get(item["action"], 0) + 1
    return summary


def _schema_delete_preview_conn(conn: sqlite3.Connection, schema_id: int) -> dict[str, Any]:
    row = conn.execute("SELECT content_text FROM schemas WHERE id=?", (schema_id,)).fetchone()
    if row is None:
        return {"error": "schema not found", "schema_id": schema_id}
    entity_id, affected = f"sch_{schema_id}", []
    for table, where, params, kind in (
        ("schema_evidence", "schema_id=?", (schema_id,), "evidence link"),
        ("schema_prototype_map", "schema_id=?", (schema_id,), "prototype link"),
        (
            "schema_relations",
            "src_schema_id=? OR dst_schema_id=?",
            (schema_id, schema_id),
            "memory relation",
        ),
        (
            "schema_coactivation",
            "src_schema_id=? OR dst_schema_id=?",
            (schema_id, schema_id),
            "co-activation link",
        ),
        ("schema_retrieval_evidence", "schema_id=?", (schema_id,), "retrieval evidence"),
    ):
        try:
            count = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[
                0
            ]
        except sqlite3.Error:
            count = 0
        affected.extend(
            {"kind": kind, "id": f"{table}:{n + 1}", "action": "deleted", "preview": kind}
            for n in range(count)
        )
    for item in conn.execute(
        "SELECT context_id, content_text FROM context_recall_items WHERE memory_id IN (?, ?)",
        (entity_id, str(schema_id)),
    ).fetchall():
        affected.append(
            {
                "kind": "retrieval item",
                "id": str(item["context_id"]),
                "action": "deleted",
                "preview": _short_preview(item["content_text"]),
            }
        )
    for item in conn.execute(
        "SELECT event_id, reason, contribution FROM feedback_events WHERE (target_kind='memory' AND target_id IN (?, ?)) OR replacement_target_id IN (?, ?)",
        (entity_id, str(schema_id), entity_id, str(schema_id)),
    ).fetchall():
        affected.append(
            {
                "kind": "feedback event",
                "id": str(item["event_id"]),
                "action": "deleted",
                "preview": _short_preview(item["reason"] or item["contribution"]),
            }
        )
    affected.extend(
        _json_reference_rows(conn, entity_id, _SNAPSHOT_JSON_FIELDS + _FEEDBACK_JSON_FIELDS)
    )
    return {
        "entity": {
            "kind": "memory",
            "id": entity_id,
            "preview": _short_preview(row["content_text"]),
        },
        "affected": affected,
        "summary": _preview_summary(affected),
    }


def _schema_delete_preview(db_path: str, schema_id: int) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        return _schema_delete_preview_conn(conn, schema_id)
    finally:
        conn.close()


def _delete_schema_action(db_path: str, schema_id: int) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        preview = _schema_delete_preview_conn(conn, schema_id)
        if preview.get("error"):
            return preview
        entity_id = f"sch_{schema_id}"
        conn.execute(
            "DELETE FROM context_recall_items WHERE memory_id IN (?, ?)",
            (entity_id, str(schema_id)),
        )
        conn.execute(
            "DELETE FROM feedback_events WHERE (target_kind='memory' AND target_id IN (?, ?)) OR replacement_target_id IN (?, ?)",
            (entity_id, str(schema_id), entity_id, str(schema_id)),
        )
        _scrub_json_references(conn, entity_id, _SNAPSHOT_JSON_FIELDS + _FEEDBACK_JSON_FIELDS)
        conn.execute("DELETE FROM schemas WHERE id=?", (schema_id,))
        conn.commit()
        return {"deleted": True, "entity": preview["entity"], "summary": preview["summary"]}
    finally:
        conn.close()


def _procedure_source(conn: sqlite3.Connection, procedure_id: str) -> sqlite3.Row | None:
    if not procedure_id.startswith("proc_"):
        return None
    for row in conn.execute(
        "SELECT id, metadata_json FROM raw_events WHERE session_id=? AND type='task_complete' ORDER BY id DESC",
        (procedure_id.removeprefix("proc_"),),
    ).fetchall():
        if isinstance(_json_dict(row["metadata_json"]).get("procedure"), dict):
            return row
    return None


def _procedure_delete_preview_conn(conn: sqlite3.Connection, procedure_id: str) -> dict[str, Any]:
    source = _procedure_source(conn, procedure_id)
    if source is None:
        return {"error": "procedure not found", "procedure_id": procedure_id}
    procedure = _json_dict(source["metadata_json"]).get("procedure") or {}
    affected = [
        {
            "kind": "procedure definition",
            "id": str(source["id"]),
            "action": "deleted",
            "preview": _short_preview(procedure.get("summary")),
        }
    ]
    for item in conn.execute(
        "SELECT context_id, content_text FROM context_recall_items WHERE memory_id=?",
        (procedure_id,),
    ).fetchall():
        affected.append(
            {
                "kind": "retrieval item",
                "id": str(item["context_id"]),
                "action": "deleted",
                "preview": _short_preview(item["content_text"]),
            }
        )
    for item in conn.execute(
        "SELECT event_id, reason, contribution FROM feedback_events WHERE (target_kind='procedure' AND target_id=?) OR replacement_target_id=?",
        (procedure_id, procedure_id),
    ).fetchall():
        affected.append(
            {
                "kind": "feedback event",
                "id": str(item["event_id"]),
                "action": "deleted",
                "preview": _short_preview(item["reason"] or item["contribution"]),
            }
        )
    affected.extend(
        _json_reference_rows(
            conn,
            procedure_id,
            [("raw_events", "id", "metadata_json")] + _SNAPSHOT_JSON_FIELDS + _FEEDBACK_JSON_FIELDS,
        )
    )
    return {
        "entity": {
            "kind": "procedure",
            "id": procedure_id,
            "preview": _short_preview(procedure.get("summary")),
        },
        "affected": affected,
        "summary": _preview_summary(affected),
    }


def _procedure_delete_preview(db_path: str, procedure_id: str) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        return _procedure_delete_preview_conn(conn, procedure_id)
    finally:
        conn.close()


def _delete_procedure_action(db_path: str, procedure_id: str) -> dict[str, Any]:
    conn = _connect(db_path)
    try:
        preview = _procedure_delete_preview_conn(conn, procedure_id)
        if preview.get("error"):
            return preview
        source = _procedure_source(conn, procedure_id)
        if source is None:
            return {"error": "procedure not found", "procedure_id": procedure_id}
        source_metadata = _json_dict(source["metadata_json"])
        source_metadata.pop("procedure", None)
        conn.execute(
            "UPDATE raw_events SET metadata_json=? WHERE id=?",
            (json.dumps(source_metadata, ensure_ascii=False), source["id"]),
        )
        conn.execute("DELETE FROM context_recall_items WHERE memory_id=?", (procedure_id,))
        conn.execute(
            "DELETE FROM feedback_events WHERE (target_kind='procedure' AND target_id=?) OR replacement_target_id=?",
            (procedure_id, procedure_id),
        )
        _scrub_json_references(
            conn,
            procedure_id,
            [("raw_events", "id", "metadata_json")] + _SNAPSHOT_JSON_FIELDS + _FEEDBACK_JSON_FIELDS,
        )
        conn.commit()
        return {"deleted": True, "entity": preview["entity"], "summary": preview["summary"]}
    finally:
        conn.close()


def _generalization_payload(db_path: str) -> dict[str, Any]:
    """Return cross-scope generalization stats: stage distribution + scope registry."""
    if not os.path.exists(db_path):
        return {"stage_distribution": {}, "scope_registry": [], "top_promoted": []}
    conn = _connect(db_path)
    try:
        # Stage distribution across active schemas
        stage_rows = conn.execute(
            "SELECT generalization_stage AS stage, COUNT(*) AS n "
            "FROM schemas WHERE status = 'active' "
            "GROUP BY generalization_stage ORDER BY generalization_stage"
        ).fetchall()
        stage_dist = {int(r["stage"]): int(r["n"]) for r in stage_rows}

        # Scope registry (may not exist on older DBs)
        reg_rows: list[dict[str, Any]] = []
        try:
            reg_rows = [
                {
                    "scope_id": str(r["scope_id"]),
                    "scope_kind": r["scope_kind"],
                    "session_count": int(r["session_count"]),
                    "recall_count": int(r["recall_count"]),
                    "last_active_ts": int(r["last_active_ts"]),
                    "first_seen_ts": int(r["first_seen_ts"]),
                }
                for r in conn.execute(
                    "SELECT * FROM scope_registry ORDER BY last_active_ts DESC"
                ).fetchall()
            ]
        except Exception:
            pass

        # Top promoted schemas (stage >= 1), sorted by breadth
        promoted_rows = conn.execute("""
            SELECT id, content_text, scope_id, generalization_stage,
                   salience, facets_json
            FROM schemas
            WHERE generalization_stage >= 1 AND status = 'active'
            ORDER BY generalization_stage DESC, salience DESC
            LIMIT 50
            """).fetchall()
        top_promoted = []
        for r in promoted_rows:
            facets = _json_loads(r["facets_json"], {})
            top_promoted.append(
                {
                    "id": f"sch_{int(r['id'])}",
                    "schema_id": int(r["id"]),
                    "content": str(r["content_text"])[:200],
                    "scope": r["scope_id"],
                    "stage": int(r["generalization_stage"]),
                    "salience": float(r["salience"]),
                    "distinct_scope_count": int(facets.get("distinct_scope_count", 0)),
                    "distinct_scope_kind_count": int(facets.get("distinct_scope_kind_count", 0)),
                    "scope_breadth_pct": float(facets.get("scope_breadth_pct", 0.0)),
                    "scope_kind_breadth_pct": float(facets.get("scope_kind_breadth_pct", 0.0)),
                    "cross_scope_recall_count": int(facets.get("cross_scope_recall_count", 0)),
                }
            )

        total_active = sum(stage_dist.values())
        promoted_count = sum(v for k, v in stage_dist.items() if k >= 1)
        global_count = stage_dist.get(3, 0)

        return {
            "stage_distribution": stage_dist,
            "scope_registry": reg_rows,
            "top_promoted": top_promoted,
            "summary": {
                "total_active_schemas": total_active,
                "promoted_schemas": promoted_count,
                "global_schemas": global_count,
                "total_known_scopes": len(reg_rows),
                "total_scope_kinds": len({r["scope_kind"] for r in reg_rows if r["scope_kind"]}),
            },
        }
    finally:
        conn.close()


def _worker_chart_buckets(conn: sqlite3.Connection, range_key: str, now: int) -> dict[str, Any]:
    """Bucket worker outcomes over a time window, mirroring the Overview histogram.

    Returns zero-filled per-bucket aggregates (created / reinforced / skipped
    plus decayed, pass and error counts). Bucketing is
    required to make a selected range meaningful: the raw runs table is so dense
    (often 100-260 passes per day) that the most recent 50 passes always sit in
    the last ~1-2 days, so plotting raw runs would keep every range pinned to a
    short window.
    """
    if range_key in _WORKER_BUCKET_RANGES:
        window_s, bucket_s = _WORKER_BUCKET_RANGES[range_key]
        window_start = now - window_s
    else:
        earliest = conn.execute("SELECT MIN(started_ts) AS m FROM worker_runs").fetchone()
        earliest_ts = int(earliest["m"]) if earliest and earliest["m"] else now
        window_start = min(earliest_ts, now)
        window_s = now - earliest_ts
        if window_s <= 60 * 86400:
            bucket_s = 86400
        elif window_s <= 2 * 365 * 86400:
            bucket_s = 7 * 86400
        else:
            bucket_s = 30 * 86400

    first_bucket = (window_start // bucket_s) * bucket_s
    all_ts: list[int] = []
    t = first_bucket
    while t <= now:
        all_ts.append(t)
        t += bucket_s

    rows = conn.execute(
        """SELECT (started_ts / ?) * ? AS bucket_ts,
                  SUM(schemas_created) AS created,
                  SUM(schemas_reinforced) AS reinforced,
                  SUM(schemas_skipped) AS skipped,
                  SUM(schemas_decayed) AS decayed,
                  COUNT(*) AS pass_count,
                  SUM(CASE WHEN error_text IS NOT NULL THEN 1 ELSE 0 END) AS errors
           FROM worker_runs
           WHERE started_ts >= ? AND started_ts <= ?
           GROUP BY bucket_ts ORDER BY bucket_ts""",
        (bucket_s, bucket_s, first_bucket, now),
    ).fetchall()
    counts = {int(r["bucket_ts"]): r for r in rows}

    buckets = []
    for ts in all_ts:
        r = counts.get(ts)
        buckets.append(
            {
                "ts": ts,
                "created": int(r["created"] or 0) if r else 0,
                "reinforced": int(r["reinforced"] or 0) if r else 0,
                "skipped": int(r["skipped"] or 0) if r else 0,
                "decayed": int(r["decayed"] or 0) if r else 0,
                "pass_count": int(r["pass_count"] or 0) if r else 0,
                "errors": int(r["errors"] or 0) if r else 0,
            }
        )
    stacked_max = max(
        (b["created"] + b["reinforced"] for b in buckets),
        default=0,
    )
    return {
        "buckets": buckets,
        "bucket_seconds": bucket_s,
        "stacked_max": stacked_max,
        "window_start": first_bucket,
        "now_ts": now,
        "range": range_key,
        "pass_count_total": sum(b["pass_count"] for b in buckets),
    }


def _worker_runs_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return worker consolidation run history and summary statistics.

    Query params:
        - limit: maximum number of runs to return (1..200, default 50)
        - range: restrict the run list and the time-bucketed chart to "1w",
          "1m", or "1y". Any other value (including "all") leaves them
          unbounded in time. Summary/trigger statistics are always computed
          over the whole table, matching the Overview stat cards.

    Returns a ``chart`` object with zero-filled time buckets so the Worker chart
    can actually honor the selected range even when thousands of runs fit inside it.
    """
    if not os.path.exists(db_path):
        return {"runs": [], "summary": {}}
    limit = max(1, min(200, _qs_int(qs, "limit", 50)))
    sort = (qs.get("sort") or ["started"])[0].strip()
    direction = (qs.get("dir") or ["desc"])[0].strip().lower()
    run_sorts = {
        "started": "started_ts",
        "duration": "duration_ms",
        "result": "error_text",
        "episodes": "episodes_processed",
        "formed": "schemas_created",
        "reinforced": "schemas_reinforced",
        "decayed": "schemas_decayed",
        "retired": "schemas_decayed",  # alias of "decayed"
        "errors": "error_text",
        "skipped": "schemas_skipped",
        "pass": "id",
        "error_category": "error_text",
    }
    if sort not in run_sorts:
        sort = "started"
    if direction not in {"asc", "desc"}:
        direction = "desc"
    range_key = qs.get("range", ["all"])[0]
    window_s = _WORKER_RANGES.get(range_key)
    where = ""
    params: list[int] = []
    if window_s is not None:
        where = " WHERE started_ts >= ?"
        params = [int(time.time()) - window_s]
    now = int(time.time())
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            f"SELECT * FROM worker_runs{where} ORDER BY {run_sorts[sort]} {direction.upper()}, started_ts DESC, id DESC LIMIT ?",
            params + [limit],
        ).fetchall()
        runs = [dict(r) for r in rows]
        status_row = conn.execute(
            "SELECT COUNT(*) AS total_passes, MAX(started_ts) AS last_ts,"
            " SUM(CASE WHEN ended_ts IS NOT NULL AND error_text IS NULL THEN 1 ELSE 0 END)"
            " AS successful_passes,"
            " SUM(CASE WHEN error_text IS NOT NULL THEN 1 ELSE 0 END) AS failed_passes,"
            " SUM(CASE WHEN ended_ts IS NULL THEN 1 ELSE 0 END) AS incomplete_passes"
            " FROM worker_runs"
        ).fetchone()
        totals_row = conn.execute(
            "SELECT SUM(prototypes_processed) AS prototypes_processed,"
            " SUM(episodes_processed) AS episodes_processed,"
            " SUM(schemas_created) AS schemas_created,"
            " SUM(schemas_reinforced) AS schemas_reinforced,"
            " SUM(schemas_skipped) AS schemas_skipped,"
            " SUM(schemas_decayed) AS schemas_decayed,"
            " AVG(duration_ms) AS avg_ms"
            " FROM worker_runs WHERE ended_ts IS NOT NULL AND error_text IS NULL"
        ).fetchone()
        recent_cutoff = now - 7 * 86400
        recent_rows = conn.execute(
            "SELECT ended_ts, error_text, duration_ms FROM worker_runs WHERE started_ts >= ?",
            (recent_cutoff,),
        ).fetchall()
        recent_durations = sorted(
            float(row["duration_ms"])
            for row in recent_rows
            if row["duration_ms"] is not None
            and row["ended_ts"] is not None
            and row["error_text"] is None
        )
        if recent_durations:
            p95_index = min(
                len(recent_durations) - 1, max(0, int(len(recent_durations) * 0.95) - 1)
            )
            recent_duration_ms = (
                recent_durations[p95_index]
                if len(recent_durations) >= 4
                else recent_durations[len(recent_durations) // 2]
            )
            recent_duration_stat = "p95" if len(recent_durations) >= 4 else "median"
        else:
            recent_duration_ms = None
            recent_duration_stat = "median"
        finished = conn.execute(
            "SELECT duration_ms, error_text, ended_ts FROM worker_runs WHERE ended_ts IS NOT NULL"
        ).fetchall()
        durations = [float(r["duration_ms"]) for r in finished if r["duration_ms"] is not None]
        trigger_counts = {
            str(r["triggered_by"]): int(r["count"])
            for r in conn.execute(
                "SELECT triggered_by, COUNT(*) AS count FROM worker_runs "
                "GROUP BY triggered_by ORDER BY count DESC"
            ).fetchall()
        }
        worker_processes = [p for p in _slowave_processes() if p["kind"] == "worker"]

        def _total(name: str) -> int:
            return int(totals_row[name] or 0) if totals_row else 0

        return {
            "runs": runs,
            "sort": sort,
            "sort_direction": direction,
            "chart": _worker_chart_buckets(conn, range_key, now),
            "worker": {
                "observed_at": now,
                "running": bool(worker_processes),
                "process_count": len(worker_processes),
                "processes": worker_processes,
            },
            "trigger_counts": trigger_counts,
            "summary": {
                "finished": len(finished),
                "finished_without_error": sum(not r["error_text"] for r in finished),
                "median_duration_ms": statistics.median(durations) if durations else None,
                "duration_samples": len(durations),
                "missing_durations": len(finished) - len(durations),
                "zero_durations": sum(d == 0 for d in durations),
                "last_completed_ts": max((r["ended_ts"] for r in finished), default=None),
                "total_passes": int(status_row["total_passes"] or 0) if status_row else 0,
                "successful_passes": (
                    int(status_row["successful_passes"] or 0) if status_row else 0
                ),
                "failed_passes": int(status_row["failed_passes"] or 0) if status_row else 0,
                "incomplete_passes": (
                    int(status_row["incomplete_passes"] or 0) if status_row else 0
                ),
                "last_run_ts": status_row["last_ts"] if status_row else None,
                "total_prototypes_processed": _total("prototypes_processed"),
                "total_episodes_processed": _total("episodes_processed"),
                "total_schemas_created": _total("schemas_created"),
                "total_schemas_reinforced": _total("schemas_reinforced"),
                "total_schemas_skipped": _total("schemas_skipped"),
                "total_schemas_decayed": _total("schemas_decayed"),
                "avg_duration_ms": (
                    round(float(totals_row["avg_ms"] or 0), 1) if totals_row else 0
                ),
                "recent_7d": {
                    "runs": len(recent_rows),
                    "successful": sum(
                        1
                        for row in recent_rows
                        if row["ended_ts"] is not None and row["error_text"] is None
                    ),
                    "failed": sum(1 for row in recent_rows if row["error_text"] is not None),
                    "incomplete": sum(
                        1
                        for row in recent_rows
                        if row["ended_ts"] is None and row["error_text"] is None
                    ),
                    "duration_ms": (
                        round(recent_duration_ms, 1) if recent_duration_ms is not None else None
                    ),
                    "duration_stat": recent_duration_stat,
                },
            },
        }
    except sqlite3.Error:
        return {"runs": [], "summary": {}}
    finally:
        conn.close()


def _episodes_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return paginated episode list."""
    if not os.path.exists(db_path):
        return {"episodes": [], "total": 0}
    limit = max(1, min(200, _qs_int(qs, "limit", 50)))
    offset = max(0, _qs_int(qs, "offset", 0))
    search = (qs.get("q") or [""])[0].strip()
    conn = _connect(db_path)
    try:
        base_sql = "FROM episodic_memories e LEFT JOIN raw_events r ON r.id = e.event_id"
        base_params: list[Any] = []
        if search:
            base_sql += " WHERE e.metadata_json LIKE ?"
            base_params.append(f"%{search}%")
        total_row = conn.execute(f"SELECT COUNT(*) AS n {base_sql}", base_params).fetchone()
        rows = conn.execute(
            f"SELECT e.id, e.event_id, e.ts, e.ts AS recorded_at, e.salience, e.recalled_count, "
            f"e.metadata_json, r.metadata_json AS event_metadata_json {base_sql} "
            f"ORDER BY e.ts DESC LIMIT ? OFFSET ?",
            base_params + [limit, offset],
        ).fetchall()
        episodes = []
        for r in rows:
            rec = dict(r)
            meta = _json_loads(rec.pop("metadata_json", None), {})
            event_meta = _json_dict(rec.pop("event_metadata_json", "{}"))
            rec["occurred_at"] = _occurred_at(meta) or _occurred_at(event_meta)
            rec["content_preview"] = str(
                meta.get(
                    "text",
                    meta.get(
                        "content",
                        f"{meta.get('kind', '')} session={meta.get('session_id', '')}",
                    ),
                )
            )[:200]
            rec["type"] = str(meta.get("type", meta.get("event_type", "")))
            rec["session_id"] = str(meta.get("session_id", rec.get("event_id", "")))
            episodes.append(rec)
        return {
            "episodes": episodes,
            "total": int(total_row["n"]) if total_row else 0,
        }
    finally:
        conn.close()


def _activity_bucket_minutes(window_seconds: int) -> int:
    """Home activity bucket size; shared adaptive ladder keeps ~12-40 bars."""

    return activity_bucket_seconds(window_seconds) // 60


def _home_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Shape conservative Home observations without inventing lifecycle transitions."""

    requested_hours = (qs.get("hours") or ["all"])[0].strip().lower()
    all_time = requested_hours == "all"
    hours = None if all_time else max(1, min(24 * 365, _qs_int(qs, "hours", 3)))
    scope = (qs.get("scope") or [""])[0].strip()
    now = int(time.time())
    since = (
        _earliest_memory_history_ts(db_path, fallback=now) if all_time else now - int(hours) * 3600
    )
    activity_bucket_minutes = _activity_bucket_minutes(max(1, now - since))
    exists = os.path.exists(db_path)
    status = _status_payload(db_path)
    database = _db_health(db_path)
    workers = _worker_runs_payload(db_path, {"limit": ["10"], "range": ["1m"]})
    base = {
        "observed_at": now,
        "window": {"from": since, "to": now, "hours": hours},
        "status": status,
        "database": database,
        "workers": workers,
        "attention": [],
        "recent_changes": [],
        "at_a_glance": {},
        "activity": (
            _pulse_payload(
                db_path,
                {
                    "hours": ["all" if all_time else str(hours)],
                    "bucket_m": [str(activity_bucket_minutes)],
                    "scope": [scope],
                },
            )
            if exists
            else {"channels": {}, "window_start": since, "now_ts": now}
        ),
    }
    if not exists:
        return base
    conn = _connect(db_path)
    try:
        scope_sql = " AND scope_id = ?" if scope else ""
        scope_args: list[Any] = [scope] if scope else []
        attention: list[dict[str, Any]] = []
        if database.get("integrity_status") == "needs_attention":
            attention.append(
                {
                    "kind": "database",
                    "title": "Database integrity needs attention",
                    "observed_at": database.get("checked_at") or now,
                    "rule": "Shown when SQLite integrity_check does not return ok.",
                    "href": "/diagnostics#database",
                }
            )
        runs = workers.get("runs") or []
        failed = next((run for run in runs if run.get("error_text")), None)
        if failed:
            attention.append(
                {
                    "kind": "maintenance",
                    "title": "A recent maintenance run failed",
                    "observed_at": failed.get("ended_ts") or failed.get("started_ts"),
                    "rule": "Shown for a recorded worker run with an error; idle installations are not flagged.",
                    "href": "/diagnostics#maintenance",
                }
            )
        try:
            incomplete = conn.execute(
                "SELECT COUNT(*) AS n, MAX(ended_ts) AS ts FROM sessions "
                "WHERE ended_ts IS NOT NULL AND feedback_status = 'incomplete'" + scope_sql,
                scope_args,
            ).fetchone()
            if incomplete and int(incomplete["n"] or 0):
                attention.append(
                    {
                        "kind": "feedback",
                        "title": f"Feedback incomplete in {int(incomplete['n'])} ended sessions",
                        "observed_at": incomplete["ts"],
                        "rule": "Counts ended sessions explicitly recorded with incomplete feedback; pending active sessions are excluded.",
                        "href": "/sessions?feedback=incomplete",
                    }
                )
        except sqlite3.Error:
            pass
        changes: list[dict[str, Any]] = []
        try:
            rows = conn.execute(
                "SELECT id, content_text, scope_id, status, first_formed_ts, last_updated_ts "
                "FROM schemas WHERE last_updated_ts >= ?"
                + scope_sql
                + " ORDER BY last_updated_ts DESC LIMIT 30",
                [since, *scope_args],
            ).fetchall()
            changes.extend(
                {
                    "kind": "memory",
                    "id": f"sch_{int(r['id'])}",
                    "title": (
                        "Memory formed"
                        if r["first_formed_ts"] == r["last_updated_ts"]
                        else "Memory state observed"
                    ),
                    "preview": r["content_text"],
                    "scope": r["scope_id"],
                    "state": r["status"],
                    "observed_at": r["last_updated_ts"],
                    "href": f"/memory/sch_{int(r['id'])}",
                    "source": "current memory timestamps",
                }
                for r in rows
            )
        except sqlite3.Error:
            pass
        try:
            rows = conn.execute(
                "SELECT context_id, retrieval_type, query, goal, scope_id, count_n, created_at "
                "FROM context_recall_events WHERE retrieval_type IN ('context','activate','recall') AND created_at >= ?"
                + scope_sql
                + " ORDER BY created_at DESC LIMIT 30",
                [since, *scope_args],
            ).fetchall()
            changes.extend(
                {
                    "kind": "retrieval",
                    "id": str(r["context_id"]),
                    "title": "Retrieval recorded",
                    "preview": r["query"] or r["goal"] or "Context exposure",
                    "scope": r["scope_id"],
                    "state": "No match" if int(r["count_n"] or 0) == 0 else "Recorded",
                    "observed_at": r["created_at"],
                    "href": f"/retrieval/{r['context_id']}",
                    "source": "retrieval snapshot",
                }
                for r in rows
            )
        except sqlite3.Error:
            pass
        try:
            rows = conn.execute(
                "SELECT id, COALESCE(final_goal, initial_goal, goal, '') AS goal, scope_id, "
                "outcome, feedback_status, ended_ts FROM sessions WHERE ended_ts >= ?"
                + scope_sql
                + " ORDER BY ended_ts DESC LIMIT 30",
                [since, *scope_args],
            ).fetchall()
            changes.extend(
                {
                    "kind": "activity",
                    "id": str(r["id"]),
                    "title": "Session completed",
                    "preview": r["goal"] or "Completed session",
                    "scope": r["scope_id"],
                    "state": r["feedback_status"] or r["outcome"] or "Complete",
                    "observed_at": r["ended_ts"],
                    "href": f"/sessions/{r['id']}",
                    "source": "session close",
                }
                for r in rows
            )
        except sqlite3.Error:
            pass
        try:
            from slowave.symbolic.procedural_memory import load_procedures

            procedures = load_procedures(conn, scope=scope or None)
            changes.extend(
                {
                    "kind": "procedure",
                    "id": str(item["id"]),
                    "title": "Procedure captured",
                    "preview": item.get("summary") or item.get("goal") or "Captured procedure",
                    "scope": item.get("scope_id"),
                    "state": "Captured",
                    "observed_at": item.get("created_at"),
                    "href": f"/procedures/{item['id']}",
                    "source": "session close procedure record",
                }
                for item in procedures
                if int(item.get("created_at") or 0) >= since
            )
        except (sqlite3.Error, ValueError):
            pass
        base["attention"] = attention
        base["recent_changes"] = sorted(
            changes, key=lambda item: int(item.get("observed_at") or 0), reverse=True
        )[:30]
        base["scope_breakdown"] = _scope_breakdown(conn)
        effectiveness_qs = dict(qs)
        effectiveness_qs["hours"] = ["all" if all_time else str(hours)]
        effectiveness_qs["from"] = [str(since)]
        effectiveness_qs["to"] = [str(now)]
        metrics = _effectiveness_payload(db_path, effectiveness_qs)
        base["effectiveness"] = metrics
        try:
            base["reuse"] = reuse_metrics(conn, since, now, scope)
        except sqlite3.Error:
            base["reuse"] = {}
        base["activity"] = metrics.get("chart", {})
        base["at_a_glance"] = {
            "current_memories": metrics.get("memory_total"),
            "current_procedures": metrics.get("procedure_total"),
            "active_scopes": metrics.get("active_scopes"),
        }
        return base
    finally:
        conn.close()


def _scopes_payload(db_path: str) -> dict[str, Any]:
    """List every distinct scope across retrievals and sessions for selection."""
    if not os.path.exists(db_path):
        return {"scopes": []}
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            "SELECT scope_id FROM context_recall_events "
            "WHERE scope_id IS NOT NULL AND scope_id <> '' "
            "UNION SELECT scope_id FROM sessions "
            "WHERE scope_id IS NOT NULL AND scope_id <> '' "
            "UNION SELECT scope_id FROM schemas "
            "WHERE scope_id IS NOT NULL AND scope_id <> '' "
            "ORDER BY scope_id"
        ).fetchall()
        return {"scopes": [str(r["scope_id"]) for r in rows]}
    except sqlite3.Error:
        return {"scopes": []}
    finally:
        conn.close()


def _effectiveness_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {"available": False}
    conn = _connect(db_path)
    try:
        return projection(conn, qs)
    except sqlite3.Error as exc:
        return {"available": False, "unavailable_reason": str(exc)}
    finally:
        conn.close()


_RETRIEVAL_SIGNAL_KEYS = (
    "used",
    "not_used",
    "unassessable",
    "irrelevant",
    "stale",
    "wrong",
    "helped",
    "no_effect",
    "harmed",
    "unknown",
)


def _retrieval_signal_expression(key: str) -> str:
    observed = (
        "(SELECT COUNT(*) FROM feedback_events f "
        f"WHERE f.retrieval_id = r.context_id AND {_latest_accepted_feedback_sql()} "
        f"AND EXISTS(SELECT 1 FROM ({delivered_sql()}) d WHERE d.context_id=r.context_id AND d.target_id=f.target_id AND d.target_kind=f.target_kind) "
        f"AND (f.assessment = '{key}' OR (f.target_kind='procedure' AND f.assessment='used' AND f.effect = '{key}'))"
        ")"
    )
    if key != "unknown":
        return observed
    return (
        f"({observed} + CASE WHEN NOT EXISTS ("
        f"SELECT 1 FROM ({delivered_sql()}) d JOIN feedback_events f ON f.retrieval_id=d.context_id "
        "AND f.target_kind=d.target_kind AND f.target_id=d.target_id "
        f"WHERE d.context_id=r.context_id AND {_latest_accepted_feedback_sql()} "
        "AND (f.assessment IS NOT NULL OR f.effect IS NOT NULL)"
        ") THEN 1 ELSE 0 END)"
    )


def _retrieval_effect_expression() -> str:
    """Rank the effect badge shown in the retrieval list from unknown to harmful."""
    eligible_feedback = (
        "SELECT 1 FROM feedback_events f WHERE f.retrieval_id=r.context_id "
        f"AND {_latest_accepted_feedback_sql()} "
        "AND f.assessment='used' AND f.target_kind='procedure' "
        f"AND EXISTS (SELECT 1 FROM ({delivered_sql()}) d "
        "WHERE d.context_id=r.context_id AND d.target_id=f.target_id "
        "AND d.target_kind=f.target_kind)"
    )
    branches = " ".join(
        f"WHEN EXISTS ({eligible_feedback} AND f.effect='{effect}') THEN {rank}"
        for effect, rank in (("harmed", 3), ("no_effect", 2), ("helped", 1))
    )
    return f"CASE {branches} ELSE 0 END"


def _retrieval_sort(qs: dict[str, list[str]]) -> tuple[str, str]:
    sort = (qs.get("sort") or ["when"])[0].strip()
    allowed = {
        "when",
        "task",
        "type",
        "scope",
        "activity",
        "result",
        "exposed",
        "memories_retrieved",
        "procedures_retrieved",
        "effect",
        "feedback",
    }
    allowed.update(_RETRIEVAL_SIGNAL_KEYS)
    if sort not in allowed:
        sort = "when"
    direction = (qs.get("dir") or ["desc"])[0].strip().lower()
    if direction not in {"asc", "desc"}:
        direction = "desc"
    return sort, direction


def _retrieval_filters(qs: dict[str, list[str]]) -> tuple[str, list[Any]]:
    clauses = ["r.retrieval_type IN ('context', 'activate', 'recall')"]
    args: list[Any] = []
    scope = (qs.get("scope") or [""])[0].strip()
    retrieval_type = (qs.get("type") or [""])[0].strip()
    feedback = (qs.get("feedback") or [""])[0].strip()
    no_match = (qs.get("no_match") or [""])[0].strip()
    contains = (qs.get("contains") or [""])[0].strip()
    if scope:
        clauses.append("r.scope_id = ?")
        args.append(scope)
    if retrieval_type:
        clauses.append("r.retrieval_type = ?")
        args.append(retrieval_type)
    if feedback == "complete":
        clauses.append(f"({complete_request_sql()})")
    elif feedback == "incomplete":
        clauses.append(f"NOT ({complete_request_sql()})")
    elif feedback == "partial":
        clauses.append(
            f"NOT ({complete_request_sql()}) AND EXISTS(SELECT 1 FROM feedback_events pf "
            "WHERE pf.retrieval_id=r.context_id AND pf.status='accepted' AND pf.target_kind != 'retrieval')"
        )
    elif feedback == "none":
        clauses.append(
            "NOT EXISTS(SELECT 1 FROM feedback_events pf WHERE pf.retrieval_id=r.context_id "
            "AND pf.status='accepted' AND pf.target_kind != 'retrieval')"
        )
    returned = (qs.get("returned") or [""])[0].strip()
    if returned == "none" and not no_match:
        no_match = "true"
    elif returned == "any" and not no_match:
        no_match = "false"
    if no_match == "true":
        clauses.append(
            f"NOT EXISTS(SELECT 1 FROM ({delivered_sql()}) d WHERE d.context_id=r.context_id)"
        )
    elif no_match == "false":
        clauses.append(
            f"EXISTS(SELECT 1 FROM ({delivered_sql()}) d WHERE d.context_id=r.context_id)"
        )
    if contains in {"memory", "procedure"}:
        kind = "procedure" if contains == "procedure" else "memory"
        clauses.append(
            f"EXISTS (SELECT 1 FROM ({delivered_sql()}) i WHERE i.context_id=r.context_id AND i.target_kind=?)"
        )
        args.append(kind)
    if (qs.get("include_internal") or ["true"])[0] != "true":
        clauses.append(
            "lower(COALESCE(r.query,'')) NOT LIKE '%<hook_prompt%' AND lower(COALESCE(r.query,'')) NOT LIKE '%slowave mandatory:%'"
        )
    from_ts, to_ts = bounds(qs)
    if from_ts:
        clauses.append("r.created_at >= ?")
        args.append(from_ts)
    if to_ts:
        clauses.append("r.created_at <= ?")
        args.append(to_ts)
    search = (qs.get("q") or [""])[0].strip().casefold()
    if search:
        clauses.append("(lower(COALESCE(r.query,'')) LIKE ? OR lower(COALESCE(r.goal,'')) LIKE ?)")
        args.extend((f"%{search}%", f"%{search}%"))
    return " AND ".join(clauses), args


def _effective_memory_page_size(conn: sqlite3.Connection, retrieval: dict[str, Any]) -> int | None:
    """Resolve the effective page size, including legacy rows without the field."""
    if retrieval.get("retrieval_type") != "context":
        return None
    value = retrieval.get("requested_page_size")
    if type(value) is int and 1 <= value <= 10:
        return value
    cursor_row = conn.execute(
        "SELECT candidates_json FROM retrieval_continuations "
        "WHERE retrieval_id = ? ORDER BY created_at LIMIT 1",
        (retrieval.get("context_id"),),
    ).fetchone()
    if cursor_row is not None:
        cursor_value = _json_dict(cursor_row["candidates_json"]).get("requested_page_size")
        if type(cursor_value) is int and 1 <= cursor_value <= 10:
            return cursor_value
    # Before requested_page_size was persisted, context retrievals used this
    # shared server default. Keep legacy dashboard rows consistent with that API.
    return DEFAULT_MEMORY_PAGE_SIZE


def _session_status(conn: sqlite3.Connection, session: dict[str, Any]) -> str:
    """running = no ended_ts; idle_closed = closed by the idle reaper without a commit; else ended."""
    if session.get("ended_ts") is None:
        return "running"
    flags = conn.execute(
        "SELECT MAX(kind='session_reaped'), MAX(kind='commit') FROM session_events WHERE session_id=?",
        (session["id"],),
    ).fetchone()
    verification = session.get("verification")
    if verification is None:
        verification = _json_dict(session.get("verification_json"))
    if (flags[0] and not flags[1]) or (verification or {}).get("summary") == "Idle reaper closure":
        return "idle_closed"
    return "ended"


_RETRIEVAL_TYPE_LABELS = {
    "activate": "Activation",
    "context": "Activation",
    "recall": "Recall",
    "recall_page": "Recall page",
}


def _retrieval_type_label(retrieval_type: Any) -> str:
    return _RETRIEVAL_TYPE_LABELS.get(str(retrieval_type), str(retrieval_type or ""))


def _retrievals_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {
            "retrievals": [],
            "summary": {},
            "pagination": {"page": 1, "per_page": 50, "total": 0},
        }
    page = max(1, _qs_int(qs, "page", 1))
    per_page = max(1, min(100, _qs_int(qs, "per_page", 50)))
    where, args = _retrieval_filters(qs)
    sort, direction = _retrieval_sort(qs)
    sort_columns = {
        "when": "r.created_at",
        "task": "lower(COALESCE(NULLIF(r.query, ''), NULLIF(r.goal, ''), ''))",
        "type": "r.retrieval_type",
        "scope": "lower(COALESCE(r.scope_id, ''))",
        "activity": "lower(COALESCE(r.session_id, ''))",
        "result": f"EXISTS(SELECT 1 FROM ({delivered_sql()}) d WHERE d.context_id=r.context_id)",
        "exposed": "exposed_count",
        "memories_retrieved": "memory_count",
        "procedures_retrieved": "procedure_count",
        "effect": "effect_rank",
        "feedback": "feedback_complete",
        **{key: f"signal_{key}" for key in _RETRIEVAL_SIGNAL_KEYS},
    }
    signal_select = ", ".join(
        f"{_retrieval_signal_expression(key)} AS signal_{key}" for key in _RETRIEVAL_SIGNAL_KEYS
    )
    conn = _connect(db_path)
    try:
        total = conn.execute(
            f"SELECT COUNT(*) AS n FROM context_recall_events r WHERE {where}", args
        ).fetchone()
        rows = conn.execute(
            "SELECT r.*, "
            f"(SELECT COUNT(*) FROM ({delivered_sql()}) i WHERE i.context_id=r.context_id) AS exposed_count, "
            f"(SELECT COUNT(*) FROM ({delivered_sql()}) i WHERE i.context_id=r.context_id AND i.target_kind='memory') AS memory_count, "
            f"(SELECT COUNT(*) FROM ({delivered_sql()}) i WHERE i.context_id=r.context_id AND i.target_kind='procedure') AS procedure_count, "
            f"({complete_request_sql()}) AS feedback_complete, "
            "EXISTS(SELECT 1 FROM feedback_events f WHERE f.retrieval_id=r.context_id AND f.status='accepted') AS feedback_observed, "
            f"{_retrieval_effect_expression()} AS effect_rank, "
            f"{signal_select} "
            f"FROM context_recall_events r WHERE {where} "
            f"ORDER BY {sort_columns[sort]} {direction.upper()}, r.created_at DESC, r.context_id DESC LIMIT ? OFFSET ?",
            [*args, per_page, (page - 1) * per_page],
        ).fetchall()
        delivered = occasions(conn, where, args)
        ids = [str(r["context_id"]) for r in rows]
        feedback_by_id: dict[str, list[dict[str, Any]]] = {item: [] for item in ids}
        if ids:
            placeholders = ",".join(["?"] * len(ids))
            for row in conn.execute(
                f"SELECT retrieval_id, target_kind, target_id, assessment, effect, status FROM feedback_events WHERE retrieval_id IN ({placeholders}) ORDER BY created_at, rowid",
                ids,
            ).fetchall():
                feedback_by_id[str(row["retrieval_id"])].append(dict(row))
        retrievals = []
        clients_by_session = session_clients(conn, (r["session_id"] for r in rows))
        goals_by_session: dict[str, str] = {}
        sess_ids = sorted({str(r["session_id"]) for r in rows if r["session_id"]})
        if sess_ids:
            marks = ",".join("?" * len(sess_ids))
            for g in conn.execute(
                "SELECT id, COALESCE(NULLIF(final_goal,''), NULLIF(initial_goal,''), NULLIF(goal,''), '') AS g"
                f" FROM sessions WHERE id IN ({marks})",
                sess_ids,
            ):
                goals_by_session[str(g["id"])] = g["g"]
        for row in rows:
            item = dict(row)
            item.pop("cue_embedding", None)
            # Delivered-occasion definitions (delivered_sql, DISTINCT context/target):
            # returned_count = exposed_count, returned_*_count = memory_/procedure_count.
            item["returned_count"] = int(item.get("exposed_count") or 0)
            item["returned_memory_count"] = int(item.get("memory_count") or 0)
            item["returned_procedure_count"] = int(item.get("procedure_count") or 0)
            item["session_goal"] = goals_by_session.get(str(item.get("session_id")), "")
            item["type_label"] = _retrieval_type_label(item.get("retrieval_type"))
            item["client"] = clients_by_session.get(str(item.get("session_id")))
            item["requested_page_size"] = _effective_memory_page_size(conn, item)
            item["task_preview"] = item.get("query") or item.get("goal") or "Context exposure"
            item["is_internal"] = _is_lifecycle_hook_query(item.get("query"))
            item["feedback"] = feedback_by_id.get(str(item["context_id"]), [])
            signal_counts = {key: 0 for key in _RETRIEVAL_SIGNAL_KEYS}
            observed = False
            delivered_targets = {
                (i["target_kind"], i["target_id"])
                for i in delivered
                if i["context_id"] == item["context_id"]
            }
            latest_feedback = {
                (fb["target_kind"], fb["target_id"]): fb
                for fb in item["feedback"]
                if fb.get("status") == "accepted"
                and (fb["target_kind"], fb["target_id"]) in delivered_targets
            }
            item["usage_by_kind"] = {
                kind: {
                    "used": sum(
                        fb["assessment"] == "used"
                        for fb in latest_feedback.values()
                        if fb["target_kind"] == kind
                    ),
                    "reported": sum(fb["target_kind"] == kind for fb in latest_feedback.values()),
                }
                for kind in ("memory", "procedure")
            }
            for feedback_item in latest_feedback.values():
                fields = ["assessment"]
                if (
                    feedback_item["target_kind"] == "procedure"
                    and feedback_item["assessment"] == "used"
                ):
                    fields.append("effect")
                for field in fields:
                    value = str(feedback_item.get(field) or "")
                    if not value:
                        continue
                    observed = True
                    if value in signal_counts:
                        signal_counts[value] += 1
            if not observed:
                signal_counts["unknown"] = 1
            item["signal_counts"] = signal_counts
            item["result"] = "no_match" if int(item.get("exposed_count") or 0) == 0 else "retrieved"
            item["feedback_state"] = (
                "complete"
                if item.get("feedback_complete")
                else "incomplete" if item.get("feedback_observed") else "unknown"
            )
            retrievals.append(item)
        metrics = projection(conn, qs, request_filter=(where, args))
        summary_dict = {
            "retrievals": metrics["retrievals_total"],
            "no_match": metrics["retrievals_no_match"],
            "demonstrated_value": metrics["retrievals_used"],
            "exposed": metrics["deliveries"],
            "assessed": metrics["feedback_assessed"],
            "unknown": metrics["feedback_unknown"],
            "feedback_complete": metrics["retrievals_feedback_complete"],
        }
        return {
            "retrievals": retrievals,
            "summary": summary_dict,
            "metrics": metrics,
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total": int(total["n"] if total else 0),
            },
        }
    except sqlite3.Error:
        return {
            "retrievals": [],
            "summary": {},
            "pagination": {"page": page, "per_page": per_page, "total": 0},
        }
    finally:
        conn.close()


def _retrieval_detail(db_path: str, retrieval_id: str) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM context_recall_events WHERE context_id = ?", (retrieval_id,)
        ).fetchone()
        if row is None:
            return {"error": "retrieval not found", "retrieval_id": retrieval_id}
        retrieval = dict(row)
        retrieval.pop("cue_embedding", None)
        retrieval["requested_page_size"] = _effective_memory_page_size(conn, retrieval)
        retrieval["situation"] = _json_dict(retrieval.pop("situation_json", "{}"))
        retrieval["requirements"] = _json_list(retrieval.pop("requirements_json", "[]"))
        retrieval["topics"] = _json_list(retrieval.pop("topics_json", "[]"))
        retrieval["entities"] = _json_list(retrieval.pop("entities_json", "[]"))
        retrieval["is_internal"] = _is_lifecycle_hook_query(retrieval.get("query"))
        # Calibrated-admission telemetry is opt-in and stored in the trace tables;
        # databases older than those columns must not break the drawer.
        try:
            trace = conn.execute(
                "SELECT applicability_status, policy_fallback FROM retrieval_trace_runs "
                "WHERE retrieval_id = ?",
                (retrieval_id,),
            ).fetchone()
        except sqlite3.OperationalError:
            trace = None
        if trace is not None:
            retrieval["applicability_status"] = trace["applicability_status"]
            retrieval["policy_fallback"] = trace["policy_fallback"]
        delivered = occasions(conn, "r.context_id = ?", [retrieval_id])
        retrieval["exposed_count"] = len(delivered)
        retrieval["usage_by_kind"] = {}
        for kind in ("memory", "procedure"):
            category = [item for item in delivered if item["target_kind"] == kind]
            retrieval[f"{kind}_count"] = len(category)
            retrieval["usage_by_kind"][kind] = {
                "used": sum(item["assessment"] == "used" for item in category),
                "reported": sum(item["assessment"] is not None for item in category),
            }
        items = [
            dict(item)
            for item in conn.execute(
                "SELECT i.memory_id, i.memory_type, i.rank, i.reason, i.phase, "
                "i.content_text AS delivered_content_text, i.status AS delivered_status, "
                "s.content_text AS current_content_text, s.status AS current_status, "
                "i.pathway, i.admitted, i.created_at "
                "FROM context_recall_items i "
                "LEFT JOIN schemas s ON i.memory_type IN ('schema', 'related') "
                "AND i.memory_id = 'sch_' || s.id "
                "WHERE i.context_id = ? AND i.admitted = 1 ORDER BY i.rank",
                (retrieval_id,),
            ).fetchall()
        ]
        for item in items:
            item["content_text"] = item.get("delivered_content_text") or item.get(
                "current_content_text"
            )
            item["status"] = item.get("delivered_status") or item.get("current_status")
            item["content_source"] = (
                "stored snapshot"
                if item.get("delivered_content_text")
                else "current library fallback"
            )
            item["status_source"] = (
                "stored snapshot" if item.get("delivered_status") else "current library fallback"
            )
            pathway = str(item.get("pathway") or "")
            mapping = {
                "direct": ("Direct", "Matched the active task/query."),
                "graph": ("Associated", "Related memory; the stored pathway is graph."),
                "exploration": ("Associated", "Exploratory; filled a bounded exploratory slot."),
                "context_reinstatement": (
                    "Associated",
                    "Prior context from the active continuity.",
                ),
            }
            item["pathway_group"], item["pathway_explanation"] = mapping.get(
                pathway,
                ("Unknown pathway", "The persisted pathway is not recognized and was not guessed."),
            )
        feedback = [
            dict(item)
            for item in conn.execute(
                "SELECT event_id, target_kind, target_id, replacement_target_id, assessment, stale_reason, effect, contribution, reason, coverage, retrieval_quality, status, rejection_reason, created_at "
                "FROM feedback_events WHERE retrieval_id = ? ORDER BY created_at, rowid",
                (retrieval_id,),
            ).fetchall()
        ]
        try:
            legacy_rows = conn.execute(
                "SELECT * FROM context_feedback_events WHERE context_id = ? "
                "ORDER BY created_at, id",
                (retrieval_id,),
            ).fetchall()
            for legacy in legacy_rows:
                targets = (
                    ("memory", "used", _json_list(legacy["used_memory_ids_json"])),
                    (
                        "memory",
                        "irrelevant",
                        _json_list(legacy["irrelevant_memory_ids_json"]),
                    ),
                    ("memory", "stale", _json_list(legacy["stale_memory_ids_json"])),
                    ("memory", "wrong", _json_list(legacy["wrong_memory_ids_json"])),
                    (
                        "procedure",
                        "used",
                        _json_list(legacy["used_procedure_ids_json"]),
                    ),
                    (
                        "procedure",
                        "irrelevant",
                        _json_list(legacy["irrelevant_procedure_ids_json"]),
                    ),
                    (
                        "procedure",
                        "stale",
                        _json_list(legacy["stale_procedure_ids_json"]),
                    ),
                    (
                        "procedure",
                        "wrong",
                        _json_list(legacy["wrong_procedure_ids_json"]),
                    ),
                )
                expanded = 0
                for target_kind, assessment, target_ids in targets:
                    for target_id in target_ids:
                        expanded += 1
                        feedback.append(
                            {
                                "event_id": f"legacy_{legacy['id']}_{expanded}",
                                "target_kind": target_kind,
                                "target_id": str(target_id),
                                "assessment": assessment,
                                "effect": None,
                                "coverage": "legacy / not recorded",
                                "status": "legacy",
                                "reason": legacy["notes"],
                                "created_at": legacy["created_at"],
                                "source": "legacy feedback record",
                            }
                        )
        except sqlite3.Error:
            pass
        # Attach each exposed item's most recent target-specific assessment and
        # effect so the retrieval trace can show "why retrieved -> assessed ->
        # effect / task outcome" without conflating exposure with use. Feedback
        # is append-only, so the last matching record wins per target.
        kind_map = {
            "schema": "memory",
            "related": "memory",
            "episode": "memory",
            "raw_event": "memory",
            "procedural_memory": "procedure",
            "procedure": "procedure",
        }
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for fb in feedback:
            if str(fb.get("target_kind")) not in {"memory", "procedure"}:
                continue
            key = (str(fb["target_kind"]), str(fb.get("target_id")))
            if fb.get("status") == "accepted":
                latest[key] = fb
            elif fb.get("status") == "legacy" and latest.get(key, {}).get("status") != "accepted":
                latest[key] = fb
        proc_titles = _procedure_titles(
            conn,
            [
                str(i["memory_id"])
                for i in items
                if kind_map.get(str(i.get("memory_type")), "memory") == "procedure"
            ]
            + [str(f["target_id"]) for f in feedback if f.get("target_kind") == "procedure"],
        )
        for item in items:
            kind = kind_map.get(str(item.get("memory_type")), "memory")
            item["kind"] = kind
            if kind == "procedure":
                item["title"] = (
                    proc_titles.get(str(item["memory_id"]))
                    or _short_preview(item.get("content_text"), 120)
                    or str(item["memory_id"])
                )
            else:
                item["title"] = _short_preview(item.get("content_text"), 120) or str(
                    item["memory_id"]
                )
            item["rank"] = item.get("rank")
            fb = latest.get((kind, str(item.get("memory_id"))))
            item["assessment"] = fb.get("assessment") if fb else None
            item["effect"] = fb.get("effect") if fb else None
            item["stale_reason"] = fb.get("stale_reason") if fb else None
            item["feedback_reason"] = fb.get("reason") if fb else None
        session = None
        if retrieval.get("session_id"):
            session_row = conn.execute(
                "SELECT id, agent, scope_id, started_ts, ended_ts, feedback_status, outcome, verification_json, "
                "COALESCE(final_goal, initial_goal, goal, '') AS goal FROM sessions WHERE id = ?",
                (retrieval["session_id"],),
            ).fetchone()
            session = dict(session_row) if session_row else None
            if session:
                session["client"] = client_info(session.get("agent"))
        item_titles = {(i["kind"], str(i["memory_id"])): i["title"] for i in items}
        for fb in feedback:
            tk = str(fb.get("target_kind"))
            if tk in ("memory", "procedure"):
                fb["target_title"] = item_titles.get((tk, str(fb.get("target_id")))) or (
                    proc_titles.get(str(fb.get("target_id"))) if tk == "procedure" else None
                )
                if (
                    tk == "memory"
                    and not fb["target_title"]
                    and str(fb.get("target_id")).startswith("sch_")
                ):
                    sc = conn.execute(
                        "SELECT content_text FROM schemas WHERE id=?",
                        (str(fb["target_id"])[4:] if str(fb["target_id"])[4:].isdigit() else -1,),
                    ).fetchone()
                    fb["target_title"] = _short_preview(sc[0], 120) if sc else None
            else:
                fb["target_title"] = None
        # The synthetic target_kind='retrieval' row (coverage declaration) is an audit
        # record, not an assessment: keep it out of ``feedback`` and its counts.
        audit_rows = [fb for fb in feedback if fb.get("target_kind") == "retrieval"]
        feedback = [fb for fb in feedback if fb.get("target_kind") != "retrieval"]
        retrieval["assessed_count"] = sum(assessed(o) for o in delivered)
        retrieval["feedback_count"] = sum(1 for fb in feedback if fb.get("status") == "accepted")
        retrieval["type_label"] = _retrieval_type_label(retrieval.get("retrieval_type"))
        retrieval["parent_retrieval_id"] = None
        if retrieval.get("retrieval_type") == "recall_page" and retrieval.get("session_id"):
            parent = conn.execute(
                "SELECT retrieval_id FROM retrieval_continuations WHERE session_id=?"
                " AND retrieval_id != ? AND created_at <= ? ORDER BY created_at DESC LIMIT 1",
                (retrieval["session_id"], retrieval_id, retrieval.get("created_at") or 0),
            ).fetchone()
            retrieval["parent_retrieval_id"] = parent[0] if parent else None
        retrieval["feedback_complete"] = bool(
            conn.execute(
                f"SELECT ({complete_request_sql()}) AS complete FROM context_recall_events r WHERE r.context_id=?",
                (retrieval_id,),
            ).fetchone()["complete"]
        )
        retrieval["feedback_observed"] = any(
            item.get("status") == "accepted" for item in [*feedback, *audit_rows]
        )
        if session:
            session["status"] = _session_status(conn, session)
            session.pop("verification_json", None)
        return {
            "retrieval": retrieval,
            "items": items,
            "feedback": feedback,
            "session": session,
            "audit": {"retrieval_observations": audit_rows},
        }
    except sqlite3.Error as exc:
        return {"error": str(exc), "retrieval_id": retrieval_id}
    finally:
        conn.close()


def _session_feedback_state(session: dict[str, Any], occ: list[dict[str, Any]]) -> str:
    """The single feedback-state predicate (list rows AND summary tiles).

    ``pending_open``: session not ended. ``complete``: feedback_status is
    complete and every delivered occasion has a supported assessment (vacuously
    true when nothing was delivered). ``partial``: some delivered occasion is
    assessed but not all/complete. ``none``: nothing assessed.
    """
    if session.get("ended_ts") is None:
        return "pending_open"
    flags = [assessed(item) for item in occ]
    if session.get("feedback_status") == "complete" and all(flags):
        return "complete"
    return "partial" if any(flags) else "none"


def _decorate_session(
    item: dict[str, Any], occ: list[dict[str, Any]], fallback_goals: dict[str, str] | None = None
) -> None:
    """Add derived list fields to a session row (additive).

    returned_count   = DISTINCT delivered (kind, target) pairs of the session
    used_count       = distinct delivered targets whose latest assessment is ``used``
    assessed_count   = distinct delivered targets with a supported assessment
    (all three use ``metrics.occasions`` / ``delivered_sql``).
    """
    targets = {(o["target_kind"], o["target_id"]) for o in occ}
    item["returned_count"] = len(targets)
    item["assessed_count"] = len({(o["target_kind"], o["target_id"]) for o in occ if assessed(o)})
    item["used_count"] = len(
        {(o["target_kind"], o["target_id"]) for o in occ if o["assessment"] == "used"}
    )
    item["saved_count"] = int(item.get("saved_count") or 0)
    item["goal"] = (
        (item.get("goal_preview") or "").strip()
        or (fallback_goals or {}).get(str(item.get("id")), "")
        or ""
    )
    if item["goal"] and not item.get("goal_preview"):
        item["goal_preview"] = item["goal"]
    if item.get("ended_ts") is None:
        item["status"] = "running"
    elif item.get("idle_closed"):
        item["status"] = "idle_closed"
    else:
        item["status"] = "ended"
    item["idle_closed"] = bool(item.get("idle_closed"))
    item["feedback_state"] = _session_feedback_state(item, occ)


def _activity_summary(db_path: str, where: str, args: list[Any]) -> dict[str, int]:
    key = (db_path, where, tuple(args))
    now = time.monotonic()
    with _ACTIVITY_SUMMARY_CACHE_LOCK:
        cached = _ACTIVITY_SUMMARY_CACHE.get(key)
        if cached and now - cached[0] < _ACTIVITY_SUMMARY_CACHE_TTL:
            return cached[1]
    conn = _connect(db_path)
    try:
        activities = [
            dict(row) for row in conn.execute(f"SELECT s.* FROM sessions s WHERE {where}", args)
        ]
        ended = [activity for activity in activities if activity["ended_ts"] is not None]
        tracked = [
            activity
            for activity in ended
            if str(activity.get("lifecycle_version") or "").removeprefix("v").isdigit()
            and int(str(activity["lifecycle_version"]).removeprefix("v")) >= 9
        ]
        by_task: dict[str, list[dict[str, Any]]] = {}
        for item in occasions(
            conn,
            f"EXISTS (SELECT 1 FROM sessions s WHERE s.id=r.session_id AND ({where}))",
            args,
        ):
            by_task.setdefault(item["session_id"], []).append(item)
        outcomes = {
            outcome: sum(a["outcome"] == outcome for a in ended)
            for outcome in ("success", "partial", "failure")
        }
        known_outcomes = sum(outcomes.values())
        summary = {
            "eligible": len(activities),
            "pending": len(activities) - len(ended),
            "closed": len(ended),
            "complete": sum(
                _session_feedback_state(a, by_task.get(a["id"], [])) == "complete" for a in tracked
            ),
            "incomplete": sum(a["feedback_status"] == "incomplete" for a in ended),
            "feedback_states": {
                state: sum(
                    _session_feedback_state(a, by_task.get(a["id"], [])) == state
                    for a in activities
                )
                for state in ("complete", "partial", "none", "pending_open")
            },
            "closure_eligible": len(tracked),
            "closure_unclassified": len(ended) - len(tracked),
            "context_denominator": sum(bool(by_task.get(a["id"])) for a in activities),
            "context_use": sum(
                any(item["assessment"] == "used" for item in by_task.get(a["id"], []))
                for a in activities
            ),
            "successful_closed": outcomes["success"],
            "partial_closed": outcomes["partial"],
            "failure_closed": outcomes["failure"],
            "partial_failed_closed": outcomes["partial"] + outcomes["failure"],
            "known_outcome_closed": known_outcomes,
            "unknown_outcome_closed": len(ended) - known_outcomes,
        }
        with _ACTIVITY_SUMMARY_CACHE_LOCK:
            _ACTIVITY_SUMMARY_CACHE[key] = (now, summary)
            if len(_ACTIVITY_SUMMARY_CACHE) > 128:
                oldest = min(
                    _ACTIVITY_SUMMARY_CACHE, key=lambda item: _ACTIVITY_SUMMARY_CACHE[item][0]
                )
                _ACTIVITY_SUMMARY_CACHE.pop(oldest, None)
        return summary
    finally:
        conn.close()


def _activity_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {"activities": [], "pagination": {"page": 1, "per_page": 50, "total": 0}}
    page = max(1, _qs_int(qs, "page", 1))
    per_page = max(1, min(100, _qs_int(qs, "per_page", 50)))
    sort = (qs.get("sort") or ["started"])[0].strip()
    direction = (qs.get("dir") or ["desc"])[0].strip().lower()
    activity_sorts = {
        "started": "s.started_ts",
        "task": "goal_preview",
        "scope": "s.scope_id",
        "outcome": "s.outcome",
        "closure": "s.feedback_status",
        "duration": "duration_s",
        "retrievals": "retrieval_count",
        "memories_touched": "memory_count",
        "procedure": "procedure_state",
        "retrieved_memories": "retrieved_memory_count",
        "retrieved_procedures": "retrieved_procedure_count",
        "feedback_coverage": "s.feedback_status",
        "episodes": "episode_count",
        "timeline_events": "timeline_event_count",
        "last_event": "last_event_ts",
        "verification": "verification_status",
    }
    if sort not in activity_sorts:
        sort = "started"
    if direction not in {"asc", "desc"}:
        direction = "desc"
    clauses = ["1=1"]
    args: list[Any] = []
    for key, column in (
        ("scope", "s.scope_id"),
        ("outcome", "s.outcome"),
        ("feedback", "s.feedback_status"),
        ("agent", "s.agent"),
        ("continuity", "s.continuity_id"),
    ):
        value = (qs.get(key) or [""])[0].strip()
        if key == "agent" and not value:
            value = (qs.get("client") or [""])[0].strip()
        if key == "outcome" and value == "unreported":
            clauses.append(
                "(s.outcome IS NULL OR s.outcome NOT IN ('success','partial','failure'))"
            )
        elif value:
            clauses.append(f"{column} = ?")
            args.append(value)
    preset = (qs.get("preset") or [""])[0].strip()
    if preset == "problems":
        clauses.append("s.outcome IN ('partial','failure')")
    elif preset == "no_feedback":
        clauses.append("(s.ended_ts IS NOT NULL AND COALESCE(s.feedback_status,'') != 'complete')")
    elif preset == "idle_closed":
        clauses.append(
            "(s.ended_ts IS NOT NULL AND ("
            "json_extract(s.verification_json, '$.summary') = 'Idle reaper closure' "
            "OR (EXISTS (SELECT 1 FROM session_events e WHERE e.session_id=s.id AND e.kind='session_reaped') "
            "AND NOT EXISTS (SELECT 1 FROM session_events e WHERE e.session_id=s.id AND e.kind='commit'))))"
        )
    from_ts, to_ts = bounds(qs)
    lane = (qs.get("lane") or [""])[0].strip()
    if from_ts and not lane:
        clauses.append("s.started_ts >= ?")
        args.append(from_ts)
    if to_ts and not lane:
        clauses.append("s.started_ts <= ?")
        args.append(to_ts)
    search = (qs.get("q") or [""])[0].strip().casefold()
    if search:
        clauses.append("lower(COALESCE(s.final_goal,s.initial_goal,s.goal,'')) LIKE ?")
        args.append(f"%{search}%")
    if lane == "raw_events":
        lane_clause = "EXISTS (SELECT 1 FROM raw_events re WHERE re.session_id=s.id"
        if from_ts:
            lane_clause += " AND re.ts >= ?"
            args.append(from_ts)
        if to_ts:
            lane_clause += " AND re.ts <= ?"
            args.append(to_ts)
        clauses.append(lane_clause + ")")
    elif lane == "episodes":
        lane_clause = (
            "EXISTS (SELECT 1 FROM episode_text et JOIN episodic_memories em "
            "ON em.id=et.episode_id WHERE et.session_id=s.id"
        )
        if from_ts:
            lane_clause += " AND em.ts >= ?"
            args.append(from_ts)
        if to_ts:
            lane_clause += " AND em.ts <= ?"
            args.append(to_ts)
        clauses.append(lane_clause + ")")
    elif lane == "schemas":
        lane_clause = (
            "EXISTS (SELECT 1 FROM schema_evidence se "
            "JOIN schemas sm ON sm.id=se.schema_id "
            "LEFT JOIN raw_events re ON re.id=se.raw_event_id "
            "LEFT JOIN episode_text et ON et.episode_id=se.episode_id "
            "WHERE (re.session_id=s.id OR et.session_id=s.id)"
        )
        if from_ts:
            lane_clause += " AND sm.first_formed_ts >= ?"
            args.append(from_ts)
        if to_ts:
            lane_clause += " AND sm.first_formed_ts <= ?"
            args.append(to_ts)
        clauses.append(lane_clause + ")")
    where = " AND ".join(clauses)
    summary_only = (qs.get("summary_only") or ["false"])[0] == "true"
    include_summary = (qs.get("include_summary") or ["true"])[0] != "false"
    conn = _connect(db_path)
    try:
        total = conn.execute(f"SELECT COUNT(*) AS n FROM sessions s WHERE {where}", args).fetchone()
        if summary_only:
            return {
                "activities": [],
                "summary": _activity_summary(db_path, where, args),
                "pagination": {
                    "page": page,
                    "per_page": per_page,
                    "total": int(total["n"] if total else 0),
                },
            }
        # Sorting by a column that lives on ``sessions`` lets us page first and
        # aggregate only the visible rows (cost independent of total history).
        # Sorting by an aggregate must still compute it for every session.
        plain_sorts = {
            "started": "s.started_ts",
            "task": "COALESCE(s.final_goal,s.initial_goal,s.goal,'')",
            "scope": "s.scope_id",
            "outcome": "s.outcome",
            "closure": "s.feedback_status",
            "feedback_coverage": "s.feedback_status",
            "duration": "CASE WHEN s.ended_ts IS NULL THEN NULL ELSE MAX(0, s.ended_ts-s.started_ts) END",
            "verification": "COALESCE(json_extract(s.verification_json, '$.status'), '')",
        }
        paged = sort in plain_sorts
        pg = " IN (SELECT id FROM page)" if paged else ""

        def only(column: str) -> str:
            return f" WHERE {column}{pg}" if paged else ""

        def also(column: str) -> str:
            return f" AND {column}{pg}" if paged else ""

        direction_sql = direction.upper()
        page_cte = (
            "WITH page AS ("
            f" SELECT s.*, ROW_NUMBER() OVER (ORDER BY {plain_sorts[sort]} {direction_sql},"
            " s.started_ts DESC, s.id DESC) AS rn"
            f" FROM sessions s WHERE {where}"
            f" ORDER BY {plain_sorts[sort]} {direction_sql}, s.started_ts DESC, s.id DESC"
            " LIMIT ? OFFSET ?), "
            if paged
            else "WITH "
        )
        base = "page p" if paged else "sessions s"
        alias = "p" if paged else "s"
        order = (
            "p.rn"
            if paged
            else f"{activity_sorts[sort]} {direction_sql}, s.started_ts DESC, s.id DESC"
        )
        tail = "" if paged else f" WHERE {where}"
        tail_limit = "" if paged else " LIMIT ? OFFSET ?"
        rows = conn.execute(
            page_cte + "retrieval_counts AS ("
            " SELECT session_id, COUNT(*) AS retrieval_count"
            " FROM context_recall_events WHERE retrieval_type IN ('context','activate','recall')"
            + also("session_id")
            + " GROUP BY session_id"
            "), retrieved_counts AS ("
            # DISTINCT delivered targets per session (delivered_sql collapses
            # kind aliases and duplicate rows), same definition as ``returned_count``.
            " SELECT r.session_id,"
            " COUNT(DISTINCT CASE WHEN d.target_kind = 'memory' THEN d.target_id END) AS retrieved_memory_count,"
            " COUNT(DISTINCT CASE WHEN d.target_kind = 'procedure' THEN d.target_id END) AS retrieved_procedure_count"
            f" FROM context_recall_events r JOIN ({delivered_sql()}) d ON d.context_id = r.context_id"
            + only("r.session_id")
            + " GROUP BY r.session_id"
            "), memory_counts AS ("
            " SELECT session_id, COUNT(DISTINCT schema_id) AS memory_count FROM ("
            "  SELECT se.session_id, se.schema_id FROM schema_evidence se WHERE se.session_id IS NOT NULL"
            + also("se.session_id")
            + "  UNION ALL"
            "  SELECT re.session_id, se.schema_id FROM schema_evidence se JOIN raw_events re ON re.id = se.raw_event_id WHERE se.session_id IS NULL"
            + also("re.session_id")
            + "  UNION ALL"
            "  SELECT et.session_id, se.schema_id FROM schema_evidence se JOIN episode_text et ON et.episode_id = se.episode_id WHERE se.session_id IS NULL"
            + also("et.session_id")
            + " ) WHERE session_id IS NOT NULL GROUP BY session_id"
            "), episode_counts AS ("
            " SELECT re.session_id, COUNT(*) AS episode_count"
            " FROM episodic_memories em JOIN raw_events re ON re.id = em.event_id"
            + only("re.session_id")
            + " GROUP BY re.session_id"
            "), event_counts AS ("
            " SELECT session_id, COUNT(*) AS timeline_event_count, MAX(ts) AS last_event_ts,"
            " MAX(CASE WHEN type = 'task_complete' AND metadata_json LIKE '%\"procedure\"%' THEN 1 ELSE 0 END) AS has_procedure,"
            " SUM(CASE WHEN type LIKE 'remember:%' THEN 1 ELSE 0 END) AS saved_count"
            " FROM raw_events" + only("session_id") + " GROUP BY session_id"
            "), close_flags AS ("
            " SELECT session_id,"
            " MAX(CASE WHEN kind = 'session_reaped' THEN 1 ELSE 0 END) AS reaped,"
            " MAX(CASE WHEN kind = 'commit' THEN 1 ELSE 0 END) AS committed"
            " FROM session_events" + only("session_id") + " GROUP BY session_id"
            ")"
            f" SELECT {alias}.*, COALESCE({alias}.final_goal,{alias}.initial_goal,{alias}.goal,'') AS goal_preview,"
            " COALESCE(rc.retrieval_count, 0) AS retrieval_count,"
            " COALESCE(xc.retrieved_memory_count, 0) AS retrieved_memory_count,"
            " COALESCE(xc.retrieved_procedure_count, 0) AS retrieved_procedure_count,"
            " COALESCE(mc.memory_count, 0) AS memory_count,"
            " COALESCE(ec.episode_count, 0) AS episode_count,"
            " COALESCE(ev.timeline_event_count, 0) AS timeline_event_count,"
            " ev.last_event_ts,"
            " COALESCE(ev.saved_count, 0) AS saved_count,"
            f" CASE WHEN {alias}.ended_ts IS NULL THEN 0"
            f" WHEN COALESCE(cf.reaped, 0) = 1 AND COALESCE(cf.committed, 0) = 0 THEN 1"
            f" WHEN json_extract({alias}.verification_json, '$.summary') = 'Idle reaper closure' THEN 1"
            f" ELSE 0 END AS idle_closed,"
            f" CASE WHEN {alias}.ended_ts IS NULL THEN 'pending' WHEN COALESCE(ev.has_procedure, 0) = 1 THEN 'captured' ELSE 'none' END AS procedure_state,"
            f" CASE WHEN {alias}.ended_ts IS NULL THEN NULL ELSE MAX(0, {alias}.ended_ts-{alias}.started_ts) END AS duration_s,"
            f" COALESCE(json_extract({alias}.verification_json, '$.status'), '') AS verification_status"
            f" FROM {base}"
            f" LEFT JOIN retrieval_counts rc ON rc.session_id = {alias}.id"
            f" LEFT JOIN retrieved_counts xc ON xc.session_id = {alias}.id"
            f" LEFT JOIN memory_counts mc ON mc.session_id = {alias}.id"
            f" LEFT JOIN episode_counts ec ON ec.session_id = {alias}.id"
            f" LEFT JOIN event_counts ev ON ev.session_id = {alias}.id"
            f" LEFT JOIN close_flags cf ON cf.session_id = {alias}.id"
            + tail
            + f" ORDER BY {order}"
            + tail_limit,
            [*args, per_page, (page - 1) * per_page],
        ).fetchall()
        activities = []
        page_ids = [str(r["id"]) for r in rows]
        by_session: dict[str, list[dict[str, Any]]] = {sid: [] for sid in page_ids}
        fallback_goals: dict[str, str] = {}
        if page_ids:
            marks = ",".join("?" * len(page_ids))
            # Same delivered-occasion helper as the summary tiles and retrieval rows.
            for occ in occasions(conn, f"r.session_id IN ({marks})", page_ids):
                by_session[occ["session_id"]].append(occ)
            missing = [str(r["id"]) for r in rows if not (r["goal_preview"] or "").strip()]
            if missing:
                mm = ",".join("?" * len(missing))
                for g in conn.execute(
                    "SELECT session_id, COALESCE(NULLIF(goal,''), NULLIF(query,'')) AS g"
                    f" FROM context_recall_events WHERE session_id IN ({mm})"
                    " AND COALESCE(NULLIF(goal,''), NULLIF(query,'')) IS NOT NULL"
                    " ORDER BY created_at DESC",
                    missing,
                ):
                    fallback_goals[str(g["session_id"])] = str(g["g"])
        for row in rows:
            item = dict(row)
            for key in ("verification_json", "retrieval_context_json", "task_context_json"):
                item.pop(key, None)
            item.pop("rn", None)
            item["client"] = client_info(item.get("agent"))
            _decorate_session(item, by_session.get(str(item["id"]), []), fallback_goals)
            activities.append(item)
        activity_summary = _activity_summary(db_path, where, args) if include_summary else {}
        return {
            "activities": activities,
            "sort": sort,
            "sort_direction": direction,
            "pagination": {
                "page": page,
                "per_page": per_page,
                "total": int(total["n"] if total else 0),
            },
            "summary": activity_summary,
        }
    except sqlite3.Error:
        return {"activities": [], "pagination": {"page": page, "per_page": per_page, "total": 0}}
    finally:
        conn.close()


def _unwrap_json_text(value: Any) -> Any:
    """Return display text for a value that may be a JSON-encoded string."""
    if isinstance(value, str) and value.lstrip()[:1] in ("{", "["):
        try:
            parsed = json.loads(value)
        except ValueError:
            return value
        if isinstance(parsed, dict):
            for key in ("summary", "text", "goal", "title"):
                if isinstance(parsed.get(key), str) and parsed[key].strip():
                    return parsed[key]
            return ", ".join(
                f"{k}: {v}" for k, v in parsed.items() if isinstance(v, (str, int, float))
            )
        if isinstance(parsed, list):
            return "; ".join(str(x) for x in parsed if isinstance(x, (str, int, float)))
    return value


def _decorate_procedure(item: dict[str, Any]) -> None:
    """Additive display fields for a procedure (list row or detail).

    ``evidence`` must already be the delivered-occasion history (``metrics.history``):
    helped/no_effect/harmed count ``used`` occasions by effect; ``assessed_count``
    counts delivered occasions with a supported assessment.
    """
    evidence = item.get("evidence") or {}
    steps = item.get("steps") or []
    item["source_goal"] = str(item.get("goal") or "")
    item["step_count"] = len(steps)
    item["helped_count"] = int(evidence.get("helped") or 0)
    item["no_effect_count"] = int(evidence.get("no_effect") or 0)
    item["harmed_count"] = int(evidence.get("harmed") or 0)
    item["assessed_count"] = int(evidence.get("assessed") or 0)
    item.setdefault("verification_status", "unknown")
    item["summary"] = _unwrap_json_text(item.get("summary"))
    context = item.get("context")
    if isinstance(context, str):
        try:
            context = json.loads(context)
        except ValueError:
            context = {"note": context}
    item["context"] = context if isinstance(context, dict) else {}
    item["steps"] = [
        (
            {**step, "summary": str(_unwrap_json_text(step.get("summary")))}
            if isinstance(step, dict)
            else {"summary": str(_unwrap_json_text(step))}
        )
        for step in steps
    ]


def _procedure_titles(conn: sqlite3.Connection, ids: list[str]) -> dict[str, str]:
    """Procedure title = source session goal (``proc_<session_id>``), else the strategy summary."""
    out: dict[str, str] = {}
    sids = {pid: pid.removeprefix("proc_") for pid in ids}
    if not sids:
        return out
    marks = ",".join("?" * len(sids))
    for r in conn.execute(
        "SELECT id, COALESCE(NULLIF(final_goal,''), NULLIF(initial_goal,''), NULLIF(goal,''), '') AS g"
        f" FROM sessions WHERE id IN ({marks})",
        list(sids.values()),
    ):
        out["proc_" + r["id"]] = r["g"]
    return out


def _activity_detail(db_path: str, session_id: str) -> dict[str, Any]:
    payload = _session_timeline(db_path, session_id)
    if payload.get("error"):
        return payload
    conn = _connect(db_path)
    try:
        retrievals = [
            dict(r)
            for r in conn.execute(
                "SELECT context_id, retrieval_type, query, goal, count_n, created_at "
                "FROM context_recall_events WHERE session_id = ? "
                "AND retrieval_type IN ('context','activate','recall') ORDER BY created_at",
                (session_id,),
            ).fetchall()
        ]
        feedback = [
            dict(r)
            for r in conn.execute(
                "SELECT event_id, retrieval_id, target_kind, target_id, assessment, effect, contribution, reason, coverage, status, rejection_reason, created_at FROM feedback_events WHERE session_id = ? ORDER BY created_at, rowid",
                (session_id,),
            ).fetchall()
        ]
        memories = [
            dict(r)
            for r in conn.execute(
                "SELECT DISTINCT s.id AS schema_id, s.content_text, s.status, s.first_formed_ts "
                "FROM schemas s JOIN schema_evidence se ON se.schema_id=s.id "
                "LEFT JOIN raw_events re ON re.id=se.raw_event_id "
                "LEFT JOIN episode_text et ON et.episode_id=se.episode_id "
                "WHERE se.session_id=? OR (se.session_id IS NULL AND (re.session_id=? OR et.session_id=?)) "
                "ORDER BY s.first_formed_ts",
                (session_id, session_id, session_id),
            ).fetchall()
        ]
        related: list[dict[str, Any]] = []
        continuity = payload.get("session", {}).get("continuity_id")
        if continuity:
            related = [
                dict(r)
                for r in conn.execute(
                    "SELECT id, started_ts, ended_ts, outcome, feedback_status, COALESCE(final_goal,initial_goal,goal,'') AS goal FROM sessions WHERE continuity_id=? ORDER BY started_ts",
                    (continuity,),
                ).fetchall()
            ]
        procedure = _procedure_detail(db_path, f"proc_{session_id}", conn=conn, missing_ok=True)
        call_log = _session_call_log(conn, session_id, limit=500)
        retrieved_items, retrieved_total = _session_retrieved_items(conn, session_id)
        saved_items, saved_total = _session_saved_items(conn, session_id)
        sess = payload["session"]
        occ_all = occasions(conn, "r.session_id = ?", [session_id])
        sess["status"] = _session_status(conn, sess)
        sess["goal"] = (
            sess.get("final_goal")
            or sess.get("initial_goal")
            or sess.get("goal")
            or next((r["goal"] or r["query"] for r in retrievals if r["goal"] or r["query"]), "")
            or ""
        )
        sess["feedback_state"] = _session_feedback_state(sess, occ_all)
        sess["returned_count"] = len({(o["target_kind"], o["target_id"]) for o in occ_all})
        sess["assessed_count"] = len(
            {(o["target_kind"], o["target_id"]) for o in occ_all if assessed(o)}
        )
        sess["used_count"] = len(
            {(o["target_kind"], o["target_id"]) for o in occ_all if o["assessment"] == "used"}
        )
        sess["saved_count"] = saved_total
        payload.update(
            {
                "retrieved_items": retrieved_items,
                "retrieved_items_total": retrieved_total,
                "saved_items": saved_items,
                "saved_items_total": saved_total,
                "call_log": call_log["events"],
                "call_log_total": call_log["total"],
                "call_log_kinds": call_log["kind_counts"],
                "call_log_approximate": call_log[
                    "approximate"
                ],  # true only if any row is reconstructed (backfilled)
                "retrievals": retrievals,
                "feedback": feedback,
                "memories": memories,
                "related_sessions": related,
                "procedure": None if procedure.get("error") else procedure.get("procedure"),
            }
        )
        return payload
    except sqlite3.Error:
        payload.update(
            {
                "retrievals": [],
                "feedback": [],
                "memories": [],
                "related_sessions": [],
                "procedure": None,
            }
        )
        return payload
    finally:
        conn.close()


_CALL_LOG_MAX_ROWS = 5000
_EXPOSURE_KINDS = ("activate", "recall", "recall_page")


_SESSION_ITEMS_CAP = 50


def _session_retrieved_items(
    conn: sqlite3.Connection, session_id: str
) -> tuple[list[dict[str, Any]], int]:
    """Distinct delivered memories/procedures of a session (latest occasion wins), capped.

    Shape: {kind: memory|procedure, id, title, status, assessment, effect, retrieval_id}.
    Uses ``metrics.occasions`` (the delivered-occasion definition).
    """
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for occ in sorted(
        occasions(conn, "r.session_id = ?", [session_id]), key=lambda o: o["request_ts"] or 0
    ):
        latest[(occ["target_kind"], occ["target_id"])] = occ
    total = len(latest)
    chosen = list(latest.values())[:_SESSION_ITEMS_CAP]
    mem_ids = [int(o["target_id"][4:]) for o in chosen if o["target_kind"] == "memory"]
    proc_ids = [o["target_id"] for o in chosen if o["target_kind"] == "procedure"]
    schema_rows: dict[int, sqlite3.Row] = {}
    if mem_ids:
        marks = ",".join("?" * len(mem_ids))
        for r in conn.execute(
            f"SELECT id, content_text, status FROM schemas WHERE id IN ({marks})", mem_ids
        ):
            schema_rows[r["id"]] = r
    titles = _procedure_titles(conn, proc_ids)
    items = []
    for occ in chosen:
        if occ["target_kind"] == "memory":
            row = schema_rows.get(int(occ["target_id"][4:]))
            title = _short_preview(row["content_text"], 120) if row else occ["target_id"]
            status = row["status"] if row else "deleted"
        else:
            title = titles.get(occ["target_id"]) or occ["target_id"]
            status = None
        items.append(
            {
                "kind": occ["target_kind"],
                "id": occ["target_id"],
                "title": title,
                "status": status,
                "assessment": occ["assessment"],
                "effect": occ["effect"],
                "retrieval_id": occ["context_id"],
            }
        )
    return items, total


def _session_saved_items(
    conn: sqlite3.Connection, session_id: str
) -> tuple[list[dict[str, Any]], int]:
    """Memories created from this session's remember events: {schema_id, text, created_at}."""
    rows = conn.execute(
        "SELECT DISTINCT sc.id AS schema_id, substr(sc.content_text, 1, 200) AS text, sc.status,"
        " sc.first_formed_ts AS created_at FROM schema_evidence se"
        " JOIN schemas sc ON sc.id = se.schema_id JOIN raw_events x ON x.id = se.raw_event_id"
        " WHERE x.session_id = ? AND x.type LIKE 'remember:%' ORDER BY sc.first_formed_ts, sc.id",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows[:_SESSION_ITEMS_CAP]], len(rows)


def _session_call_log(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    after_id: int = 0,
    limit: int = 200,
    kinds: list[str] | None = None,
) -> dict[str, Any]:
    """Ordered Slowave call log of one session (keyset-paginated on the first ``session_events.id`` of a row).

    One row per real tool call:
    - ``fbk_`` envelope rows (old data) are dropped; consecutive feedback rows written
      within one second (one call assessing several retrievals) are merged into one row
      carrying every ``assessments`` entry and ``merged_event_ids``.
    - Duplicate commit rows of one session within 5 seconds collapse to the richest one.
    - ``ordinal`` is the 1-based position among the visible rows (stable across pages).
    All per-row lookups are batched; the whole (bounded) session is processed once.
    """
    limit = max(1, min(int(limit), 500))
    try:
        raw = conn.execute(
            "SELECT e.id, e.ts, e.kind, e.status, e.error_code, e.duration_ms, e.response_chars, "
            "e.estimated_tokens, e.retrieval_id, e.raw_event_id, e.summary, e.origin, "
            "r.query AS query, r.goal AS goal, r.count_n AS count_n, "
            "r.retrieval_type AS retrieval_type, "
            "substr(x.content, 1, 200) AS raw_text "
            "FROM session_events e LEFT JOIN context_recall_events r ON r.context_id = e.retrieval_id "
            "LEFT JOIN raw_events x ON x.id = e.raw_event_id "
            "WHERE e.session_id = ? ORDER BY e.id LIMIT ?",
            (session_id, _CALL_LOG_MAX_ROWS),
        ).fetchall()
        outcome_row = conn.execute(
            "SELECT outcome FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        session_outcome = outcome_row[0] if outcome_row else None
    except sqlite3.Error:
        return {"events": [], "total": 0, "approximate": False, "kind_counts": {}}

    # --- collapse duplicates -------------------------------------------------
    visible: list[dict[str, Any]] = []
    for row in raw:
        item = dict(row)
        item["merged_event_ids"] = [item["id"]]
        rid = item.get("retrieval_id")
        if item["kind"] == "feedback" and isinstance(rid, str) and rid.startswith("fbk_"):
            continue  # envelope ledger row, never a retrieval
        if (
            item["kind"] == "feedback"
            and visible
            and visible[-1]["kind"] == "feedback"
            and abs(int(item["ts"] or 0) - int(visible[-1]["ts"] or 0)) <= 1
        ):
            leader = visible[-1]
            leader["merged_event_ids"].append(item["id"])
            leader.setdefault("retrieval_ids", [leader.get("retrieval_id")])
            if rid and rid not in leader["retrieval_ids"]:
                leader["retrieval_ids"].append(rid)
            for key in ("duration_ms", "response_chars", "estimated_tokens"):
                if item.get(key) is not None:
                    leader[key] = (leader.get(key) or 0) + item[key]
            if item.get("status") != "ok":
                leader["status"] = item["status"]
                leader["error_code"] = leader.get("error_code") or item.get("error_code")
            continue
        if item["kind"] == "commit":
            prev = next(
                (
                    v
                    for v in reversed(visible)
                    if v["kind"] == "commit" and abs(int(item["ts"] or 0) - int(v["ts"] or 0)) <= 5
                ),
                None,
            )
            if prev is not None:

                def richness(v: dict[str, Any]) -> tuple[int, int]:
                    return (
                        int(bool(v.get("retrieval_id"))) + int(bool(v.get("raw_event_id"))),
                        int(bool(v.get("summary"))),
                    )

                if richness(item) > richness(prev):
                    item["merged_event_ids"] = prev["merged_event_ids"] + [item["id"]]
                    visible[visible.index(prev)] = item
                else:
                    prev["merged_event_ids"].append(item["id"])
                continue
        visible.append(item)

    for ordinal, item in enumerate(visible, start=1):
        item["ordinal"] = ordinal
        item.setdefault("retrieval_ids", [item["retrieval_id"]] if item.get("retrieval_id") else [])

    kind_counts: dict[str, int] = {}
    for item in visible:
        kind_counts[item["kind"]] = kind_counts.get(item["kind"], 0) + 1
    approximate = any(i["origin"] == "backfill" for i in visible)
    total = len(visible)
    filtered = [i for i in visible if not kinds or i["kind"] in kinds]
    filtered_total = len(filtered)
    page_rows = [i for i in filtered if i["id"] > int(after_id)][:limit]

    # --- batched lookups -------------------------------------------------------
    exposure_ordinal = {
        i["retrieval_id"]: i["ordinal"]
        for i in visible
        if i["kind"] in _EXPOSURE_KINDS and i.get("retrieval_id")
    }
    exposure_ids = [
        i["retrieval_id"]
        for i in page_rows
        if i["kind"] in _EXPOSURE_KINDS and i.get("retrieval_id")
    ]
    feedback_ids = [rid for i in page_rows if i["kind"] == "feedback" for rid in i["retrieval_ids"]]
    raw_ids = [
        i["raw_event_id"] for i in page_rows if i["kind"] == "remember" and i.get("raw_event_id")
    ]
    items_by_retrieval: dict[str, list[dict[str, Any]]] = {}
    assessments_by_retrieval: dict[str, list[dict[str, Any]]] = {}
    admitted_by_retrieval: dict[str, int] = {}
    saved_by_raw: dict[int, list[dict[str, Any]]] = {}
    try:
        if exposure_ids:
            marks = ",".join("?" * len(exposure_ids))
            for r in conn.execute(
                "SELECT i.context_id, i.memory_id, i.memory_type, i.rank,"
                " substr(CASE WHEN i.memory_type IN ('procedure', 'procedural_memory') THEN"
                "  COALESCE((SELECT NULLIF(p.strategy_text, '') FROM procedure_search_documents p"
                "   WHERE p.procedure_id = i.memory_id), NULLIF(i.content_text, ''))"
                " ELSE COALESCE(NULLIF(i.content_text, ''),"
                "  (SELECT sc.content_text FROM schemas sc WHERE i.memory_id LIKE 'sch\\_%' ESCAPE '\\'"
                "   AND sc.id = CAST(substr(i.memory_id, 5) AS INTEGER))) END, 1, 220) AS text"
                f" FROM context_recall_items i WHERE i.admitted = 1 AND i.context_id IN ({marks})"
                " ORDER BY i.context_id, i.rank",
                exposure_ids,
            ):
                is_proc = r["memory_type"] in ("procedure", "procedural_memory")
                items_by_retrieval.setdefault(r["context_id"], []).append(
                    {
                        "id": r["memory_id"],
                        "kind": "procedure" if is_proc else "memory",
                        "text": r["text"],
                    }
                )
                admitted_by_retrieval[r["context_id"]] = (
                    admitted_by_retrieval.get(r["context_id"], 0) + 1
                )
        if feedback_ids:
            marks = ",".join("?" * len(feedback_ids))
            for r in conn.execute(
                "SELECT retrieval_id, target_kind, target_id, assessment, effect, reason"
                f" FROM feedback_events WHERE status = 'accepted' AND target_kind != 'retrieval'"
                f" AND retrieval_id IN ({marks}) ORDER BY created_at, rowid",
                feedback_ids,
            ):
                assessments_by_retrieval.setdefault(r["retrieval_id"], []).append(
                    {
                        "retrieval_id": r["retrieval_id"],
                        "target_ordinal": exposure_ordinal.get(r["retrieval_id"]),
                        "target_kind": r["target_kind"],
                        "target_id": r["target_id"],
                        "assessment": r["assessment"],
                        "effect": r["effect"],
                    }
                )
        if raw_ids:
            marks = ",".join("?" * len(raw_ids))
            for r in conn.execute(
                "SELECT se.raw_event_id, sc.id AS schema_id, substr(sc.content_text, 1, 160) AS preview,"
                f" sc.status FROM schema_evidence se JOIN schemas sc ON sc.id = se.schema_id"
                f" WHERE se.raw_event_id IN ({marks}) ORDER BY sc.id",
                raw_ids,
            ):
                saved_by_raw.setdefault(r["raw_event_id"], []).append(
                    {"schema_id": r["schema_id"], "preview": r["preview"], "status": r["status"]}
                )
    except sqlite3.Error:
        pass

    events = []
    for item in page_rows:
        rid = item.get("retrieval_id")
        item["reconstructed"] = item.get("origin") == "backfill"
        item["target_ordinal"] = None
        if item["kind"] in _EXPOSURE_KINDS:
            item["items"] = items_by_retrieval.get(rid, [])
            item["admitted_count"] = admitted_by_retrieval.get(rid, 0)
        elif item["kind"] == "feedback":
            assessments: list[dict[str, Any]] = []
            for target_rid in item["retrieval_ids"]:
                assessments.extend(assessments_by_retrieval.get(target_rid, []))
            item["assessments"] = assessments
            item["feedback_count"] = len(assessments)
            item["assessed_count"] = len(assessments)
            effects: dict[str, int] = {}
            for a in assessments:
                if a["effect"]:
                    effects[a["effect"]] = effects.get(a["effect"], 0) + 1
            item["effects"] = effects
            for key in ("helped", "harmed", "no_effect"):
                item[f"{key}_count"] = effects.get(key, 0)
            item["target_ordinal"] = exposure_ordinal.get(rid)
            item["target_ordinals"] = [exposure_ordinal.get(t) for t in item["retrieval_ids"]]
        elif item["kind"] == "remember":
            item["summary"] = item.get("summary") or item.get("raw_text")
            saved = saved_by_raw.get(item.get("raw_event_id"), [])
            item["saved_memories"] = saved
            item["pending_consolidation"] = not saved
            if saved:
                item["memory_id"] = f"sch_{saved[0]['schema_id']}"
        elif item["kind"] == "commit" and not item.get("summary"):
            item["summary"] = session_outcome
        item.pop("raw_text", None)
        if item["kind"] in _EXPOSURE_KINDS and not item.get("summary"):
            item["summary"] = item.get("query") or item.get("goal")
        item.pop("query", None)
        item.pop("goal", None)
        events.append(item)
    return {
        "events": events,
        "total": total,
        "filtered_total": filtered_total,
        "kind_counts": kind_counts,
        "approximate": approximate,
        "next_after_id": events[-1]["id"] if events and len(events) == limit else None,
    }


def _session_events_payload(
    db_path: str, session_id: str, qs: dict[str, list[str]]
) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    conn = _connect(db_path)
    try:
        if not conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone():
            return {"error": "session not found"}
        kinds = [k for k in (qs.get("kinds", [""])[0] or "").split(",") if k]
        return _session_call_log(
            conn,
            session_id,
            after_id=int((qs.get("after_id") or ["0"])[0] or 0),
            limit=int((qs.get("limit") or ["200"])[0] or 200),
            kinds=kinds or None,
        )
    finally:
        conn.close()


_MEMORY_SESSIONS_LIMIT = 50


def _memory_sessions(conn: sqlite3.Connection, schema_id: int) -> tuple[list[dict[str, Any]], int]:
    """Sessions that created (evidence) or were exposed to a memory, newest first, plus the total."""
    total = conn.execute(
        "SELECT COUNT(*) FROM (SELECT session_id FROM schema_evidence WHERE schema_id = ?"
        " AND session_id IS NOT NULL UNION SELECT r.session_id FROM context_recall_items i"
        " JOIN context_recall_events r ON r.context_id = i.context_id"
        " WHERE i.memory_id IN (?, ?) AND i.admitted = 1 AND r.session_id IS NOT NULL)",
        (schema_id, str(schema_id), f"sch_{schema_id}"),
    ).fetchone()[0]
    rows = conn.execute(
        "WITH links AS ("
        " SELECT se.session_id AS session_id, 1 AS origin, 0 AS recalled, 0 AS retrieval_n"
        " FROM schema_evidence se WHERE se.schema_id = ? AND se.session_id IS NOT NULL"
        " UNION ALL"
        " SELECT r.session_id, 0, 1, 1 FROM context_recall_items i"
        " JOIN context_recall_events r ON r.context_id = i.context_id"
        " WHERE i.memory_id IN (?, ?) AND i.admitted = 1 AND r.session_id IS NOT NULL"
        ") SELECT l.session_id, MAX(l.origin) AS is_origin, SUM(l.retrieval_n) AS retrieval_count,"
        " s.started_ts, s.agent, s.outcome, COALESCE(s.final_goal, s.initial_goal, s.goal, '') AS goal"
        " FROM links l JOIN sessions s ON s.id = l.session_id"
        f" GROUP BY l.session_id ORDER BY s.started_ts DESC LIMIT {_MEMORY_SESSIONS_LIMIT}",
        (schema_id, str(schema_id), f"sch_{schema_id}"),
    ).fetchall()
    return [dict(r) for r in rows], int(total or 0)


def _procedure_detail(
    db_path: str,
    procedure_id: str,
    *,
    conn: sqlite3.Connection | None = None,
    missing_ok: bool = False,
) -> dict[str, Any]:
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    owns_connection = conn is None
    connection = conn or _connect(db_path)
    try:
        from slowave.symbolic.procedural_memory import load_procedures

        procedure = next(
            (item for item in load_procedures(connection) if item["id"] == procedure_id), None
        )
        if procedure is None:
            return {"error": "procedure not found", "procedure_id": procedure_id}
        session_id = procedure_id.removeprefix("proc_")
        session_row = connection.execute(
            "SELECT id, agent, scope_id, started_ts, ended_ts, verification_json, feedback_status, lifecycle_version, COALESCE(final_goal, initial_goal, goal, '') AS goal FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
        source_session = dict(session_row) if session_row else None
        procedure["client"] = client_info(source_session["agent"]) if source_session else None
        if source_session:
            source_session["verification"] = _json_dict(
                source_session.pop("verification_json", "{}")
            )
        retrievals: list[dict[str, Any]] = []
        try:
            retrievals = [
                dict(r)
                for r in connection.execute(
                    "SELECT DISTINCT r.context_id AS retrieval_id, r.session_id, r.scope_id, r.created_at, r.retrieval_type "
                    "FROM context_recall_events r LEFT JOIN context_recall_items i ON i.context_id=r.context_id "
                    "WHERE i.memory_id=? AND i.admitted=1 AND i.memory_type IN ('procedure','procedural_memory') ORDER BY r.created_at DESC LIMIT 100",
                    (procedure_id,),
                ).fetchall()
            ]
        except sqlite3.Error:
            pass
        feedback = [
            dict(r)
            for r in connection.execute(
                "SELECT event_id, retrieval_id, assessment, effect, contribution, reason, status, created_at FROM feedback_events WHERE target_kind='procedure' AND target_id=? ORDER BY created_at DESC",
                (procedure_id,),
            ).fetchall()
        ]
        procedure["use_history_totals"] = history(occasions(connection), "procedure", procedure_id)
        procedure["historical_evidence"] = procedure["evidence"]
        procedure["evidence"] = procedure["use_history_totals"]
        procedure["retrievals"] = retrievals
        procedure["feedback"] = feedback
        procedure["source_session"] = source_session
        _decorate_procedure(procedure)
        if source_session:
            source_session["goal"] = source_session.get("goal") or ""
        return {"procedure": procedure}
    except sqlite3.Error as exc:
        return {"error": str(exc), "procedure_id": procedure_id}
    finally:
        if owns_connection:
            connection.close()


def _prototypes_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return prototype list with member counts."""
    if not os.path.exists(db_path):
        return {"prototypes": [], "total": 0}
    limit = max(1, min(100, _qs_int(qs, "limit", 50)))
    conn = _connect(db_path)
    try:
        total_row = conn.execute("SELECT COUNT(*) AS n FROM semantic_prototypes").fetchone()
        rows = conn.execute(
            "SELECT p.id, p.support_count, p.variance, p.scale, p.last_updated_ts, "
            "COUNT(epm.episode_id) AS member_count "
            "FROM semantic_prototypes p "
            "LEFT JOIN episode_prototype_map epm ON epm.prototype_id = p.id "
            "GROUP BY p.id "
            "ORDER BY p.support_count DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return {
            "prototypes": [dict(r) for r in rows],
            "total": int(total_row["n"]) if total_row else 0,
        }
    finally:
        conn.close()


def _prototype_members(db_path: str, proto_id: int) -> dict[str, Any]:
    """Return episodes belonging to a prototype."""
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    conn = _connect(db_path)
    try:
        proto_row = conn.execute(
            "SELECT * FROM semantic_prototypes WHERE id = ?", (proto_id,)
        ).fetchone()
        if not proto_row:
            return {"error": "prototype not found"}
        eps = conn.execute(
            "SELECT e.id, e.event_id, e.ts, e.salience, r.content, r.type "
            "FROM episodic_memories e "
            "JOIN episode_prototype_map epm ON epm.episode_id = e.id "
            "JOIN raw_events r ON r.id = e.event_id "
            "WHERE epm.prototype_id = ? "
            "ORDER BY e.ts DESC",
            (proto_id,),
        ).fetchall()
        return {
            "prototype": dict(proto_row),
            "episodes": [dict(r) for r in eps],
        }
    finally:
        conn.close()


def _event_detail(db_path: str, event_id: int) -> dict[str, Any]:
    """Return a single raw event with its content."""
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT id, ts, type, content, session_id, metadata_json "
            "FROM raw_events WHERE id = ?",
            (event_id,),
        ).fetchone()
        if not row:
            return {"error": "event not found"}
        return {"event": dict(row)}
    finally:
        conn.close()


def _session_timeline(db_path: str, session_id: str) -> dict[str, Any]:
    """Return chronological timeline of a session with raw events and episodes."""
    if not os.path.exists(db_path):
        return {"error": "db not found"}
    conn = _connect(db_path)
    try:
        sess = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not sess:
            return {"error": "session not found"}
        events = conn.execute(
            "SELECT id, ts, type, content, metadata_json "
            "FROM raw_events WHERE session_id = ? ORDER BY ts ASC",
            (session_id,),
        ).fetchall()
        episodes = conn.execute(
            "SELECT e.id, e.event_id, e.ts, e.ts AS recorded_at, e.salience, e.recalled_count, "
            "r.content, r.metadata_json AS event_metadata_json "
            "FROM episodic_memories e "
            "JOIN raw_events r ON r.id = e.event_id "
            "WHERE r.session_id = ? "
            "ORDER BY e.ts ASC",
            (session_id,),
        ).fetchall()
        session = dict(sess)
        for key in ("task_context_json", "verification_json"):
            session[key.removesuffix("_json")] = _json_dict(session.pop(key, "{}"))
        session["client"] = client_info(session.get("agent"))
        event_items = []
        for row in events:
            item = dict(row)
            metadata = _json_dict(item.pop("metadata_json", "{}"))
            item["occurred_at"] = _occurred_at(metadata)
            provenance = _json_dict(metadata.get("provenance"))
            provenance.pop("request_id", None)
            provenance.pop("client_id", None)
            item["status"] = metadata.get("status")
            item["provenance"] = provenance
            event_items.append(item)
        episode_items = []
        for row in episodes:
            item = dict(row)
            event_metadata = _json_dict(item.pop("event_metadata_json", "{}"))
            item["occurred_at"] = _occurred_at(event_metadata)
            episode_items.append(item)
        return {
            "session": session,
            "events": event_items,
            "episodes": episode_items,
        }
    finally:
        conn.close()


def _pick_diverse_goals(goals: list[str], max_count: int = 3) -> list[str]:
    """Pick diverse example goals, avoiding near-duplicate phrases."""
    if not goals:
        return []
    deduped: list[str] = []
    seen_words: set[str] = set()
    for g in sorted(goals, key=len):
        if len(deduped) >= max_count:
            break
        words = set(g.lower().split())
        overlap = len(words & seen_words) / max(len(words), 1)
        if overlap < 0.6 or not seen_words:
            deduped.append(g)
            seen_words |= words
    return deduped


_PROC_ENCODER: Any = None  # module-level lazy singleton -- avoid reloading the
# ONNX embedding model on every dashboard request; the tab is fetched
# on-demand (tab click), not on the 2s auto-refresh loop, so a per-process
# singleton is enough (no cross-request cache/TTL needed).


def _get_proc_encoder() -> Any:
    global _PROC_ENCODER
    if _PROC_ENCODER is None:
        from slowave.symbolic.encoder import TextEncoder

        _PROC_ENCODER = TextEncoder()
    return _PROC_ENCODER


def _json_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _is_lifecycle_hook_query(value: Any) -> bool:
    """Identify injected lifecycle reminders so they do not masquerade as use cases."""

    query = str(value or "").casefold()
    return "<hook_prompt" in query or "slowave mandatory:" in query


def _lifecycle_health(conn) -> dict[str, Any]:
    """Return current lifecycle adoption/closure indicators without legacy mixing."""
    session_rows = conn.execute(
        "SELECT lifecycle_version, feedback_status, COUNT(*) AS n FROM sessions "
        "GROUP BY lifecycle_version, feedback_status"
    ).fetchall()
    versions: dict[str, int] = {}
    closure = {"complete": 0, "incomplete": 0, "pending": 0}
    for row in session_rows:
        version = str(row["lifecycle_version"] or "legacy")
        versions[version] = versions.get(version, 0) + int(row["n"])
        if version == LIFECYCLE_VERSION:
            status = str(row["feedback_status"] or "pending")
            closure[status if status in closure else "pending"] += int(row["n"])
    feedback = {
        str(row["status"]): int(row["n"])
        for row in conn.execute(
            "SELECT status, COUNT(*) AS n FROM feedback_events GROUP BY status"
        ).fetchall()
    }
    provenance = conn.execute(
        "SELECT COUNT(*) AS total, SUM(CASE WHEN metadata_json LIKE '%\"provenance\"%' "
        "THEN 1 ELSE 0 END) AS available FROM raw_events"
    ).fetchone()
    trajectories = conn.execute(
        "SELECT COUNT(*) AS events, COUNT(DISTINCT session_id) AS sessions FROM raw_events "
        "WHERE type LIKE 'trajectory:%'"
    ).fetchone()
    trajectory_episodes = conn.execute(
        "SELECT COUNT(*) AS n FROM episodic_memories e JOIN raw_events r ON r.id=e.event_id "
        "WHERE r.type LIKE 'trajectory:%'"
    ).fetchone()
    return {
        "session_versions": versions,
        "feedback_closure": closure,
        "feedback_events": feedback,
        "provenance": {
            "available": int(provenance["available"] or 0),
            "total": int(provenance["total"] or 0),
        },
        "trajectory": {
            "events": int(trajectories["events"] or 0),
            "sessions": int(trajectories["sessions"] or 0),
            "episodes_formed": int(trajectory_episodes["n"] or 0),
        },
    }


def _procedural_memory_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return only canonical structured procedural-memory dogfood data.

    This view reports standalone procedures, retrievals, observed influence,
    downstream outcomes, and truth-maintenance feedback. It does not infer
    procedure families or hard applicability.
    """
    if not os.path.exists(db_path):
        return {"status": "db_not_found", "procedures": []}

    scope_filter = (qs.get("scope") or [""])[0].strip()
    cohort = (qs.get("cohort") or [LIFECYCLE_VERSION])[0].strip()
    # Preserve the prior v9 cohort for historical inspection while making the
    # default follow the installed lifecycle contract.
    if cohort not in {LIFECYCLE_VERSION, "v9", "all"}:
        cohort = LIFECYCLE_VERSION
    sort = (qs.get("sort") or ["recent"])[0].strip()
    if sort not in {
        "recent",
        "id",
        "summary",
        "scope",
        "outcome",
        "verification",
        "retrieved",
        "used",
        "use_rate",
        "helped",
        "no_effect",
        "harmed",
        "unknown",
        "feedback_coverage",
        "last_retrieved",
        "last_used",
        "source_activity",
    }:
        sort = "recent"
    direction = (qs.get("dir") or ["desc"])[0].strip()
    if direction not in {"asc", "desc"}:
        direction = "desc"
    per_page = max(5, min(100, _qs_int(qs, "per_page", _qs_int(qs, "limit", 25))))
    page = max(1, _qs_int(qs, "page", 1))
    conn = _connect(db_path)
    try:
        from slowave.symbolic.procedural_memory import load_procedures

        metrics = _effectiveness_payload(
            db_path, {**qs, "library": ["procedure"], "cohort": [cohort]}
        )
        precedents = load_procedures(conn, scope=scope_filter or None)
        if cohort != "all":
            cohort_session_ids = {
                str(row["id"])
                for row in conn.execute(
                    "SELECT id FROM sessions WHERE lifecycle_version = ?", (cohort,)
                )
            }
            precedents = [
                item
                for item in precedents
                if str(item["id"]).removeprefix("proc_") in cohort_session_ids
            ]
        outcome_counts = {"success": 0, "partial": 0, "failure": 0, "unknown": 0}
        for precedent in precedents:
            key = precedent["outcome"] if precedent["outcome"] in outcome_counts else "unknown"
            outcome_counts[key] += 1

        where = "WHERE outcome IS NOT NULL"
        params: list[Any] = []
        if cohort != "all":
            where += " AND lifecycle_version = ?"
            params.append(cohort)
        if scope_filter:
            where += " AND scope_id = ?"
            params.append(scope_filter)
        completed_row = conn.execute(
            f"SELECT COUNT(*) AS n FROM sessions {where}", params
        ).fetchone()
        completed_sessions = int(completed_row["n"] if completed_row else 0)

        retrieval_where = ""
        retrieval_params: list[Any] = []
        retrieval_conditions: list[str] = []
        if cohort != "all":
            retrieval_conditions.append("s.lifecycle_version = ?")
            retrieval_params.append(cohort)
        if scope_filter:
            retrieval_conditions.append("r.scope_id = ?")
            retrieval_params.append(scope_filter)
        if retrieval_conditions:
            retrieval_where = "WHERE " + " AND ".join(retrieval_conditions)
        retrieval_rows = conn.execute(
            "SELECT r.context_id, r.retrieval_type, r.session_id, r.scope_id, r.query, r.goal, "
            "r.response_json, r.created_at FROM context_recall_events r "
            "JOIN sessions s ON s.id = r.session_id "
            f"{retrieval_where} ORDER BY created_at DESC",
            retrieval_params,
        ).fetchall()
        procedure_retrievals: list[dict[str, Any]] = []
        for row in retrieval_rows:
            procedure_ids = [
                str(i["memory_id"])
                for i in conn.execute(
                    "SELECT DISTINCT memory_id FROM context_recall_items WHERE context_id=? AND admitted=1 AND memory_type IN ('procedure','procedural_memory')",
                    [row["context_id"]],
                )
            ]
            if procedure_ids:
                procedure_retrievals.append(
                    {
                        "retrieval_id": row["context_id"],
                        "retrieval_type": row["retrieval_type"],
                        "session_id": row["session_id"],
                        "scope_id": row["scope_id"],
                        "query": row["query"] or row["goal"] or "",
                        "procedure_ids": procedure_ids,
                        "is_lifecycle_hook": _is_lifecycle_hook_query(row["query"] or ""),
                        "created_at": row["created_at"],
                    }
                )

        use_where = "WHERE e.type = 'task_complete'"
        use_params: list[Any] = []
        if scope_filter:
            use_where += " AND s.scope_id = ?"
            use_params.append(scope_filter)
        use_rows = conn.execute(
            "SELECT s.id AS session_id, e.metadata_json FROM sessions s "
            "JOIN raw_events e ON e.session_id = s.id "
            f"{use_where} ORDER BY e.id",
            use_params,
        ).fetchall()
        procedure_uses_by_session: dict[str, dict[str, dict[str, Any]]] = {}
        for row in use_rows:
            uses = _json_list(_json_dict(row["metadata_json"]).get("procedure_uses"))
            procedure_uses_by_session[str(row["session_id"])] = {
                str(use.get("procedure_id")): use
                for use in uses
                if isinstance(use, dict) and use.get("procedure_id")
            }

        v9_where = "WHERE f.target_kind = 'procedure'"
        v9_params: list[Any] = []
        if cohort != "all":
            v9_where += " AND s.lifecycle_version = ?"
            v9_params.append(cohort)
        if scope_filter:
            v9_where += " AND f.scope_id = ?"
            v9_params.append(scope_filter)
        v9_rows = conn.execute(
            "SELECT f.event_id, f.retrieval_id, f.target_id, f.assessment, f.effect, f.coverage, "
            "f.contribution, f.reason, f.refines_event_id, f.mutation_mode, f.status, "
            "f.rejection_reason, f.created_at "
            "FROM feedback_events f JOIN sessions s ON s.id = f.session_id "
            f"{v9_where} ORDER BY f.created_at, f.rowid",
            v9_params,
        ).fetchall()
        v9_feedback_by_retrieval: dict[str, list[dict[str, Any]]] = {}
        v9_latest_assessment: dict[tuple[str, str], dict[str, Any]] = {}
        v9_feedback_counts = {
            "used": 0,
            "not_used": 0,
            "irrelevant": 0,
            "unassessable": 0,
            "helped": 0,
            "no_effect": 0,
            "harmed": 0,
            "unknown": 0,
            "accepted": 0,
            "rejected": 0,
        }
        for row in v9_rows:
            item = dict(row)
            item["source"] = "v9"
            retrieval_id = str(row["retrieval_id"])
            v9_feedback_by_retrieval.setdefault(retrieval_id, []).append(item)
            status = str(row["status"])
            v9_feedback_counts[status if status in {"accepted", "rejected"} else "rejected"] += 1
            if status == "accepted":
                assessment = str(row["assessment"] or "")
                effect = str(row["effect"] or "unknown")
                if assessment in {"used", "not_used", "irrelevant", "unassessable"}:
                    v9_feedback_counts[assessment] += 1
                if assessment == "used" and effect in {"helped", "no_effect", "harmed", "unknown"}:
                    v9_feedback_counts[effect] += 1
                v9_latest_assessment[(retrieval_id, str(row["target_id"]))] = {
                    "procedure_id": str(row["target_id"]),
                    "use": assessment,
                    "effect": effect,
                    "contribution": row["contribution"],
                    "reason": row["reason"],
                    "refines_event_id": row["refines_event_id"],
                    "mutation_mode": row["mutation_mode"],
                    "created_at": row["created_at"],
                    "source": "v9",
                }

        feedback_where = ""
        feedback_params: list[Any] = []
        feedback_conditions: list[str] = []
        if cohort != "all":
            feedback_conditions.append("s.lifecycle_version = ?")
            feedback_params.append(cohort)
        if scope_filter:
            feedback_conditions.append("f.scope_id = ?")
            feedback_params.append(scope_filter)
        if feedback_conditions:
            feedback_where = "WHERE " + " AND ".join(feedback_conditions)
        feedback_rows = conn.execute(
            "SELECT f.context_id, f.feedback, f.outcome, f.used_procedure_ids_json, "
            "f.irrelevant_procedure_ids_json, f.stale_procedure_ids_json, "
            "f.wrong_procedure_ids_json, f.created_at FROM context_feedback_events f "
            "JOIN sessions s ON s.id = f.session_id "
            f"{feedback_where} ORDER BY created_at DESC",
            feedback_params,
        ).fetchall()
        legacy_feedback_counts = {"used": 0, "irrelevant": 0, "stale": 0, "wrong": 0}
        feedback_by_retrieval: dict[str, list[dict[str, Any]]] = {}
        for row in feedback_rows:
            item = {
                "feedback": row["feedback"],
                "outcome": row["outcome"],
                "used": _json_list(row["used_procedure_ids_json"]),
                "irrelevant": _json_list(row["irrelevant_procedure_ids_json"]),
                "stale": _json_list(row["stale_procedure_ids_json"]),
                "wrong": _json_list(row["wrong_procedure_ids_json"]),
                "created_at": row["created_at"],
            }
            if any(item[key] for key in legacy_feedback_counts):
                item["source"] = "legacy"
                feedback_by_retrieval.setdefault(str(row["context_id"]), []).append(item)
                for key in legacy_feedback_counts:
                    legacy_feedback_counts[key] += len(item[key])

        reverse = direction == "desc"

        def sort_key(item: dict[str, Any]) -> Any:
            if sort == "retrieved":
                return (
                    item["evidence"]["retrieved"],
                    item["evidence"]["used"],
                    item["created_at"],
                )
            if sort == "used":
                return (
                    item["evidence"]["used"],
                    item["evidence"]["retrieved"],
                    item["created_at"],
                )
            if sort in {"helped", "no_effect", "harmed", "unknown"}:
                return (
                    item["evidence"].get(sort, 0),
                    item["evidence"]["retrieved"],
                    item["created_at"],
                )
            if sort == "use_rate":
                retrieved = item["evidence"]["retrieved"]
                return (
                    item["evidence"]["used"] / retrieved if retrieved else -1,
                    retrieved,
                    item["created_at"],
                )
            if sort == "feedback_coverage":
                return (item.get("feedback_complete", 0), item["created_at"])
            if sort == "last_retrieved":
                return (item.get("last_retrieved_ts") or 0, item["created_at"])
            if sort == "last_used":
                return (item.get("last_used_ts") or 0, item["created_at"])
            if sort == "source_activity":
                return str(item.get("source_activity_id") or "").casefold()
            if sort == "id":
                return str(item["id"]).casefold()
            if sort == "summary":
                return str(item.get("summary") or item.get("goal") or "").casefold()
            if sort == "scope":
                return str(item.get("scope_id") or "").casefold()
            if sort == "outcome":
                return str(item.get("outcome") or "").casefold()
            if sort == "verification":
                return str(item.get("verification", {}).get("status") or "").casefold()
            return item["created_at"]

        # Count every exposure here, including unassessed ones.  Canonical
        # v9 feedback already contributes use/effect evidence in
        # load_procedures(), which also feeds retrieval ranking.
        v9_exposures = {
            (str(item["retrieval_id"]), str(procedure_id))
            for item in procedure_retrievals
            for procedure_id in item["procedure_ids"]
        }
        for precedent in precedents:
            evidence = precedent["evidence"]
            procedure_id = str(precedent["id"])
            evidence["retrieved"] = sum(
                exposed_id == procedure_id for _retrieval_id, exposed_id in v9_exposures
            )

        for precedent in precedents:
            session_id = str(precedent["id"]).removeprefix("proc_")
            session_row = conn.execute(
                "SELECT verification_json, lifecycle_version, agent FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            precedent["client"] = client_info(session_row["agent"]) if session_row else None
            precedent["verification"] = (
                _json_dict(session_row["verification_json"]) if session_row else {}
            )
            precedent["lifecycle_version"] = (
                session_row["lifecycle_version"] if session_row else None
            )
            precedent["source_activity_id"] = session_id
            related_retrievals = [
                item for item in procedure_retrievals if precedent["id"] in item["procedure_ids"]
            ]
            precedent["last_retrieved_ts"] = (
                max((int(item.get("created_at") or 0) for item in related_retrievals), default=0)
                or None
            )
            precedent["last_used_ts"] = (
                max(
                    (
                        int(row["created_at"] or 0)
                        for row in v9_rows
                        if str(row["target_id"]) == str(precedent["id"])
                        and str(row["status"]) == "accepted"
                        and str(row["assessment"]) == "used"
                    ),
                    default=0,
                )
                or None
            )
            precedent["feedback_complete"] = sum(
                1
                for row in v9_rows
                if str(row["target_id"]) == str(precedent["id"])
                and str(row["status"]) == "accepted"
                and str(row["coverage"] or "") == "complete"
            )

        period_from, period_to = bounds(qs)
        canonical_occasions = occasions(
            conn, "r.created_at>=? AND r.created_at<=?", [period_from, period_to]
        )
        for precedent in precedents:
            precedent["historical_evidence"] = precedent["evidence"]
            precedent["evidence"] = history(canonical_occasions, "procedure", precedent["id"])
            precedent["last_retrieved_ts"] = precedent["evidence"]["last_retrieved"]
            precedent["last_used_ts"] = precedent["evidence"]["last_used"]
            _decorate_procedure(precedent)
        outcome_filter = (qs.get("outcome") or [""])[0].strip()
        verification_filter = (qs.get("verification") or [""])[0].strip()
        retrieved_filter = (qs.get("retrieved") or [""])[0].strip()
        from_ts = _qs_int(qs, "saved_from", 0)
        saved_to_ts = _qs_int(qs, "saved_to", 0)
        if outcome_filter:
            precedents = [item for item in precedents if item.get("outcome") == outcome_filter]
        if verification_filter:
            precedents = [
                item
                for item in precedents
                if item.get("verification", {}).get("status") == verification_filter
            ]
        if retrieved_filter == "yes":
            precedents = [item for item in precedents if item["evidence"]["retrieved"] > 0]
        elif retrieved_filter == "never":
            precedents = [item for item in precedents if item["evidence"]["retrieved"] == 0]
        if from_ts:
            precedents = [
                item for item in precedents if int(item.get("created_at") or 0) >= from_ts
            ]

        if saved_to_ts:
            precedents = [
                item for item in precedents if int(item.get("created_at") or 0) <= saved_to_ts
            ]

        if period_from or (qs.get("to") or [""])[0]:
            precedents = [
                item
                for item in precedents
                if period_from <= int(item.get("created_at") or 0) <= period_to
            ]

        ordered_precedents = sorted(precedents, key=sort_key, reverse=reverse)
        filtered_total = len(ordered_precedents)
        recent_precedents = ordered_precedents[(page - 1) * per_page : page * per_page]
        for precedent in recent_precedents:
            precedent_retrievals = []
            for item in procedure_retrievals:
                if precedent["id"] not in item["procedure_ids"]:
                    continue
                item = dict(item)
                item["procedure_assessment"] = v9_latest_assessment.get(
                    (str(item["retrieval_id"]), precedent["id"])
                )
                item["historical_assessment"] = procedure_uses_by_session.get(
                    str(item["session_id"]), {}
                ).get(precedent["id"])
                precedent_retrievals.append(item)
            precedent["retrievals"] = precedent_retrievals[:20]
        recent_retrievals = []
        for item in procedure_retrievals[:per_page]:
            item = dict(item)
            item["feedback"] = [
                *v9_feedback_by_retrieval.get(item["retrieval_id"], []),
                *feedback_by_retrieval.get(item["retrieval_id"], []),
            ]
            recent_retrievals.append(item)

        return {
            "status": "dogfooding" if precedents else "awaiting_structured_attempts",
            "scope": scope_filter or None,
            "cohort": cohort,
            "sort": sort,
            "sort_direction": direction,
            "completed_sessions": completed_sessions,
            "structured_attempts": len(precedents),
            "capture_rate": (len(precedents) / completed_sessions if completed_sessions else 0.0),
            "outcomes": outcome_counts,
            "procedures": recent_precedents,
            "pagination": {"page": page, "per_page": per_page, "total": filtered_total},
            "influence_counts": {
                key: sum(item["evidence"][key] for item in precedents)
                for key in (
                    "retrieved",
                    "used",
                    "not_used",
                    "irrelevant",
                    "helped",
                    "no_effect",
                    "harmed",
                    "unknown",
                )
            },
            "procedure_retrievals": len(procedure_retrievals),
            "hook_retrievals": sum(item["is_lifecycle_hook"] for item in procedure_retrievals),
            "hook_procedure_exposures": sum(
                len(item["procedure_ids"])
                for item in procedure_retrievals
                if item["is_lifecycle_hook"]
            ),
            "feedback_counts": {
                **legacy_feedback_counts,
                "v9": v9_feedback_counts,
                "legacy": legacy_feedback_counts,
            },
            "recent_retrievals": recent_retrievals,
            "metrics": metrics,
            "summary": {
                "current_procedures": metrics.get("procedure_total"),
                "retrieved_procedures": metrics.get("procedure_exposed"),
                "used_procedures": metrics.get("procedure_used"),
                "assessed_retrieved_procedures": metrics.get("procedure_assessed"),
                "helpful_assessments": metrics.get("procedure_helped"),
                "effect_assessed": metrics.get("effect_known"),
                "harmful_assessments": metrics.get("procedure_harmed"),
            },
        }
    finally:
        conn.close()


def _procedures_payload(db_path: str, qs: dict[str, list[str]]) -> dict[str, Any]:
    """Return procedural memory clusters via the validated embedding +
    alignment + average-linkage method -- the same method
    scripts/analyze_procedural_signal.py uses to check the Phase 2 gate.
    See slowave/symbolic/procedural.py and
    private/docs/iterations/20260727_procedural_memory_phase2_plan.md.

    Previously this endpoint clustered by raw event-TYPE signature, which
    Phase 1 proved carries zero procedural signal -- replaced entirely
    rather than kept alongside, so there's exactly one definition of
    "procedure cluster" in the codebase.
    """
    from slowave.symbolic.procedural import (
        build_embedding_caches,
        cluster_sessions,
        rank_clusters,
    )

    if not os.path.exists(db_path):
        return {
            "clusters": [],
            "gate": "db_not_found",
            "step_sessions": 0,
            "qualified_sessions": 0,
        }

    min_sessions = max(2, min(20, _qs_int(qs, "min_sessions", 2)))
    max_clusters = max(5, min(50, _qs_int(qs, "limit", 20)))
    threshold = 0.4
    scope_filter = (qs.get("scope") or [""])[0].strip()

    conn = _connect(db_path)
    try:
        from slowave.symbolic.procedural_memory import form_families, load_attempts

        structured_attempts, legacy_trace_sessions = load_attempts(conn, scope=scope_filter or None)
        if structured_attempts:
            families = [
                family
                for family in form_families(structured_attempts, min_support=min_sessions)
                if len(family.member_ids) >= min_sessions
            ][:max_clusters]
            member_ids = {member for family in families for member in family.member_ids}
            clusters_out = []
            for family in families:
                data = family.as_dict()
                total = len(family.member_ids)
                clusters_out.append(
                    {
                        "cluster_id": family.family_id,
                        "family_id": family.family_id,
                        "session_count": total,
                        "successes": family.successes,
                        "partials": family.partials,
                        "failures": family.failures,
                        "success_rate": family.successes / total if total else 0.0,
                        "goal_coherence": 0.0,
                        "anti_pattern": family.status == "warning",
                        "competes_with": [],
                        "example_goals": list(family.source_goals)[:3],
                        "example_steps": [step.summary for step in family.steps],
                        "structured_steps": data["steps"],
                        "preconditions": data["preconditions"],
                        "context_facets": data["context_facets"],
                        "warnings": data["warnings"],
                        "status": family.status,
                        "min_pairwise_alignment": data["min_pairwise_alignment"],
                        "scope_id": family.scope_id or "",
                        "session_ids": list(family.member_ids)[:20],
                        "total_session_ids": total,
                    }
                )
            supported = sum(family.status == "supported" for family in families)
            return {
                "mode": "structured",
                "clusters": clusters_out,
                "total_clusters_found": len(clusters_out),
                "total_sessions_in_clusters": len(member_ids),
                "structured_attempts": len(structured_attempts),
                "legacy_trace_sessions": legacy_trace_sessions,
                "unassigned_attempts": len(structured_attempts) - len(member_ids),
                "eligible_families": supported,
                "warning_families": sum(family.status == "warning" for family in families),
                "min_sessions": min_sessions,
                "gate": (
                    "structured_families_found" if families else "insufficient_structured_data"
                ),
                "method": "controlled_steps+complete_link",
            }

        qualified_row = conn.execute(
            "SELECT COUNT(*) AS n FROM sessions WHERE goal IS NOT NULL AND outcome IS NOT NULL"
        ).fetchone()
        qualified_sessions = int(qualified_row["n"]) if qualified_row else 0

        scope_clause = ""
        scope_params: list[Any] = []
        if scope_filter:
            scope_clause = "AND scope_id = ?"
            scope_params.append(scope_filter)

        session_rows = conn.execute(
            f"SELECT id, goal, outcome, scope_id FROM sessions "
            f"WHERE goal IS NOT NULL AND outcome IS NOT NULL {scope_clause} "
            f"ORDER BY started_ts",
            scope_params,
        ).fetchall()

        sessions: list[dict[str, Any]] = []
        for row in session_rows:
            step_rows = conn.execute(
                "SELECT content FROM raw_events WHERE session_id = ? AND type = 'step' ORDER BY ts",
                (row["id"],),
            ).fetchall()
            step_contents = [r["content"] for r in step_rows if r["content"]]
            sessions.append(
                {
                    "id": row["id"],
                    "goal": row["goal"] or "",
                    "outcome": row["outcome"] or "unknown",
                    "scope_id": row["scope_id"],
                    "step_contents": step_contents,
                    "has_steps": len(step_contents) > 0,
                }
            )

        step_sessions = [s for s in sessions if s["has_steps"]]

        if len(step_sessions) < min_sessions:
            return {
                "clusters": [],
                "total_clusters_found": 0,
                "total_sessions_in_clusters": 0,
                "step_sessions": len(step_sessions),
                "qualified_sessions": qualified_sessions,
                "min_sessions": min_sessions,
                "min_for_detection": min_sessions,
                "gate": "insufficient_data",
            }

        encoder = _get_proc_encoder()
        step_cache, goal_cache = build_embedding_caches(sessions, encoder)
        clusters = cluster_sessions(sessions, step_cache, goal_cache, threshold=threshold)
        ranked = rank_clusters(clusters, min_sessions, max_clusters, goal_cache=goal_cache)

        n_good = sum(1 for c in ranked if c["goal_coherence"] >= 0.3)
        gate_pass = n_good >= 5
        total_sessions_in_clusters = sum(c["session_count"] for c in ranked)

        clusters_out: list[dict[str, Any]] = []
        for c in ranked:
            full_members = clusters.get(c["cluster_id"], [])
            session_ids_full = [m["id"] for m in full_members]
            scope_id = scope_filter or (full_members[0]["scope_id"] if full_members else "") or ""
            clusters_out.append(
                {
                    "cluster_id": c["cluster_id"],
                    "session_count": c["session_count"],
                    "successes": c["successes"],
                    "failures": c["failures"],
                    "success_rate": c["success_rate"],
                    "goal_coherence": c["goal_coherence"],
                    "anti_pattern": c["anti_pattern"],
                    "competes_with": c.get("competes_with", []),
                    "example_goals": _pick_diverse_goals(c["example_goals"], max_count=3),
                    "example_steps": c["example_steps"],
                    "scope_id": str(scope_id),
                    "session_ids": session_ids_full[:20],
                    "total_session_ids": len(session_ids_full),
                }
            )

        return {
            "mode": "legacy",
            "clusters": clusters_out,
            "total_clusters_found": len(clusters_out),
            "total_sessions_in_clusters": total_sessions_in_clusters,
            "step_sessions": len(step_sessions),
            "qualified_sessions": qualified_sessions,
            "min_sessions": min_sessions,
            "n_good_clusters": n_good,
            "gate_target": 5,
            "gate_pass": gate_pass,
            "gate": (
                "target_met"
                if gate_pass
                else ("clusters_found" if clusters_out else "no_clusters_found")
            ),
            "threshold": threshold,
            "method": "embedding+alignment+average_linkage",
            "legacy_trace_sessions": len(step_sessions),
            "structured_attempts": 0,
        }
    finally:
        conn.close()


from slowave.dashboard._html import render_index_html  # noqa: E402


def _graph_health_payload(db_path: str) -> dict[str, Any]:
    """Return full graph health metrics for the /api/debug/graph endpoint."""
    from slowave.core.graph_health import compute

    return compute(db_path)
