from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

from slowave import __version__
from slowave.cli.diagnostics import check_http_daemon
from slowave.cli.output import Status


@contextmanager
def _daemon_reporting(version: str) -> Iterator[int]:
    class Health(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"version": version, "active_sessions": 2}).encode())

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()


def test_doctor_warns_when_the_daemon_runs_another_version() -> None:
    with _daemon_reporting("0.0.1") as port:
        result = check_http_daemon(port=port)

    assert result.status == Status.WARN
    assert "v0.0.1" in result.detail
    assert f"v{__version__}" in result.detail
    assert result.remediation == "Run: slowave restart"


def test_doctor_accepts_a_daemon_running_the_installed_version() -> None:
    with _daemon_reporting(__version__) as port:
        result = check_http_daemon(port=port)

    assert result.status == Status.OK
