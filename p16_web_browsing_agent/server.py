"""Serve the demo shops on http://localhost:<port>/ so a REAL browser (Playwright, or yours) can open them."""
from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from p16_web_browsing_agent.shops import render

DEFAULT_PORT = 8765


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (the name is fixed by http.server)
        status, html = render(self.path)
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):     # keep the console quiet
        pass


def start(port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Start the server in a background thread (only on 127.0.0.1: not reachable from other machines)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
