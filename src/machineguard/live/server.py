"""Serve the live page and the monitor's current state on this computer only (127.0.0.1)."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(monitor, page_file, host="127.0.0.1", port=8000):
    """A server with two routes: / is the live page, /state is the monitor's state as JSON."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = self.path.split("?")[0]
            if route == "/state":
                self._send(200, "application/json", json.dumps(monitor.state()).encode("utf-8"))
            elif route in ("/", "/index.html"):
                self._send(200, "text/html; charset=utf-8", page_file.read_bytes())
            else:
                self._send(404, "text/plain; charset=utf-8", b"Not found")

        def _send(self, code, content_type, body):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # keep the terminal for the monitor's own messages
            pass

    return ThreadingHTTPServer((host, port), Handler)
