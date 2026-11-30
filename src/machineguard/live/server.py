"""Serve the live pages and the monitors' current state on this computer only (127.0.0.1)."""

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MACHINE_STATE_ROUTE = re.compile(r"^/machines/([A-Za-z0-9_-]{1,40})/state$")
ASSET_ROUTE = re.compile(r"^/assets/([A-Za-z0-9_-]+\.(?:css|js))$")  # one file name, only styles and scripts
ASSET_TYPES = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}


def make_server(monitor, page_file, host="127.0.0.1", port=8000, assets_dir=None):
    """One machine: / is the live page, /state is the monitor's state as JSON, /assets/<file> its styles and scripts."""

    def resolve(route):
        if route == "/state":
            return _json(monitor.state())
        if route in ("/", "/index.html"):
            return _html(page_file)
        return _asset(route, assets_dir)

    return _server(resolve, host, port)


def make_fleet_server(fleet, fleet_page, machine_page, host="127.0.0.1", port=8000, assets_dir=None):
    """Many machines: / is the overview, /machine?id=... one machine; /machines and /machines/<id>/state are JSON."""

    def resolve(route):
        if route in ("/", "/index.html"):
            return _html(fleet_page)
        if route == "/machine":
            return _html(machine_page)
        if route == "/machines":
            return _json(fleet.overview())
        match = MACHINE_STATE_ROUTE.match(route)
        if match:
            try:
                return _json(fleet.state(match.group(1)))
            except KeyError:
                return _not_found()
        return _asset(route, assets_dir)

    return _server(resolve, host, port)


def _json(data):
    return 200, "application/json", json.dumps(data).encode("utf-8")


def _html(page_file):
    return 200, "text/html; charset=utf-8", page_file.read_bytes()


def _asset(route, assets_dir):
    """A style or script from the assets folder; anything else (or no folder) is a 404."""
    match = ASSET_ROUTE.match(route)
    if assets_dir is None or not match:
        return _not_found()
    file = assets_dir / match.group(1)
    if not file.is_file():
        return _not_found()
    return 200, ASSET_TYPES[file.suffix], file.read_bytes()


def _not_found():
    return 404, "text/plain; charset=utf-8", b"Not found"


def _server(resolve, host, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            code, content_type, body = resolve(urlsplit(self.path).path)
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # keep the terminal for the monitor's own messages
            pass

    return ThreadingHTTPServer((host, port), Handler)
