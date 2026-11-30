import json
import threading
import urllib.error
import urllib.request

import pytest

from live_helpers import RPM, make_monitor, quiet
from machineguard.live.server import make_server


@pytest.fixture
def address(tmp_path):
    page = tmp_path / "live.html"
    page.write_text("<title>live</title>", encoding="utf-8")
    monitor = make_monitor()
    monitor.push(quiet(), RPM)
    server = make_server(monitor, page, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.headers["Content-Type"], response.read()


def test_state_is_served_as_json(address):
    status, content_type, body = get(address + "/state")
    assert status == 200 and "json" in content_type and json.loads(body)["status"]["waiting"] is False


def test_the_page_is_served_at_the_root(address):
    assert b"<title>live</title>" in get(address + "/")[2]


def test_an_unknown_route_is_a_404(address):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(address + "/secret")
    assert caught.value.code == 404


def test_the_server_listens_on_this_computer_only(tmp_path):
    page = tmp_path / "p.html"
    page.write_text("x")
    server = make_server(make_monitor(), page, port=0)
    assert server.server_address[0] == "127.0.0.1"
    server.server_close()


@pytest.fixture
def assets_address(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "shared.css").write_text("body{}", encoding="utf-8")
    (assets / "gauge.js").write_text("export const x = 1;", encoding="utf-8")
    (assets / "secret.py").write_text("password = 1", encoding="utf-8")
    (tmp_path / "outside.css").write_text("outside", encoding="utf-8")
    page = tmp_path / "live.html"
    page.write_text("<title>live</title>", encoding="utf-8")
    server = make_server(make_monitor(), page, port=0, assets_dir=assets)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def fetch(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.headers["Content-Type"], response.read()


def test_stylesheets_and_scripts_are_served_with_the_right_type(assets_address):
    assert fetch(assets_address + "/assets/shared.css") == ("text/css; charset=utf-8", b"body{}")
    content_type, body = fetch(assets_address + "/assets/gauge.js")
    assert content_type == "text/javascript; charset=utf-8" and body == b"export const x = 1;"


@pytest.mark.parametrize(
    "path", ["/assets/missing.css", "/assets/secret.py", "/assets/..%2foutside.css", "/assets/a/b.css"]
)
def test_other_files_are_not_served(assets_address, path):
    with pytest.raises(urllib.error.HTTPError) as caught:
        fetch(assets_address + path)
    assert caught.value.code == 404


def test_without_an_assets_folder_nothing_is_served(address):
    with pytest.raises(urllib.error.HTTPError) as caught:
        fetch(address + "/assets/shared.css")
    assert caught.value.code == 404
