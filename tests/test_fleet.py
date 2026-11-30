import json
import threading
import urllib.error
import urllib.request

import pytest

from live_helpers import RPM, loud, make_monitor, quiet
from machineguard.live.fleet import STALE_SECONDS, Fleet, load_fleet_file
from machineguard.live.machine_config import ERROR, ConfigIssue
from machineguard.live.server import make_fleet_server


def make_fleet(clock=None):
    healthy, faulty = make_monitor(), make_monitor()
    healthy.push(quiet(), RPM)
    faulty.push(quiet(), RPM)
    faulty.push(loud(), RPM)
    fleet = Fleet(clock=clock) if clock else Fleet()
    fleet.add_machine("pump-a", "Pump A", healthy)
    fleet.add_machine("fan-b", "Fan B", faulty)
    fleet.add_unsupported("comp-d", "Compressor D", [ConfigIssue(ERROR, "different bearing")])
    return fleet


def test_the_overview_lists_the_machine_needing_attention_first():
    states = [machine["state"] for machine in make_fleet().overview()["machines"]]
    assert states == ["alert", "unsupported", "healthy"]


def test_each_machine_keeps_its_own_status():
    machines = {m["id"]: m for m in make_fleet().overview()["machines"]}
    assert machines["fan-b"]["part"] == "OR" and machines["pump-a"]["level"] == 0


def test_counts_add_up_to_the_number_of_machines():
    overview = make_fleet().overview()
    assert sum(overview["counts"].values()) == 3 and overview["counts"]["alert"] == 1


def test_an_unsupported_machine_says_why_and_is_not_judged():
    machine = next(m for m in make_fleet().overview()["machines"] if m["id"] == "comp-d")
    assert (
        machine["state_label"] == "Not supported"
        and machine["message"] == "different bearing"
        and machine["level"] is None
    )


def test_a_machine_that_goes_silent_is_listed_as_no_data_not_healthy():
    import time

    fleet = make_fleet(clock=lambda: time.time() + STALE_SECONDS + 5)
    machines = {m["id"]: m for m in fleet.overview()["machines"]}
    assert machines["pump-a"]["state"] == "no_data" and machines["fan-b"]["state"] == "no_data"


def test_a_machine_with_no_data_yet_is_starting_then_no_data():
    now = [1000.0]
    fleet = Fleet(clock=lambda: now[0])
    fleet.add_machine("new", "New", make_monitor())
    assert fleet.overview()["machines"][0]["state"] == "starting"
    now[0] += STALE_SECONDS + 1
    assert fleet.overview()["machines"][0]["state"] == "no_data"


def test_the_detail_of_one_machine_is_its_monitor_state():
    assert make_fleet().state("fan-b")["status"]["part"] == "OR"


def test_the_detail_of_an_unsupported_machine_carries_the_reasons():
    detail = make_fleet().state("comp-d")
    assert detail["unsupported"] is True and detail["issues"][0]["message"] == "different bearing"


def test_an_unknown_machine_is_a_key_error():
    with pytest.raises(KeyError):
        make_fleet().state("nope")


def test_a_machine_id_used_twice_is_refused():
    fleet = make_fleet()
    with pytest.raises(ValueError, match="twice"):
        fleet.add_machine("pump-a", "Again", make_monitor())


@pytest.mark.parametrize("bad_id", ["", "has space", "a/b", "x" * 41, "../etc"])
def test_a_machine_id_that_is_not_url_safe_is_refused(bad_id):
    with pytest.raises(ValueError, match="Machine id"):
        Fleet().add_machine(bad_id, "Bad", make_monitor())


def write_fleet_file(tmp_path, machines):
    path = tmp_path / "fleet.json"
    path.write_text(json.dumps({"machines": machines}))
    return path


GOOD = {"id": "a", "name": "A", "config": "c.json", "healthy": ["h"], "replay": ["r"]}


def test_a_fleet_file_is_read(tmp_path):
    assert load_fleet_file(write_fleet_file(tmp_path, [GOOD]))[0]["id"] == "a"


def test_a_fleet_file_with_a_missing_field_names_it(tmp_path):
    with pytest.raises(ValueError, match="replay"):
        load_fleet_file(write_fleet_file(tmp_path, [{k: v for k, v in GOOD.items() if k != "replay"}]))


def test_a_fleet_file_with_no_machines_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no machines"):
        load_fleet_file(write_fleet_file(tmp_path, []))


def test_a_fleet_file_repeating_an_id_is_refused(tmp_path):
    with pytest.raises(ValueError, match="twice"):
        load_fleet_file(write_fleet_file(tmp_path, [GOOD, GOOD]))


@pytest.fixture
def address(tmp_path):
    (tmp_path / "fleet.html").write_text("<title>fleet</title>", encoding="utf-8")
    (tmp_path / "machine.html").write_text("<title>machine</title>", encoding="utf-8")
    server = make_fleet_server(make_fleet(), tmp_path / "fleet.html", tmp_path / "machine.html", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.read()


def test_the_overview_and_one_machine_are_served_as_json(address):
    assert len(json.loads(get(address + "/machines"))["machines"]) == 3
    assert json.loads(get(address + "/machines/fan-b/state"))["status"]["part"] == "OR"


def test_the_pages_are_served(address):
    assert b"fleet" in get(address + "/") and b"machine" in get(address + "/machine?id=fan-b")


@pytest.mark.parametrize("path", ["/machines/nope/state", "/machines/a%20b/state", "/machines/../state", "/other"])
def test_unknown_machines_and_routes_are_a_404(address, path):
    with pytest.raises(urllib.error.HTTPError) as caught:
        get(address + path)
    assert caught.value.code == 404


class StatusOnlyMonitor:
    """Has only what the overview needs. If the fleet asked for the full state this would fail."""

    mode = "replay"

    def status(self):
        return {
            "waiting": False,
            "finished": True,
            "level": 0,
            "part": None,
            "distance": 0.2,
            "rpm": 1797.0,
            "readings_total": 3,
            "last_update": 0.0,
        }


def test_the_overview_asks_each_monitor_only_for_its_status():
    fleet = Fleet()
    fleet.add_machine("a", "A", StatusOnlyMonitor())
    assert fleet.overview()["machines"][0]["state"] == "healthy"
