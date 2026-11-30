"""Watch many machines at once: one monitor per machine, and one overview that puts the ones needing attention first.

Each machine keeps its own configuration, baseline, alert state and history. A machine the model was not trained for
is listed as 'Not supported' instead of being judged, and a machine that stops sending data is listed as 'No data'
instead of looking healthy.
"""

import json
import re
import time

from machineguard.alerts import LEVEL_NAMES

STALE_SECONDS = 5.0  # no new reading for this long counts as 'no data' (a silent sensor must not look healthy)
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,40}$")
STATE_LABELS = {
    "alert": "Alert",
    "watch": "Watch",
    "no_data": "No data",
    "unsupported": "Not supported",
    "starting": "Starting",
    "healthy": "Healthy",
}
ORDER = list(STATE_LABELS)  # worst first: the overview is sorted in this order
REQUIRED_FIELDS = ("id", "name", "config", "healthy", "replay")


class Fleet:
    def __init__(self, clock=time.time):
        self._clock = clock
        self._machines = {}

    def add_machine(self, machine_id, name, monitor):
        self._register(machine_id, {"name": name, "monitor": monitor, "issues": [], "added_at": self._clock()})

    def add_unsupported(self, machine_id, name, issues):
        """List a machine the model cannot judge. issues: ConfigIssue objects that explain why."""
        listed = [{"level": issue.level, "message": issue.message} for issue in issues]
        self._register(machine_id, {"name": name, "monitor": None, "issues": listed, "added_at": self._clock()})

    def overview(self):
        """All machines, worst first, with a count per state."""
        machines = sorted((self._summarise(key, entry) for key, entry in self._machines.items()), key=_priority)
        counts = {state: sum(1 for machine in machines if machine["state"] == state) for state in ORDER}
        return {"machines": machines, "counts": counts, "server_time": self._clock()}

    def state(self, machine_id):
        """The full picture of one machine (what the detail page shows). Raises KeyError for an unknown machine."""
        entry = self._machines[machine_id]
        if entry["monitor"] is None:
            return {"unsupported": True, "meta": {"machine": entry["name"], "mode": "none"}, "issues": entry["issues"]}
        return entry["monitor"].state()

    def _register(self, machine_id, entry):
        if not ID_PATTERN.match(machine_id):
            raise ValueError(f"Machine id {machine_id!r} must be 1-40 letters, digits, '-' or '_'.")
        if machine_id in self._machines:
            raise ValueError(f"Machine id {machine_id!r} is used twice.")
        self._machines[machine_id] = entry

    def _summarise(self, machine_id, entry):
        row = {
            "id": machine_id,
            "name": entry["name"],
            "level": None,
            "part": None,
            "distance": None,
            "rpm": None,
            "age_s": None,
            "readings_total": 0,
            "mode": "none",
            "message": None,
        }
        if entry["monitor"] is None:
            row.update(state="unsupported", message=entry["issues"][0]["message"] if entry["issues"] else None)
        else:
            self._summarise_monitor(row, entry)
        row["state_label"] = STATE_LABELS[row["state"]]
        return row

    def _summarise_monitor(self, row, entry):
        state = entry["monitor"].state()
        status = state["status"]
        row["mode"] = state["meta"]["mode"]
        if status["waiting"]:
            silent_for = self._clock() - entry["added_at"]
            silent = not status["finished"] and silent_for <= STALE_SECONDS
            row.update(state="starting" if silent else "no_data", message=None if silent else "No readings received.")
            return
        age = self._clock() - status["last_update"]
        row.update(
            level=status["level"],
            part=status["part"],
            distance=status["distance"],
            rpm=status["rpm"],
            age_s=round(age, 1),
            readings_total=status["readings_total"],
        )
        if not status["finished"] and age > STALE_SECONDS:
            row.update(state="no_data", message=f"No new readings for {round(age)} s. Check the sensor.")
        else:
            row["state"] = LEVEL_NAMES[status["level"]].lower()


def _priority(machine):
    return (ORDER.index(machine["state"]), -(machine["distance"] or 0), machine["name"])


def load_fleet_file(path):
    """Read the list of machines (JSON). Each has id, name, config, healthy (recordings) and replay (recordings)."""
    try:
        machines = json.loads(path.read_text(encoding="utf-8"))["machines"]
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    except (KeyError, TypeError) as error:
        raise ValueError(f"{path} must contain a 'machines' list.") from error
    if not machines:
        raise ValueError(f"{path} lists no machines.")
    seen = set()
    for machine in machines:
        missing = [field for field in REQUIRED_FIELDS if field not in machine]
        if missing:
            raise ValueError(f"A machine in {path} is missing {missing}.")
        if machine["id"] in seen:
            raise ValueError(f"Machine id {machine['id']!r} is used twice in {path}.")
        seen.add(machine["id"])
    return machines
