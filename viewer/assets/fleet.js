// The fleet overview page: one card per machine, worst first (the server already sorts them).
import { setConnection, startPolling } from "./connection.js";
import { $, clear, clamp, el, oneDecimal } from "./dom.js";
import { PART_NAMES } from "./labels.js";

const STATE_LABELS = {
  alert: "Alert",
  watch: "Watch",
  no_data: "No data",
  unsupported: "Not supported",
  starting: "Starting",
  healthy: "Healthy",
};
const GAUGE_MAX = 3;

function showCounts(counts) {
  const box = $("#counts");
  clear(box);
  for (const [state, label] of Object.entries(STATE_LABELS)) {
    if (!counts[state]) continue;
    const tile = el("div", "", `count ${state}`);
    tile.append(el("b", counts[state]), el("span", label));
    box.appendChild(tile);
  }
}

/** The strip under the status word: a marker on the same green/amber/red scale as the gauge. */
function distanceMeter(machine) {
  const meter = el("div", "", "meter");
  const marker = el("i");
  marker.style.left = `${(clamp(machine.distance, 0, GAUGE_MAX) / GAUGE_MAX) * 100}%`;
  meter.appendChild(marker);
  return meter;
}

function detailLine(machine) {
  const suspect = machine.level > 0 && machine.part;
  const left = suspect
    ? `Suspect: ${PART_NAMES[machine.part]}`
    : `Distance from healthy ${oneDecimal(machine.distance)}`;
  const line = el("div", "", "line");
  line.append(el("span", left), el("span", `${Math.round(machine.rpm)} rpm`));
  return line;
}

function machineCard(machine) {
  const card = el("a", "", `card ${machine.state}`);
  card.href = `/machine?id=${encodeURIComponent(machine.id)}`;
  card.append(el("div", machine.name, "name"), el("div", machine.id, "id"), el("div", machine.state_label, "st"));
  if (machine.distance !== null && machine.state !== "no_data") {
    card.append(distanceMeter(machine), detailLine(machine));
  }
  if (machine.message) card.appendChild(el("div", machine.message, "msg"));
  return card;
}

function render(overview) {
  setConnection("ok", `Receiving · ${overview.machines.length} machines`);
  $("#mode").hidden = !overview.machines.some((machine) => machine.mode === "replay");
  showCounts(overview.counts);
  const grid = $("#grid");
  clear(grid);
  overview.machines.forEach((machine) => grid.appendChild(machineCard(machine)));
}

startPolling("/machines", render, () =>
  setConnection("down", "Monitor not reachable — is run_fleet_monitor.py still running?"),
);
