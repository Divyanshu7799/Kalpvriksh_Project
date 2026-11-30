// The single-machine page. It does no analysis: it draws what the monitor's /state (or /machines/<id>/state) says.
import { drawBearing } from "./bearing.js";
import { setConnection, startPolling } from "./connection.js";
import { $, clear, el, oneDecimal } from "./dom.js";
import { drawSignalBars, drawSpectrum, drawStatusLog } from "./evidence.js";
import { buildGauge, setNeedle } from "./gauge.js";
import { showIssues } from "./issues.js";
import { ACTIONS, LEVEL_NAMES, LEVEL_SENTENCES, LEVEL_TEXT_COLORS, PART_NAMES } from "./labels.js";
import { drawTrend } from "./trend.js";

const STALE_AFTER_SECONDS = 5; // no new reading for this long: do not show the last verdict as current
const machineId = new URLSearchParams(location.search).get("id");
const STATE_URL = machineId ? `/machines/${encodeURIComponent(machineId)}/state` : "/state";

// ---- What to show for each situation ----

function showHeader(meta) {
  $("#machine").textContent = meta.machine;
  const badge = $("#mode");
  badge.hidden = meta.mode === "none";
  badge.textContent = meta.mode === "replay" ? "REPLAY OF RECORDED DATA" : "LIVE";
}

/** Put the big status word and sentence under the gauge. `color` is a CSS variable name. */
function setVerdict(word, color, sentence) {
  $("#state").textContent = word;
  $("#state").style.color = `var(${color})`;
  $("#sent").textContent = sentence;
}

function showUnsupported() {
  $("#gcard").classList.add("dim");
  setNeedle(0);
  setVerdict(
    "Not supported",
    "--mute",
    "This model was not trained for this machine, so it gives no verdict. The reasons are listed above.",
  );
  setConnection("down", "Not judged");
}

function showWaiting(status) {
  $("#gcard").classList.add("dim");
  setNeedle(0);
  const sentence = status.finished
    ? "The stream ended before one full window arrived."
    : "The first reading appears once one window of samples has arrived.";
  setVerdict("Waiting for data", "--mute", sentence);
  setConnection("stale", "Connected · no readings yet");
}

function showConnection(status, ageSeconds, isStale) {
  if (status.finished) return setConnection("stale", "Stream finished · showing the last reading");
  if (isStale) return setConnection("stale", `No new readings for ${Math.round(ageSeconds)} s — check the sensor`);
  setConnection("ok", `Receiving · last reading ${oneDecimal(Math.max(ageSeconds, 0))} s ago`);
}

function showGauge(status, isStale) {
  $("#gcard").classList.toggle("dim", isStale);
  setNeedle(status.distance);
  $("#gv").textContent = `Distance from healthy: ${oneDecimal(status.distance)}  (1.0 = edge of the healthy band)`;
  if (isStale) {
    setVerdict("No recent data", "--mute", "Showing the last reading received. Do not rely on it.");
  } else {
    setVerdict(LEVEL_NAMES[status.level], LEVEL_TEXT_COLORS[status.level], LEVEL_SENTENCES[status.level]);
  }
}

function showSuspectedPart(status) {
  $("#part").textContent = status.part ? PART_NAMES[status.part] : "None";
  $("#agree").textContent = `${status.flagged_in_view} of ${status.readings_in_view}`;
  const actions = $("#todo");
  clear(actions);
  ACTIONS[status.level].forEach((text) => actions.appendChild(el("li", text)));
  drawBearing(status.level, status.part);
}

function showShaftSpeed(state) {
  const { status, baseline, meta } = state;
  $("#rpm").replaceChildren(`${Math.round(status.rpm)}`, el("small", "rpm"));
  const pill = $("#rpmpill");
  if (status.rpm_within_tolerance) {
    pill.className = "pill ok";
    pill.textContent = `Within ${meta.rpm_tolerance_percent}% of the baseline speed`;
  } else {
    pill.className = "pill bad";
    pill.textContent = `${oneDecimal(status.rpm_deviation_percent)}% from the baseline speed`;
  }
  $("#rpmnote").textContent =
    `The healthy baseline was recorded at about ${Math.round(baseline.rpm)} rpm. A different speed or load can ` +
    "move the healthy range, so the gauge may not fit. Separately, the model's inner- and outer-ring labels are " +
    "reliable only with a shaft speed within about 1% of the true value (about 70 to 90% right at 3% off), " +
    "so the rpm must be measured, not assumed.";
}

function showReadings(state) {
  const { status, server_time: serverTime } = state;
  const age = serverTime - status.last_update;
  const isStale = !status.finished && age > STALE_AFTER_SECONDS;
  showConnection(status, age, isStale);
  showGauge(status, isStale);
  showSuspectedPart(status);
  showShaftSpeed(state);
  drawTrend(state);
  drawSpectrum(state);
  drawSignalBars(state);
  drawStatusLog(state);
}

// ---- Start ----

function render(state) {
  document.querySelectorAll(".live-only").forEach((card) => {
    card.hidden = Boolean(state.unsupported);
  });
  showHeader(state.meta);
  showIssues(state.issues);
  if (state.unsupported) return showUnsupported();
  if (state.status.waiting) return showWaiting(state.status);
  return showReadings(state);
}

function onUnreachable() {
  setConnection("down", "Monitor not reachable — is the monitor script still running?");
  $("#gcard").classList.add("dim");
}

if (machineId) $("#back").hidden = false;
buildGauge();
setNeedle(0);
startPolling(STATE_URL, render, onUnreachable);
