// The "Engineer details" panel: the spectrum, the three signals against the healthy band, and the status log.
import { $, el, oneDecimal, svgEl, twoDecimals } from "./dom.js";
import { LEVEL_NAMES, PART_NAMES, SIGNAL_NAMES } from "./labels.js";

const SPECTRUM = { width: 640, height: 250, left: 44, right: 14, top: 12, bottom: 36 };
const FREQUENCY_TICKS = [0, 100, 200, 300, 400];

// ---- Spectrum: bursts per second in the latest window, against the healthy baseline ----

function makeSpectrumScales(state) {
  const { width, height, left, right, top, bottom } = SPECTRUM;
  const maxFrequency = state.frequencies[state.frequencies.length - 1];
  const highest = Math.max(6, ...state.latest_spectrum, ...state.baseline_spectrum) * 1.12;
  return {
    highest,
    maxFrequency,
    x: (frequency) => left + (frequency / maxFrequency) * (width - left - right),
    y: (value) => height - bottom - (value / highest) * (height - bottom - top),
  };
}

function drawGrid(svg, scales) {
  const { width, height, left, right, bottom } = SPECTRUM;
  for (let step = 0; step <= 4; step += 1) {
    const value = (scales.highest * step) / 4;
    svgEl(
      "line",
      { x1: left, x2: width - right, y1: scales.y(value), y2: scales.y(value), style: "stroke:var(--line)" },
      svg,
    );
    const label = svgEl("text", { x: left - 6, y: scales.y(value) + 4, "text-anchor": "end", class: "axis" }, svg);
    label.textContent = oneDecimal(value);
  }
  for (const frequency of FREQUENCY_TICKS.filter((f) => f <= scales.maxFrequency)) {
    const label = svgEl(
      "text",
      { x: scales.x(frequency), y: height - bottom + 16, "text-anchor": "middle", class: "axis" },
      svg,
    );
    label.textContent = `${frequency} Hz`;
  }
}

function drawArea(svg, scales, frequencies, values, fill, stroke) {
  let path = `M${scales.x(frequencies[0])},${scales.y(0)}`;
  values.forEach((value, index) => {
    path += ` L${scales.x(frequencies[index])},${scales.y(value)}`;
  });
  path += ` L${scales.x(frequencies[values.length - 1])},${scales.y(0)}Z`;
  svgEl("path", { d: path, style: `fill:${fill};stroke:${stroke};stroke-width:1.5` }, svg);
}

function drawDefectLine(svg, scales, frequency, label, side) {
  const { height, top, bottom } = SPECTRUM;
  const style = "stroke:var(--bad);stroke-width:1.4;stroke-dasharray:4 3";
  svgEl("line", { x1: scales.x(frequency), x2: scales.x(frequency), y1: top, y2: height - bottom, style }, svg);
  const text = svgEl(
    "text",
    {
      x: scales.x(frequency) + side * 5,
      y: top + 10,
      "text-anchor": side < 0 ? "end" : "start",
      class: "axis",
      style: "fill:var(--bad-t)",
    },
    svg,
  );
  text.textContent = label;
}

export function drawSpectrum(state) {
  const svg = $("#spec");
  svg.replaceChildren();
  if (!state.latest_spectrum) return;

  const scales = makeSpectrumScales(state);
  drawGrid(svg, scales);
  drawArea(svg, scales, state.frequencies, state.baseline_spectrum, "var(--surface-2)", "var(--mute)");
  drawArea(
    svg,
    scales,
    state.frequencies,
    state.latest_spectrum,
    "color-mix(in srgb,var(--accent) 28%,transparent)",
    "var(--accent)",
  );
  drawDefectLine(svg, scales, state.status.bpfo_hz, "BPFO outer ring", -1);
  drawDefectLine(svg, scales, state.status.bpfi_hz, "BPFI inner ring", 1);
  $("#speccap").textContent =
    "Peaks at the dashed lines mean the vibration bursts at that part's rate. Grey is the healthy baseline. " +
    `The lines move with the shaft speed (${Math.round(state.status.rpm)} rpm now).`;
}

// ---- Signals against the healthy band ----

function bandPosition(value, maxValue) {
  return Math.min(100, (value / maxValue) * 100);
}

function signalRow(name, value, band) {
  const maxValue = Math.max(band.high * 1.25, value * 1.08, 1e-9);
  const isAbove = value > band.high;
  const where = isAbove ? "Above" : value < band.low ? "Below" : "Within";

  const row = el("div", "", "ind");
  const title = el("div", "", "t");
  title.append(
    el("span", SIGNAL_NAMES[name] || name),
    el("span", value >= 100 ? value.toFixed(0) : twoDecimals(value), "val"),
  );

  const track = el("div", "", "track");
  const healthy = el("i");
  healthy.style.left = `${bandPosition(band.low, maxValue)}%`;
  healthy.style.width = `${bandPosition(band.high, maxValue) - bandPosition(band.low, maxValue)}%`;
  const marker = el("b", "", isAbove ? "hi" : "");
  marker.style.left = `${bandPosition(value, maxValue)}%`;
  track.append(healthy, marker);

  const caption = `${where} healthy band (${twoDecimals(band.low)} to ${twoDecimals(band.high)})`;
  row.append(title, track, el("div", caption, "sub2"));
  return row;
}

export function drawSignalBars(state) {
  const box = $("#inds");
  box.replaceChildren();
  const latest = state.readings[state.readings.length - 1];
  if (!latest) return;
  for (const name of state.meta.features) {
    box.appendChild(signalRow(name, latest.features[name], state.baseline.normal_range[name]));
  }
}

// ---- Status log ----

function describeChange(event) {
  const to = LEVEL_NAMES[event.to];
  if (event.from === null) return `Start: ${to}`;
  const direction = event.to > event.from ? "Worse" : "Better";
  return `${direction}: ${LEVEL_NAMES[event.from]} → ${to}`;
}

export function drawStatusLog(state) {
  const body = $("#ev");
  body.replaceChildren();
  for (const event of [...state.events].reverse()) {
    const row = el("tr");
    const cells = [
      `${oneDecimal(event.t)} s`,
      event.source || "–",
      describeChange(event),
      PART_NAMES[event.prediction] || event.prediction,
    ];
    cells.forEach((text) => row.appendChild(el("td", text)));
    body.appendChild(row);
  }
}
