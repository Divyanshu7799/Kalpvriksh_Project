// "Distance from healthy" over the last readings, drawn over the same three colour zones as the gauge.
import { $, svgEl } from "./dom.js";
import { css, LEVEL_COLORS } from "./labels.js";

const HEIGHT = 200;
const MARGIN = { left: 44, right: 10, top: 10, bottom: 22 };
const MAX_READINGS = 150;
const ZONES = [
  { from: 0, to: 1, color: "--ok" },
  { from: 1, to: 2, color: "--warn" },
  { from: 2, to: Infinity, color: "--bad" },
];

function chartWidth() {
  return window.innerWidth < 620 ? 520 : 1000; // a narrower drawing on phones keeps the text readable
}

function makeScales(readings, width) {
  const highest = Math.max(3, ...readings.map((reading) => reading.distance)) * 1.08;
  const plotWidth = width - MARGIN.left - MARGIN.right;
  const plotHeight = HEIGHT - MARGIN.top - MARGIN.bottom;
  return {
    top: highest,
    x: (index) => MARGIN.left + (index / Math.max(readings.length - 1, 1)) * plotWidth,
    y: (value) => HEIGHT - MARGIN.bottom - (value / highest) * plotHeight,
  };
}

function drawZones(svg, scales, width) {
  for (const zone of ZONES) {
    const top = scales.y(Math.min(zone.to, scales.top));
    const bottom = scales.y(zone.from);
    svgEl(
      "rect",
      {
        x: MARGIN.left,
        y: top,
        width: width - MARGIN.left - MARGIN.right,
        height: Math.max(0, bottom - top),
        style: `fill:${css(zone.color)};opacity:.14`,
      },
      svg,
    );
  }
}

function drawAxisLabels(svg, scales, readings, width) {
  for (const value of [0, 1, 2, 3].filter((v) => v <= scales.top)) {
    const label = svgEl(
      "text",
      { x: MARGIN.left - 6, y: scales.y(value) + 4, "text-anchor": "end", class: "axis" },
      svg,
    );
    label.textContent = value;
  }
  const first = svgEl("text", { x: MARGIN.left, y: HEIGHT - 4, class: "axis" }, svg);
  first.textContent = `${readings[0].t.toFixed(1)} s`;
  const last = svgEl("text", { x: width - MARGIN.right, y: HEIGHT - 4, "text-anchor": "end", class: "axis" }, svg);
  last.textContent = `${readings[readings.length - 1].t.toFixed(1)} s`;
}

function drawLine(svg, scales, readings) {
  const path = readings
    .map((reading, index) => `${index ? "L" : "M"}${scales.x(index)},${scales.y(reading.distance)}`)
    .join("");
  svgEl("path", { d: path, style: "fill:none;stroke:var(--ink);stroke-width:2" }, svg);
}

/** A dot wherever the status got worse or changed to Watch/Alert. */
function drawStatusChanges(svg, scales, readings) {
  let previousLevel = -1;
  readings.forEach((reading, index) => {
    if (reading.level !== previousLevel && reading.level > 0) {
      svgEl(
        "circle",
        {
          cx: scales.x(index),
          cy: scales.y(reading.distance),
          r: 5,
          style: `fill:${css(LEVEL_COLORS[reading.level])};stroke:var(--surface);stroke-width:2`,
        },
        svg,
      );
    }
    previousLevel = reading.level;
  });
}

export function drawTrend(state) {
  const svg = $("#trend");
  svg.replaceChildren();
  const readings = state.readings.slice(-MAX_READINGS);
  if (readings.length === 0) return;

  const width = chartWidth();
  svg.setAttribute("viewBox", `0 0 ${width} ${HEIGHT}`);
  const scales = makeScales(readings, width);
  drawZones(svg, scales, width);
  drawAxisLabels(svg, scales, readings, width);
  drawLine(svg, scales, readings);
  drawStatusChanges(svg, scales, readings);
}
