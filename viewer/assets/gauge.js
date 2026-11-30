// The half-circle gauge: "distance from healthy". 0 = at the healthy median, 1 = edge of the healthy band.
import { $, clamp, svgEl } from "./dom.js";

const MAX_VALUE = 3;
const CENTER = 160;
const RADIUS = 120;
const BAND_WIDTH = 22;
const BANDS = [
  { from: 0, to: 1, color: "--ok" },
  { from: 1, to: 2, color: "--warn" },
  { from: 2, to: 3, color: "--bad" },
];

// A value becomes an angle: 0 points left (pi radians), MAX_VALUE points right (0 radians).
const angleOf = (value) => Math.PI * (1 - clamp(value, 0, MAX_VALUE) / MAX_VALUE);
const pointAt = (value, radius) => ({
  x: CENTER + radius * Math.cos(angleOf(value)),
  y: CENTER - radius * Math.sin(angleOf(value)),
});

function drawBand(svg, band) {
  const start = pointAt(band.from, RADIUS);
  const end = pointAt(band.to, RADIUS);
  svgEl(
    "path",
    {
      d: `M${start.x},${start.y} A${RADIUS},${RADIUS} 0 0 1 ${end.x},${end.y}`,
      style: `fill:none;stroke:var(${band.color});stroke-width:${BAND_WIDTH}`,
    },
    svg,
  );
}

function drawTickLabel(svg, value) {
  const point = pointAt(value, RADIUS + 22);
  const label = svgEl("text", { x: point.x, y: point.y + 4, "text-anchor": "middle", class: "val" }, svg);
  label.textContent = value === MAX_VALUE ? `${value}+` : String(value);
}

/** Draw the dial once. The needle is moved later with setNeedle(). */
export function buildGauge() {
  const svg = $("#g");
  svg.replaceChildren();
  BANDS.forEach((band) => drawBand(svg, band));
  [0, 1, 2, 3].forEach((value) => drawTickLabel(svg, value));
  svgEl("line", { id: "needle", x1: CENTER, y1: CENTER, x2: CENTER - 100, y2: CENTER, class: "needle" }, svg);
  svgEl("circle", { cx: CENTER, cy: CENTER, r: 9, class: "hub" }, svg);
}

/** The needle is drawn pointing left and rotated clockwise, so the CSS transition animates it. */
export function setNeedle(value) {
  $("#needle").style.transform = `rotate(${(clamp(value, 0, MAX_VALUE) / MAX_VALUE) * 180}deg)`;
}
