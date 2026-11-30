// A simple rolling-element bearing. The suspected part is coloured by the alert level; the rest turn grey.
import { $, el, svgEl } from "./dom.js";
import { css, LEVEL_COLORS } from "./labels.js";

const BALL_COUNT = 8;
const PARTS = [
  { key: "OR", label: "Outer ring" },
  { key: "IR", label: "Inner ring" },
  { key: "B", label: "Ball" },
];

/** How a part is drawn: green when all is well, otherwise suspect = alert colour, others = faded grey. */
function appearance(partKey, level, suspect) {
  if (level === 0 || !suspect) return { color: css("--ok"), opacity: 1 };
  if (partKey === suspect) return { color: css(LEVEL_COLORS[level]), opacity: 1 };
  return { color: css("--mute"), opacity: 0.55 };
}

function drawRings(svg, look) {
  const outer = look("OR");
  const inner = look("IR");
  svgEl("circle", { r: 50, style: `fill:none;stroke:${outer.color};stroke-width:9;opacity:${outer.opacity}` }, svg);
  svgEl(
    "circle",
    { r: 21, style: `fill:var(--surface-2);stroke:${inner.color};stroke-width:9;opacity:${inner.opacity}` },
    svg,
  );
  svgEl("circle", { r: 6, style: "fill:var(--surface);stroke:var(--mute);stroke-width:2" }, svg);
}

function drawBalls(svg, look) {
  const ball = look("B");
  for (let index = 0; index < BALL_COUNT; index += 1) {
    const angle = (index * 2 * Math.PI) / BALL_COUNT;
    svgEl(
      "circle",
      {
        cx: 35.5 * Math.cos(angle),
        cy: 35.5 * Math.sin(angle),
        r: 5.2,
        style: `fill:var(--surface);stroke:${ball.color};stroke-width:2.6;opacity:${ball.opacity}`,
      },
      svg,
    );
  }
}

function drawLegend(look) {
  const legend = $("#blegend");
  legend.replaceChildren();
  for (const part of PARTS) {
    const swatch = el("i");
    swatch.style.background = look(part.key).color;
    swatch.style.opacity = look(part.key).opacity;
    const item = el("span");
    item.append(swatch, part.label);
    legend.appendChild(item);
  }
}

/** level: 0-2; suspect: "OR" | "IR" | "B" | null. */
export function drawBearing(level, suspect) {
  const svg = $("#bear");
  svg.replaceChildren();
  const look = (partKey) => appearance(partKey, level, suspect);
  drawRings(svg, look);
  drawBalls(svg, look);
  drawLegend(look);
}
