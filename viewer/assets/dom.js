// Small helpers for building page elements. Nothing here knows about bearings.
const SVG_NS = "http://www.w3.org/2000/svg";

export const $ = (selector) => document.querySelector(selector);
export const oneDecimal = (value) => Number(value).toFixed(1);
export const twoDecimals = (value) => Number(value).toFixed(2);
export const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

/** Create an SVG element with attributes and (optionally) attach it to a parent. */
export function svgEl(tag, attributes, parent) {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes)) {
    element.setAttribute(name, value);
  }
  if (parent) parent.appendChild(element);
  return element;
}

/** Create an HTML element with text (never HTML) and an optional class. */
export function el(tag, text = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

export function clear(node) {
  node.replaceChildren();
}
