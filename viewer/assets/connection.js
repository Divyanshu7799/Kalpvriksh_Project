// The connection pill, and the loop that asks the monitor for its state.
import { $ } from "./dom.js";

const UNREACHABLE_AFTER_FAILURES = 2;

/** kind: "ok" | "stale" | "down" (colours the dot). */
export function setConnection(kind, text) {
  const pill = $("#conn");
  pill.className = `conn ${kind}`;
  pill.textContent = text;
}

/** Ask `url` every `everyMs`; call onData(json) on success and onUnreachable() after repeated failures. */
export function startPolling(url, onData, onUnreachable, everyMs = 1000) {
  let failures = 0;

  async function pollOnce() {
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      failures = 0;
      onData(data);
    } catch {
      failures += 1;
      if (failures >= UNREACHABLE_AFTER_FAILURES) onUnreachable();
    }
  }

  pollOnce();
  setInterval(pollOnce, everyMs);
}
