// Configuration problems the monitor found, shown as boxes at the top of the page.
import { $, clear, el } from "./dom.js";

export function showIssues(issues) {
  const box = $("#issues");
  clear(box);
  for (const issue of issues) {
    const row = el("div", "", `issue ${issue.level}`);
    row.append(el("b", issue.level === "error" ? "Error" : "Check"), issue.message);
    box.appendChild(row);
  }
}
