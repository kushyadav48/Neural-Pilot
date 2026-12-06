/* The rail's run list, fed by the server's run summaries. */

import { api } from "./api.js";
import { $, esc } from "./dom.js";
import { relativeTime, scoreValue, titleCase } from "./format.js";
import { state } from "./state.js";

let onSelect = null;

export function initHistory({ onSelect: handler }) {
  onSelect = handler;
  $("#run-list")?.addEventListener("click", (event) => {
    const item = event.target.closest("[data-run-id]");
    if (item && onSelect) onSelect(item.dataset.runId);
  });
}

export async function refreshRuns() {
  try {
    const data = await api.listRuns();
    state.runs = data.runs || [];
  } catch {
    /* keep the last list; the status poll reports server failures */
  }
  renderRuns();
}

export function renderRuns() {
  const list = $("#run-list");
  const count = $("#run-count");
  if (!list) return;
  if (count) count.textContent = String(state.runs.length);

  if (!state.runs.length) {
    list.innerHTML =
      '<li class="run-item-empty">No runs yet. Upload a dataset to start one.</li>';
    return;
  }

  list.innerHTML = state.runs
    .map((run) => {
      const active = run.run_id === state.runId;
      const status = String(run.status || "unknown");
      const score =
        run.composite_score === null || run.composite_score === undefined
          ? ""
          : scoreValue(run.composite_score);
      return `
        <li>
          <button class="run-item" type="button" data-run-id="${esc(run.run_id)}"${active ? ' aria-current="true"' : ""}>
            <span class="run-item-top">
              <span class="run-dot run-dot-${esc(status)}" aria-hidden="true"></span>
              <span class="run-item-name">${esc(run.dataset_name || "dataset")}</span>
            </span>
            <span class="run-item-meta">
              <span>${esc(statusLabel(status))}</span>
              ${score ? `<span>·</span><span>${esc(score)}</span>` : ""}
              <span>·</span><span>${esc(relativeTime(run.created_at) || "just now")}</span>
            </span>
          </button>
        </li>`;
    })
    .join("");
}

function statusLabel(status) {
  if (status === "awaiting_clarification") return "waiting";
  if (status === "finalized") return "finalized";
  if (status === "failed") return "failed";
  if (status === "running") return "running";
  return titleCase(status);
}
