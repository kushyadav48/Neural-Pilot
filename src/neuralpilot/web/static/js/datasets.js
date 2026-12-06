/* Dataset upload and the dataset-information panel. */

import { api } from "./api.js";
import { $, esc, show } from "./dom.js";
import {
  formatBytes,
  formatInt,
  formatPercent,
  relativeTime,
  titleCase,
} from "./format.js";
import { state } from "./state.js";

const MAX_BYTES = 256 * 1024 * 1024;
let nodes = null;
let uploading = false;

export function initDataset() {
  const dropzone = $("#dropzone");
  const input = $("#dataset-input");
  if (!dropzone || !input) return;

  nodes = {
    dropzone,
    input,
    idle: $("#dropzone-idle"),
    busy: $("#dropzone-busy"),
    error: $("#dataset-error"),
    panel: $("#dataset-panel"),
  };

  const pick = () => {
    if (!uploading) input.click();
  };

  dropzone.addEventListener("click", pick);
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      pick();
    }
  });
  $("#dataset-replace")?.addEventListener("click", pick);

  const dragover = (event) => {
    event.preventDefault();
    if (!uploading) dropzone.classList.add("is-dragover");
  };
  dropzone.addEventListener("dragover", dragover);
  dropzone.addEventListener("dragenter", dragover);
  dropzone.addEventListener("dragleave", () =>
    dropzone.classList.remove("is-dragover"),
  );
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("is-dragover");
    const file = event.dataTransfer?.files?.[0];
    if (file) upload(file);
  });
  input.addEventListener("change", () => {
    const file = input.files?.[0];
    input.value = "";
    if (file) upload(file);
  });

  renderDataset(null);
}

async function upload(file) {
  hideError();
  if (!/\.csv$/i.test(file.name)) {
    showError("Only .csv files are accepted.");
    return;
  }
  if (file.size === 0) {
    showError("The selected file is empty.");
    return;
  }
  if (file.size > MAX_BYTES) {
    showError("The file is larger than the 256 MB limit.");
    return;
  }

  setBusy(true);
  try {
    const record = await api.uploadDataset(file);
    state.dataset = record;
    renderDataset(record);
    document.dispatchEvent(new CustomEvent("np:dataset-changed"));
  } catch (error) {
    state.dataset = null;
    renderDataset(null);
    showError(error.message);
    document.dispatchEvent(new CustomEvent("np:dataset-changed"));
  } finally {
    setBusy(false);
  }
}

function setBusy(busy) {
  uploading = busy;
  if (!nodes) return;
  nodes.dropzone.classList.toggle("is-busy", busy);
  show(nodes.idle, !busy);
  show(nodes.busy, busy);
}

function showError(message) {
  if (!nodes) return;
  nodes.error.textContent = message;
  show(nodes.error, true);
}

function hideError() {
  if (nodes) show(nodes.error, false);
}

function renderDataset(record) {
  if (!nodes) return;
  show(nodes.dropzone, !record);
  show(nodes.panel, Boolean(record));
  if (!record) return;

  const summary = record.summary || {};
  $("#dataset-name").textContent = record.name || "dataset.csv";
  $("#dataset-size").textContent = `${formatBytes(record.size_bytes)} · validated ${relativeTime(record.uploaded_at) || "just now"}`;

  const chips = [
    `<span class="chip"><span class="mono">${formatInt(summary.n_rows)}</span> rows</span>`,
    `<span class="chip"><span class="mono">${formatInt(summary.n_cols)}</span> columns</span>`,
    `<span class="chip"><span class="mono">${formatPercent(summary.missing_pct)}</span> missing</span>`,
    `<span class="chip"><span class="mono">${formatPercent(summary.categorical_ratio * 100)}</span> categorical</span>`,
  ];
  if (summary.duplicate_rows) {
    chips.push(
      `<span class="chip"><span class="mono">${formatInt(summary.duplicate_rows)}</span> duplicate rows</span>`,
    );
  }
  $("#dataset-chips").innerHTML = chips.join("");

  const suggestions = record.target_suggestions || [];
  const target = suggestions[0];
  $("#target-suggestion").innerHTML = target
    ? `Suggested target: <strong>${esc(target.column)}</strong> <span class="hint">${Math.round(Number(target.score || 0) * 100)}% match${target.problem_type_hint ? ` · ${esc(titleCase(target.problem_type_hint))}` : ""} · ${formatInt(target.cardinality)} values</span>`
    : `<span class="hint">No obvious target column was detected; describe the outcome in the objective.</span>`;

  const warnings = record.warnings || [];
  const warningBox = $("#dataset-warnings");
  if (warnings.length) {
    warningBox.innerHTML = `<ul>${warnings.map((item) => `<li>${esc(item)}</li>`).join("")}</ul>`;
    show(warningBox, true);
  } else {
    show(warningBox, false);
  }

  const columns = record.columns || [];
  $("#column-count").textContent = `${formatInt(columns.length)} columns · ${esc(summary.encoding || "utf-8")}`;
  $("#columns-body").innerHTML = columns
    .map(
      (column) => `
      <tr>
        <td class="mono">${esc(column.name)}</td>
        <td><span class="pill pill-neutral">${esc(column.role || column.kind || "feature")}</span></td>
        <td class="mono">${esc(column.dtype)}</td>
        <td class="num mono">${formatInt(column.n_unique)}</td>
        <td class="num mono">${formatPercent(column.missing_pct)}</td>
      </tr>`,
    )
    .join("");
}
