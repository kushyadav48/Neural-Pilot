/* Console entry point: configuration, shell, dataset form and history. */

import { api } from "./api.js";
import { $, toast } from "./dom.js";
import { initDataset } from "./datasets.js";
import { formatInt } from "./format.js";
import { initHistory, refreshRuns } from "./history.js";
import { initRunControls, openRun, resetToNewRun } from "./runs.js";
import { initShell, showScreen } from "./shell.js";
import { state } from "./state.js";
import { initTheme } from "./theme.js";

initTheme();

async function loadConfig() {
  try {
    state.config = await api.config();
  } catch (error) {
    toast(`The server configuration could not be read: ${error.message}`, "error");
    return;
  }
  const config = state.config;
  const model = config.model || "Neural Pilot";
  const chip = $("#model-chip");
  const name = $("#model-name");
  if (chip) chip.textContent = model;
  if (name) name.textContent = model;

  const budget = $("#budget");
  if (budget && config.budget) {
    budget.min = String(config.budget.min_s / 60);
    budget.max = String(config.budget.max_s / 60);
    budget.step = String(config.budget.step_s / 60);
    budget.value = String(Math.round(config.budget.default_s / 60));
  }

  const iterations = $("#iterations");
  if (iterations && config.iterations) {
    iterations.min = String(config.iterations.min);
    iterations.max = String(config.iterations.max);
    iterations.value = String(config.iterations.default);
  }

  const limit = $("#dataset-limit");
  if (limit && config.limits) {
    limit.textContent = `CSV · up to ${formatInt(config.limits.max_rows)} rows · ${formatInt(config.limits.max_cols)} columns`;
  }
}

async function boot() {
  initShell({ onNewRun: () => resetToNewRun() });
  initDataset();
  initRunControls();
  initHistory({ onSelect: (runId) => openRun(runId) });
  showScreen("new");

  await loadConfig();
  await refreshRuns();

  const target = new URLSearchParams(window.location.search).get("run");
  if (target) openRun(target);
}

boot();
