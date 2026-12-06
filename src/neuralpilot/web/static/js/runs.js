/* Run lifecycle in the browser: create, poll, clarify, cancel, retry. */

import { api } from "./api.js";
import { $, $$, show, toast } from "./dom.js";
import { clamp } from "./format.js";
import { refreshRuns } from "./history.js";
import { hideReport, initReportControls, renderReport } from "./report.js";
import { renderRunView, resetRunView } from "./renderers.js";
import { setCrumbs, showScreen } from "./shell.js";
import { state } from "./state.js";

let polling = false;

export function initRunControls() {
  const form = $("#new-run-form");
  form?.addEventListener("submit", startRun);
  $("#goal-input")?.addEventListener("input", updateFormState);

  $$("[data-step]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = $(`#${button.dataset.step}`);
      if (!input) return;
      const min = Number(input.min || 0);
      const max = Number(input.max || 100);
      const step = Number(input.step || 1);
      input.value = String(
        clamp((Number(input.value) || min) + Number(button.dataset.delta), min, max),
      );
      input.dispatchEvent(new Event("change"));
    });
  });

  for (const id of ["budget", "iterations"]) {
    const input = $(`#${id}`);
    input?.addEventListener("blur", () => {
      if (input.min && input.max) {
        input.value = String(
          clamp(Number(input.value), Number(input.min), Number(input.max)),
        );
      }
    });
  }

  $("#cancel-run")?.addEventListener("click", cancelRun);
  $("#retry-run")?.addEventListener("click", retryRun);
  $("#clarification-form")?.addEventListener("submit", submitClarification);

  document.addEventListener("np:dataset-changed", updateFormState);
  document.addEventListener("visibilitychange", () => {
    if (
      !document.hidden &&
      state.runId &&
      state.pollTimer === null &&
      state.lastStatus !== "finalized" &&
      state.lastStatus !== "failed"
    ) {
      void pollRun();
    }
  });

  initReportControls();
  updateFormState();
  updateGoalCount();
}

export function updateFormState() {
  const goal = $("#goal-input")?.value.trim() || "";
  const ready = Boolean(state.dataset) && goal.length >= 3;
  const button = $("#start-run");
  if (button) button.disabled = !ready || button.dataset.busy === "true";

  const hint = $("#form-hint");
  if (!hint) return;
  if (!state.dataset) {
    hint.textContent = "Upload and validate a dataset first.";
  } else if (goal.length < 3) {
    hint.textContent = "Describe the prediction objective to start the run.";
  } else {
    hint.textContent = "Ready — the run executes in the background and reports here.";
  }
}

function updateGoalCount() {
  const goal = $("#goal-input");
  const counter = $("#goal-count");
  if (goal && counter) counter.textContent = `${goal.value.length} / 2000`;
  updateFormState();
}

async function startRun(event) {
  event.preventDefault();
  const errorBox = $("#form-error");
  show(errorBox, false);

  if (!state.dataset) {
    showFormError("Upload and validate a dataset first.");
    return;
  }
  const goal = $("#goal-input").value.trim();
  if (goal.length < 3) {
    showFormError("Describe the prediction objective first.");
    return;
  }

  const config = state.config || {};
  const budgetLimits = config.budget || { min_s: 900, max_s: 7200 };
  const iterationLimits = config.iterations || { min: 2, max: 10 };
  const minutes = clamp(
    Number($("#budget").value) || budgetLimits.default_s / 60,
    budgetLimits.min_s / 60,
    budgetLimits.max_s / 60,
  );
  const iterations = clamp(
    Number($("#iterations").value) || iterationLimits.default,
    iterationLimits.min,
    iterationLimits.max,
  );

  setStarting(true);
  try {
    const payload = await api.createRun({
      dataset_id: state.dataset.dataset_id,
      goal,
      budget_s: Math.round(minutes * 60),
      max_iterations: Math.round(iterations),
    });
    await refreshRuns();
    openRun(payload.run.id);
    toast("Run started. The console follows it live.", "success");
  } catch (error) {
    showFormError(error.message);
  } finally {
    setStarting(false);
  }
}

function setStarting(busy) {
  const button = $("#start-run");
  if (!button) return;
  button.dataset.busy = busy ? "true" : "false";
  button.disabled = busy || !state.dataset || ($("#goal-input").value.trim().length < 3);
  show(button.querySelector(".btn-label"), !busy);
  show(button.querySelector(".btn-busy"), busy);
  const arrow = button.querySelector("svg");
  if (arrow) show(arrow, !busy);
}

function showFormError(message) {
  const box = $("#form-error");
  if (!box) return;
  box.textContent = message;
  show(box, true);
}

export function openRun(runId) {
  if (!runId) return;
  stopPolling();
  state.runId = runId;
  state.lastStatus = null;
  state.report = null;
  state.reportMeta = null;
  state.reportFor = null;

  resetRunView();
  hideReport();
  showScreen("run");
  setCrumbs({ current: "Run", runId });
  try {
    window.history.replaceState(null, "", `?run=${encodeURIComponent(runId)}`);
  } catch {
    /* the URL is cosmetic */
  }
  void pollRun();
}

async function pollRun() {
  const runId = state.runId;
  if (!runId) return;
  if (polling) {
    // A fetch for the previous run is still in flight; try again shortly so a
    // selection made during that fetch is never left without a poller.
    schedulePoll(150);
    return;
  }
  polling = true;
  const token = ++state.pollToken;
  try {
    const payload = await api.getRun(runId);
    if (token !== state.pollToken || state.runId !== runId) return;
    state.lastStatus = payload.run.status;
    renderRunView(payload);

    if (payload.report_available && state.reportFor !== runId) {
      await loadReport(runId);
    }

    if (payload.run.status === "finalized" || payload.run.status === "failed") {
      await refreshRuns();
      return;
    }
    schedulePoll();
  } catch (error) {
    if (token !== state.pollToken || state.runId !== runId) return;
    const box = $("#run-error");
    if (box) {
      box.textContent = error.message;
      show(box, true);
    }
    if (error.status === 404) return;
    schedulePoll(4000);
  } finally {
    polling = false;
  }
}

function schedulePoll(delay = null) {
  stopTimer();
  const wait =
    delay ??
    (state.lastStatus === "awaiting_clarification" ? 4000 : 1500);
  state.pollTimer = window.setTimeout(() => {
    state.pollTimer = null;
    void pollRun();
  }, wait);
}

function stopTimer() {
  if (state.pollTimer !== null) {
    window.clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function stopPolling() {
  state.pollToken += 1;
  stopTimer();
}

async function loadReport(runId) {
  try {
    const data = await api.getReport(runId);
    if (state.runId !== runId) return;
    state.report = data.report;
    state.reportMeta = data.meta || {};
    state.reportFor = runId;
    renderReport(data.report, data.meta || {});
  } catch (error) {
    if (error.status === 409) return;
    const box = $("#run-error");
    if (box) {
      box.textContent = `The final report could not be loaded: ${error.message}`;
      show(box, true);
    }
  }
}

async function submitClarification(event) {
  event.preventDefault();
  const runId = state.runId;
  if (!runId) return;
  const input = $("#clarification-answer");
  const answer = input?.value.trim() || "";
  const errorBox = $("#clarification-error");
  show(errorBox, false);
  if (!answer) {
    if (errorBox) {
      errorBox.textContent = "Type the column name to continue.";
      show(errorBox, true);
    }
    return;
  }

  const button = $("#clarification-submit");
  if (button) button.disabled = true;
  try {
    await api.clarify(runId, answer);
    if (input) input.value = "";
    state.lastStatus = "running";
    await pollRun();
  } catch (error) {
    if (errorBox) {
      errorBox.textContent = error.message;
      show(errorBox, true);
    }
  } finally {
    if (button) button.disabled = false;
  }
}

async function cancelRun() {
  const runId = state.runId;
  if (!runId) return;
  const button = $("#cancel-run");
  if (button) button.disabled = true;
  try {
    await api.cancel(runId);
    toast(
      "Cancellation requested. The run keeps its best completed attempt.",
      "info",
    );
    state.lastStatus = "running";
    await pollRun();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

async function retryRun() {
  const runId = state.runId;
  if (!runId) return;
  const button = $("#retry-run");
  if (button) button.disabled = true;
  try {
    const payload = await api.retry(runId);
    await refreshRuns();
    toast("A new run was started with the same dataset and objective.", "success");
    openRun(payload.run.id);
  } catch (error) {
    toast(error.message, "error");
  } finally {
    if (button) button.disabled = false;
  }
}

export function resetToNewRun() {
  stopPolling();
  state.runId = null;
  state.lastStatus = null;
  state.report = null;
  state.reportMeta = null;
  state.reportFor = null;
  hideReport();
  showScreen("new");
  setCrumbs({ current: "New run" });
  show($("#top-status"), false);
  document.title = "Neural Pilot";
  try {
    window.history.replaceState(null, "", window.location.pathname);
  } catch {
    /* the URL is cosmetic */
  }
  void refreshRuns();
}

