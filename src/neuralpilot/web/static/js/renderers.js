/* Renderers for everything on the run screen except the final report. */

import { renderScoreChart } from "./chart.js";
import { $, $$, esc, setText, show } from "./dom.js";
import {
  decisionLabel,
  formatDuration,
  formatInt,
  metricLabel,
  metricValue,
  scoreValue,
  titleCase,
} from "./format.js";

const STATUS_LABELS = {
  running: "Running",
  awaiting_clarification: "Waiting",
  finalized: "Finalized",
  failed: "Failed",
};

export function statusLabel(status) {
  return STATUS_LABELS[status] || titleCase(status || "Unknown");
}

export function renderStatusChip(element, status) {
  if (!element) return;
  element.className = `status-chip status-${status || "unknown"}`;
  element.textContent = statusLabel(status);
}

export function resetRunView() {
  setText($("#run-id"), "—");
  setText($("#run-dataset"), "Loading run…");
  setText($("#run-goal"), "");

  const chip = $("#run-status");
  if (chip) {
    chip.className = "status-chip";
    chip.textContent = "Loading";
  }
  show($("#cancel-run"), false);
  show($("#retry-run"), false);
  show($("#download-model"), false);
  show($("#run-error"), false);
  show($("#clarification"), false);
  show($("#top-status"), false);

  setText($("#progress-phase"), "Starting…");
  setText($("#progress-iteration"), "Iteration 0 / 5");
  setText($("#progress-elapsed"), "—");
  const fill = $("#progress-fill");
  if (fill) {
    fill.style.width = "0%";
    fill.className = "progress-fill";
  }
  $("#progress-bar")?.setAttribute("aria-valuenow", "0");

  setText($("#stat-iterations"), "0");
  setText($("#stat-iterations-note"), "of —");
  setText($("#stat-score"), "—");
  setText($("#stat-score-note"), "accuracy · latency · interpretability");
  setText($("#stat-metric-label"), "Primary metric");
  setText($("#stat-metric"), "—");
  setText($("#stat-metric-note"), "measured on holdout");
  setText($("#stat-model"), "—");
  setText($("#stat-model-note"), "best completed attempt");

  $("#activity").innerHTML = "";
  show($("#activity-empty"), true);
  setText($("#activity-count"), "");
  $("#metrics-body").innerHTML =
    '<p class="empty">Metrics appear after the first measured pipeline.</p>';
  setText($("#metrics-note"), "");
  $("#history-body").innerHTML =
    '<tr><td colspan="6" class="empty-cell">No iterations recorded yet.</td></tr>';
  setText($("#history-note"), "");
  $("#score-chart").innerHTML =
    '<p class="empty">The score appears after the first measured pipeline.</p>';
  show($("#report"), false);
}

export function renderRunView(payload) {
  const run = payload.run || {};
  const metrics = payload.metrics || {};

  setText($("#run-id"), run.id || "—");
  setText($("#run-dataset"), run.dataset_name || "Dataset");
  setText($("#run-goal"), run.goal ? `“${run.goal}”` : "No objective recorded.");
  renderStatusChip($("#run-status"), run.status);

  const top = $("#top-status");
  if (top) {
    top.innerHTML = `<span class="status-chip status-${esc(run.status)}">${esc(statusLabel(run.status))}</span>`;
    show(top, true);
  }
  const crumb = $("#crumb-run");
  if (crumb && run.id) {
    crumb.textContent = run.id;
    show(crumb, true);
  }

  const active = run.status === "running" || run.status === "awaiting_clarification";
  show($("#cancel-run"), active);
  show($("#retry-run"), run.status === "finalized" || run.status === "failed");
  show($("#download-model"), Boolean(payload.model_available));
  show($("#report-download"), Boolean(payload.model_available));
  if (payload.model_available && run.id) {
    const href = `/api/runs/${encodeURIComponent(run.id)}/model`;
    for (const link of [$("#download-model"), $("#report-download")]) {
      if (!link) continue;
      link.href = href;
      link.setAttribute("download", `${run.id}.joblib`);
    }
  }

  renderProgress(payload);
  renderStats(run, metrics);
  renderError(run);
  renderClarification(payload);
  renderActivity(payload.activity || []);
  renderMetrics(metrics);
  renderHistory(payload.iterations || [], metrics);
  renderScoreChart($("#score-chart"), payload.iterations || []);

  document.title = `${run.dataset_name || "Run"} · Neural Pilot`;
}

function renderProgress(payload) {
  const run = payload.run || {};
  const progress = payload.progress || {};
  const percent = Math.max(0, Math.min(100, Number(progress.percent) || 0));
  const fill = $("#progress-fill");
  if (fill) {
    fill.style.width = `${percent}%`;
    fill.className = `progress-fill${run.status === "failed" ? " is-failed" : run.status === "finalized" ? " is-finalized" : ""}`;
  }
  $("#progress-bar")?.setAttribute("aria-valuenow", String(percent));
  setText($("#progress-phase"), progress.phase || "Starting…");
  setText(
    $("#progress-iteration"),
    `Iteration ${formatInt(progress.iteration || run.iteration || 0)} / ${formatInt(progress.max_iterations || run.max_iterations || 0)}`,
  );
  const elapsed = run.elapsed_s === null || run.elapsed_s === undefined
    ? "—"
    : `${formatDuration(run.elapsed_s)}${run.budget_s ? ` / ${formatDuration(run.budget_s)}` : ""}`;
  setText($("#progress-elapsed"), elapsed);
}

function renderStats(run, metrics) {
  setText($("#stat-iterations"), formatInt(run.iteration));
  setText($("#stat-iterations-note"), `of ${formatInt(run.max_iterations)}`);

  setText($("#stat-score"), scoreValue(metrics.composite_score));
  setText(
    $("#stat-score-note"),
    metrics.best_iteration
      ? `best attempt · iteration ${formatInt(metrics.best_iteration)}`
      : "accuracy · latency · interpretability",
  );

  const primary = metrics.primary_metric;
  const holdout = metrics.holdout || {};
  const cv = metrics.cv || {};
  const value =
    holdout[primary] !== undefined ? holdout[primary] : cv[primary]?.mean;
  setText($("#stat-metric-label"), metricLabel(primary));
  setText($("#stat-metric"), metricValue(primary, value));
  setText(
    $("#stat-metric-note"),
    holdout[primary] !== undefined
      ? "measured on holdout"
      : cv[primary]?.mean !== undefined
        ? "cross-validation mean"
        : "not measured yet",
  );

  setText($("#stat-model"), metrics.model_family || "—");
  setText(
    $("#stat-model-note"),
    metrics.attempt_count
      ? `${formatInt(metrics.attempt_count)} measured attempt${metrics.attempt_count === 1 ? "" : "s"}`
      : "best completed attempt",
  );
}

function renderError(run) {
  const banner = $("#run-error");
  const message =
    run.error ||
    (run.status === "failed" ? "The run stopped before producing a report." : "");
  if (!message) {
    show(banner, false);
    return;
  }
  banner.textContent = `${message}${run.failed_node ? ` (node: ${run.failed_node})` : ""}`;
  show(banner, true);
}

function renderClarification(payload) {
  const card = $("#clarification");
  const clarification = payload.clarification;
  const wasHidden = card.hidden;
  show(card, Boolean(clarification));
  if (!clarification) return;

  setText($("#clarification-question"), clarification.question);
  const chips = $("#clarification-columns");
  chips.innerHTML = (clarification.columns || [])
    .map(
      (name) =>
        `<button class="chip chip-action" type="button" data-column="${esc(name)}">${esc(name)}</button>`,
    )
    .join("");
  $$("#clarification-columns [data-column]").forEach((button) => {
    button.addEventListener("click", () => {
      const input = $("#clarification-answer");
      if (!input) return;
      input.value = button.dataset.column;
      input.focus();
    });
  });

  const existing = payload.requirement?.target_column;
  setText(
    $("#clarification-meta"),
    `Question ${clarification.round} of ${clarification.max_rounds} · asked only when the target is unclear.` +
      (existing ? ` Current target: ${existing}.` : ""),
  );

  if (wasHidden) {
    const input = $("#clarification-answer");
    if (input && !input.value) input.focus({ preventScroll: true });
  }
}

function renderActivity(activity) {
  const list = $("#activity");
  list.innerHTML = activity
    .map(
      (item) => `
      <li class="activity-item kind-${esc(item.kind || "system")}">
        <span class="activity-dot" aria-hidden="true"></span>
        <div class="activity-body">
          <div class="activity-title">
            <span>${esc(item.title || "")}</span>
            ${item.iteration ? `<span class="activity-iter">i${esc(item.iteration)}</span>` : ""}
          </div>
          ${item.detail ? `<p class="activity-detail">${esc(item.detail)}</p>` : ""}
        </div>
      </li>`,
    )
    .join("");
  show($("#activity-empty"), activity.length === 0);
  setText(
    $("#activity-count"),
    activity.length ? `${activity.length} step${activity.length === 1 ? "" : "s"}` : "",
  );
}

function renderMetrics(metrics) {
  const body = $("#metrics-body");
  const holdout = metrics.holdout || {};
  const cv = metrics.cv || {};
  const names = Array.from(
    new Set([...Object.keys(holdout), ...Object.keys(cv)]),
  );

  if (!names.length) {
    body.innerHTML =
      '<p class="empty">Metrics appear after the first measured pipeline.</p>';
    setText($("#metrics-note"), "");
    return;
  }

  const primary = metrics.primary_metric;
  const heroValue =
    holdout[primary] !== undefined ? holdout[primary] : cv[primary]?.mean;
  const rows = names
    .map((name) => {
      const value =
        holdout[name] !== undefined
          ? metricValue(name, holdout[name])
          : cv[name]?.mean !== undefined
            ? `${metricValue(name, cv[name].mean)} ± ${metricValue(name, cv[name].std)}`
            : "—";
      return `<div class="metric-row"><span class="metric-row-label">${esc(metricLabel(name))}</span><span class="metric-row-value">${esc(value)}</span></div>`;
    })
    .join("");

  const latency =
    metrics.latency_ms_per_1k === null || metrics.latency_ms_per_1k === undefined
      ? ""
      : `<div class="metric-row"><span class="metric-row-label">Latency / 1k rows</span><span class="metric-row-value">${Number(metrics.latency_ms_per_1k).toFixed(1)} ms</span></div>`;

  body.innerHTML = `
    <div class="metric-hero">
      <span class="metric-hero-value mono">${esc(metricValue(primary, heroValue))}</span>
      <span class="metric-hero-label">${esc(metricLabel(primary))} · ${holdout[primary] !== undefined ? "holdout" : "cross-validation"}</span>
    </div>
    <div class="metric-rows">${rows}${latency}</div>
    ${componentBars(metrics.score_components)}`;

  setText(
    $("#metrics-note"),
    metrics.feasible === false ? "infeasible best attempt" : "",
  );
}

function componentBars(components) {
  if (!components) return "";
  const rows = [
    ["accuracy", "Accuracy"],
    ["latency", "Latency"],
    ["interpretability", "Interpretability"],
  ]
    .map(([key, label]) => {
      const raw = Number(components[key]);
      const value = Number.isFinite(raw) ? raw : 0;
      const width = Math.round(Math.min(1, Math.max(0, value)) * 100);
      return `<div class="component-bar"><span>${label}</span><div class="track"><div class="fill" style="width:${width}%"></div></div><span class="mono">${Number.isFinite(raw) ? raw.toFixed(2) : "—"}</span></div>`;
    })
    .join("");
  return `<div class="component-bars">${rows}</div>`;
}

function renderHistory(iterations, metrics) {
  const body = $("#history-body");
  const primary = metrics.primary_metric || iterations[0]?.primary_metric;
  setText($("#history-metric-head"), metricLabel(primary));

  if (!iterations.length) {
    body.innerHTML =
      '<tr><td colspan="6" class="empty-cell">No iterations recorded yet.</td></tr>';
    setText($("#history-note"), "");
    return;
  }

  body.innerHTML = iterations
    .map((log) => {
      const plan = log.plan_summary || {};
      const preprocessing = (plan.preprocessing || [])
        .map((step) => (typeof step === "string" ? step : step.component))
        .filter(Boolean)
        .join(" · ");
      const decision = String(log.decision || "");
      const pill = decision === "accept" ? "pill-go" : "pill-neutral";
      return `
        <tr>
          <td class="num mono">${esc(log.iteration)}</td>
          <td>
            <span class="cell-strong">${esc(plan.model_family || "pipeline")}</span>
            <div class="cell-sub">${esc(preprocessing || "no preprocessing recorded")}</div>
          </td>
          <td class="num mono">${esc(metricValue(log.primary_metric, log.cv_mean))}
            <div class="cell-sub">± ${esc(metricValue(log.primary_metric, log.cv_std))}</div>
          </td>
          <td class="num mono">${esc(scoreValue(log.composite_score))}</td>
          <td>${esc(titleCase(log.weakest_block || "—"))}</td>
          <td>
            <span class="pill ${pill}" title="${esc(log.decision_rationale || "")}">${esc(decisionLabel(decision))}${log.decision_forced ? " · forced" : ""}</span>
          </td>
        </tr>`;
    })
    .join("");
  setText(
    $("#history-note"),
    `${iterations.length} iteration${iterations.length === 1 ? "" : "s"}`,
  );
}
