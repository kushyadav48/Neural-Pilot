/* The final report: facts, pipeline, performance, constraints, SHAP and text. */

import { $, esc, setText, show } from "./dom.js";
import {
  decisionLabel,
  formatInt,
  metricLabel,
  metricValue,
  scoreValue,
  titleCase,
} from "./format.js";
import {
  buildReportText,
  constraintText,
  durationText,
  fallbackText,
} from "./report-text.js";

let current = null;

export function initReportControls() {
  $("#toggle-report-text")?.addEventListener("click", () => {
    const pre = $("#report-text");
    if (!pre || !current) return;
    if (pre.hidden) {
      pre.textContent = buildReportText(current.report, current.meta || {});
      pre.hidden = false;
      $("#toggle-report-text").textContent = "Hide";
    } else {
      pre.hidden = true;
      $("#toggle-report-text").textContent = "Show";
    }
  });
}

export function hideReport() {
  show($("#report"), false);
  current = null;
  const pre = $("#report-text");
  if (pre) {
    pre.hidden = true;
    pre.textContent = "";
  }
  const toggle = $("#toggle-report-text");
  if (toggle) toggle.textContent = "Show";
}

export function renderReport(report, meta = {}) {
  current = { report, meta };
  const primary = report.primary_metric;
  const holdout = report.holdout_metrics || {};
  const value = holdout[primary] ?? report.metrics?.[primary];

  setText(
    $("#report-title"),
    `${report.model_family} · ${metricLabel(primary)} ${metricValue(primary, value)}`,
  );
  setText(
    $("#report-summary"),
    `Predicting ${report.target_column} as ${titleCase(report.problem_type)}. ` +
      `Composite score ${scoreValue(report.composite_score)} across ` +
      `${formatInt(report.attempt_count)} measured attempt${report.attempt_count === 1 ? "" : "s"}. ` +
      (report.acceptable
        ? "Every hard constraint passed."
        : "Review the constraint table and the fallbacks below."),
  );

  const facts = [
    ["Selected target", report.target_column],
    ["Problem type", titleCase(report.problem_type)],
    ["Model family", report.model_family],
    [
      metricLabel(primary),
      metricValue(primary, value),
    ],
    ["Composite score", scoreValue(report.composite_score)],
    ["Execution duration", durationText(report, meta)],
    ["Best iteration", formatInt(report.best_iteration)],
    ["Attempts measured", formatInt(report.attempt_count)],
    ["Feasible", report.feasible ? "Yes" : "No"],
    [
      "Final decision",
      `${decisionLabel(report.final_decision)}${report.final_decision_forced ? " (forced)" : ""}`,
    ],
  ];
  $("#report-facts").innerHTML = facts
    .map(
      ([label, text]) =>
        `<dt>${esc(label)}</dt><dd>${esc(text)}</dd>`,
    )
    .join("");

  renderPipeline(report);
  renderMetrics(report);
  renderConstraints(report);
  renderAssumptions(report);
  renderFallbacks(report);
  renderShap(report);

  show($("#report"), true);
}

function renderPipeline(report) {
  const plan = report.best_plan || {};
  const preprocessing = (plan.preprocessing || [])
    .map((step) =>
      step.category ? `${step.component} (${step.category})` : step.component,
    )
    .filter(Boolean)
    .join(" → ");
  const features = (plan.feature_engineering || [])
    .map((step) => step.name)
    .filter(Boolean)
    .join(", ");
  const tuning = report.tuning || {};
  const tuner = tuning.tuner
    ? `${tuning.tuner} · ${formatInt(tuning.completed_trials ?? 0)}/${formatInt(tuning.requested_trials ?? 0)} trials`
    : "—";
  const hyperparameters =
    Object.keys(report.best_hyperparameters || {}).length > 0
      ? JSON.stringify(report.best_hyperparameters)
      : "—";

  const rows = [
    ["Preprocessing", preprocessing || "None"],
    ["Feature engineering", features || "None"],
    ["Model family", plan.model_family || report.model_family || "—"],
    ["Tuning", tuner],
    ["Best hyperparameters", hyperparameters, true],
    ["Plan rationale", plan.rationale || "—"],
  ];
  $("#report-pipeline").innerHTML = rows
    .map(
      ([label, text, mono]) =>
        `<dt>${esc(label)}</dt><dd${mono ? ' class="mono"' : ""}>${esc(text)}</dd>`,
    )
    .join("");
}

function renderMetrics(report) {
  const holdout = report.holdout_metrics || {};
  const cv = report.cv_metrics || {};
  const primary = report.primary_metric;
  const names = Array.from(
    new Set([...Object.keys(holdout), ...Object.keys(cv)]),
  ).sort((left, right) => {
    if (left === primary) return -1;
    if (right === primary) return 1;
    return left.localeCompare(right);
  });

  setText(
    $("#report-metrics-note"),
    "Holdout is untouched by tuning and selection.",
  );

  if (!names.length) {
    $("#report-metrics").innerHTML =
      '<tr><td colspan="4" class="empty-cell">No metrics were recorded.</td></tr>';
    return;
  }

  $("#report-metrics").innerHTML = names
    .map((name) => {
      const holdoutValue = holdout[name];
      const summary = cv[name] || {};
      return `
        <tr>
          <td>${esc(metricLabel(name))}</td>
          <td class="num mono">${esc(metricValue(name, holdoutValue))}</td>
          <td class="num mono">${esc(metricValue(name, summary.mean))}</td>
          <td class="num mono">${esc(metricValue(name, summary.std))}</td>
        </tr>`;
    })
    .join("");
}

function renderConstraints(report) {
  const table = report.constraint_table || [];
  const violations = table.filter((item) => !item.passed);
  const body = $("#report-constraints");

  setText(
    $("#report-constraint-note"),
    table.length
      ? `${table.length - violations.length} of ${table.length} passed`
      : "no constraints stated",
  );

  if (!table.length) {
    body.innerHTML =
      '<tr><td colspan="5" class="empty-cell">No constraints were stated for this run.</td></tr>';
  } else {
    body.innerHTML = table
      .map(
        (item) => `
        <tr>
          <td>${esc(item.name)}</td>
          <td>${esc(titleCase(item.kind || ""))}</td>
          <td class="num mono">${esc(formatThreshold(item.threshold))}</td>
          <td class="num mono">${esc(formatThreshold(item.measured))}</td>
          <td><span class="pill ${item.passed ? "pill-go" : "pill-stop"}">${item.passed ? "Pass" : "Fail"}</span></td>
        </tr>`,
      )
      .join("");
  }

  const box = $("#report-violations");
  if (violations.length) {
    box.innerHTML = `<strong>${violations.length} constraint${violations.length === 1 ? "" : "s"} not met</strong><ul>${violations
      .map((item) => `<li>${esc(constraintText(item))}</li>`)
      .join("")}</ul>`;
    show(box, true);
  } else {
    show(box, false);
  }
}

function renderAssumptions(report) {
  const items = report.assumptions || [];
  $("#report-assumptions").innerHTML = items.length
    ? items.map((item) => `<li>${esc(item)}</li>`).join("")
    : '<li class="none">No assumptions were recorded.</li>';
}

function renderFallbacks(report) {
  const items = [
    ...(report.fallbacks || []),
    ...(report.unsupported_recommendations || []),
  ];
  $("#report-fallbacks").innerHTML = items.length
    ? items.map((item) => `<li>${esc(fallbackText(item))}</li>`).join("")
    : '<li class="none">No fallbacks were needed.</li>';
}

function renderShap(report) {
  const section = $("#report-shap");
  const shap = report.shap_summary;
  const features = (shap && shap.top_features) || [];
  show(section, true);

  if (!features.length) {
    setText($("#report-shap-method"), "");
    setText(
      $("#report-shap-note"),
      shap && shap.error
        ? `No SHAP explanation was produced: ${shap.error}`
        : "No SHAP explanation was produced for this run.",
    );
    $("#report-shap-list").innerHTML = "";
    return;
  }

  setText(
    $("#report-shap-method"),
    `${shap.method || "shap"} · ${formatInt(shap.n_samples || 0)} sampled rows`,
  );
  setText(
    $("#report-shap-note"),
    [
      ...(shap.notes || []),
      shap.error ? `Fallback reason: ${shap.error}` : null,
    ]
      .filter(Boolean)
      .join(" · "),
  );

  const max = Math.max(
    ...features.map((feature) => Number(feature.mean_abs_shap) || 0),
    0,
  );
  $("#report-shap-list").innerHTML = features
    .map((feature) => {
      const value = Number(feature.mean_abs_shap) || 0;
      const width = max > 0 ? Math.max(2, Math.round((value / max) * 100)) : 0;
      return `
        <div class="shap-row">
          <span class="shap-feature" title="${esc(feature.feature)}">${esc(feature.feature)}</span>
          <div class="shap-track"><div class="shap-fill" style="width:${width}%"></div></div>
          <span class="shap-value">${value.toFixed(4)}</span>
        </div>`;
    })
    .join("");
}

function formatThreshold(value) {
  if (value === null || value === undefined) return "—";
  return typeof value === "number" ? value.toFixed(3) : String(value);
}
