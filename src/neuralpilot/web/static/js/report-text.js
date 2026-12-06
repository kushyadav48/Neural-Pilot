/* The final report as plain text, built from the same measured values. */

import {
  decisionLabel,
  formatDuration,
  metricLabel,
  metricValue,
  scoreValue,
  titleCase,
} from "./format.js";

export function buildReportText(report, meta = {}) {
  const lines = [];
  const add = (label, value) => {
    if (value === null || value === undefined || value === "") return;
    lines.push(`${label}: ${value}`);
  };

  lines.push("NEURAL PILOT — FINAL REPORT", "=".repeat(48), "");
  add("Run", report.run_id);
  add("Dataset", report.dataset_name);
  add("Selected target", report.target_column);
  add("Problem type", titleCase(report.problem_type));
  add("Selected pipeline", pipelineText(report.best_plan));
  add("Model family", report.model_family);
  add(
    "Primary metric",
    `${metricLabel(report.primary_metric)} = ${metricValue(report.primary_metric, holdoutValue(report))}`,
  );
  add("Composite score", scoreValue(report.composite_score));
  add("Execution duration", durationText(report, meta));
  add("Best iteration", report.best_iteration);
  add("Feasible", report.feasible ? "yes" : "no");
  add("Attempts measured", report.attempt_count);
  add(
    "Final decision",
    `${decisionLabel(report.final_decision)}${report.final_decision_forced ? " (forced)" : ""}`,
  );
  add("Decision rationale", report.final_decision_rationale);

  lines.push("", "MEASURED PERFORMANCE", "-".repeat(48));
  for (const [name, value] of Object.entries(report.holdout_metrics || {})) {
    lines.push(`${metricLabel(name)} (holdout): ${metricValue(name, value)}`);
  }
  for (const [name, summary] of Object.entries(report.cv_metrics || {})) {
    lines.push(
      `${metricLabel(name)} (CV): ${metricValue(name, summary.mean)} ± ${metricValue(name, summary.std)}`,
    );
  }
  if (report.latency_ms_per_1k !== null && report.latency_ms_per_1k !== undefined) {
    lines.push(
      `Latency per 1,000 rows: ${Number(report.latency_ms_per_1k).toFixed(1)} ms`,
    );
  }

  lines.push("", "ASSUMPTIONS", "-".repeat(48));
  if ((report.assumptions || []).length) {
    report.assumptions.forEach((item) => lines.push(`- ${item}`));
  } else {
    lines.push("- none recorded");
  }

  lines.push("", "FALLBACKS AND LIMITATIONS", "-".repeat(48));
  const fallbacks = [...(report.fallbacks || []), ...(report.unsupported_recommendations || [])];
  if (fallbacks.length) {
    fallbacks.forEach((item) => lines.push(`- ${fallbackText(item)}`));
  } else {
    lines.push("- none recorded");
  }

  const violations = (report.constraint_table || []).filter((item) => !item.passed);
  lines.push("", "CONSTRAINT VIOLATIONS", "-".repeat(48));
  if (violations.length) {
    violations.forEach((item) => lines.push(`- ${constraintText(item)}`));
  } else {
    lines.push("- none: every stated constraint passed");
  }

  lines.push("", "SHAP EXPLANATIONS", "-".repeat(48));
  const shap = report.shap_summary;
  if (shap && (shap.top_features || []).length) {
    lines.push(
      `Method: ${shap.method || "shap"} · ${shap.n_samples || 0} sampled rows`,
    );
    (shap.notes || []).forEach((note) => lines.push(`Note: ${note}`));
    shap.top_features.forEach((feature) =>
      lines.push(`- ${feature.feature}: ${Number(feature.mean_abs_shap).toFixed(4)}`),
    );
    if (shap.error) lines.push(`Error: ${shap.error}`);
  } else {
    lines.push("- no SHAP explanation was produced for this run");
  }

  lines.push("", "ITERATION HISTORY", "-".repeat(48));
  const history = report.run_history || [];
  if (!history.length) {
    lines.push("- no iterations recorded");
  } else {
    for (const entry of history) {
      const plan = entry.plan_summary || {};
      lines.push(
        `#${entry.iteration}  ${plan.model_family || "pipeline"}  ` +
          `${metricLabel(entry.primary_metric)} ${metricValue(entry.primary_metric, entry.cv_mean)}  ` +
          `composite ${scoreValue(entry.composite_score)}  ` +
          `weakest ${entry.weakest_block || "—"}  ` +
          `decision ${decisionLabel(entry.decision)}${entry.decision_forced ? " (forced)" : ""}`,
      );
      if (entry.decision_rationale) lines.push(`    ${entry.decision_rationale}`);
    }
  }

  lines.push("", "REPRODUCIBILITY", "-".repeat(48));
  const reproducibility = report.reproducibility || {};
  add("Seed", reproducibility.seed);
  add("Max iterations", reproducibility.max_iterations);
  add("Budget (s)", reproducibility.budget_s);
  add("Code version", reproducibility.code_version);
  add("Dataset fingerprint", reproducibility.dataset_fingerprint);
  if (reproducibility.note) lines.push(reproducibility.note);

  return lines.join("\n");
}

function holdoutValue(report) {
  const holdout = report.holdout_metrics || {};
  return holdout[report.primary_metric] ?? report.metrics?.[report.primary_metric];
}

export function durationText(report, meta = {}) {
  if (meta.duration_s !== null && meta.duration_s !== undefined) {
    return formatDuration(meta.duration_s);
  }
  const resources = report.resources || {};
  const train = Number(resources.train_seconds || 0);
  const hpo = Number(resources.hpo_seconds || 0);
  if (train || hpo) return `${formatDuration(train + hpo)} (training + tuning)`;
  return "—";
}

export function pipelineText(plan) {
  if (!plan) return "—";
  const preprocessing = (plan.preprocessing || [])
    .map((step) => step.component)
    .filter(Boolean);
  const features = (plan.feature_engineering || [])
    .map((step) => step.name)
    .filter(Boolean);
  const parts = [
    preprocessing.length ? preprocessing.join(" → ") : "no preprocessing",
    features.length ? features.join(" + ") : null,
    plan.model_family,
    plan.tuning?.component ? `${plan.tuning.component} (${plan.tuning.n_trials} trials)` : null,
  ].filter(Boolean);
  return parts.join(" · ");
}

export function fallbackText(item) {
  const selected = item.selected || item.used || item.alternative_used;
  if (item.requested && selected) {
    return `${item.requested} → ${selected}${item.reason ? ` — ${item.reason}` : ""}`;
  }
  if (item.message) return `${item.message}${item.reason ? ` — ${item.reason}` : ""}`;
  if (item.detail) return item.detail;
  if (item.reason) return item.reason;
  return JSON.stringify(item);
}

export function constraintText(item) {
  const measured =
    item.measured === null || item.measured === undefined
      ? "not measured"
      : typeof item.measured === "number"
        ? item.measured.toFixed(3)
        : item.measured;
  const threshold =
    typeof item.threshold === "number" ? item.threshold.toFixed(3) : item.threshold;
  return `${item.name}: measured ${measured}, threshold ${threshold}${item.explanation ? ` — ${item.explanation}` : ""}`;
}
