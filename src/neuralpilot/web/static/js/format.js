/* Formatting rules for measured values, ids, durations and timestamps. */

const METRIC_LABELS = {
  accuracy: "Accuracy",
  balanced_accuracy: "Balanced accuracy",
  f1_weighted: "F1 (weighted)",
  f1_macro: "F1 (macro)",
  roc_auc: "ROC AUC",
  r2: "R²",
  rmse: "RMSE",
  mae: "MAE",
};

const DECISIONS = {
  accept: "Accept",
  refine: "Refine",
  replan: "Replan",
  stop: "Stop",
};

export function titleCase(value) {
  return String(value ?? "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function metricLabel(name) {
  if (!name) return "Primary metric";
  return METRIC_LABELS[name] || titleCase(name);
}

export function metricValue(name, value) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  return number.toFixed(3);
}

export function scoreValue(value) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  return number.toFixed(3);
}

export function formatInt(value) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  return new Intl.NumberFormat().format(Math.round(number));
}

export function formatPercent(value, digits = 1) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  return `${number.toFixed(digits)}%`;
}

export function formatBytes(value) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  if (number < 1024) return `${number} B`;
  if (number < 1024 * 1024) return `${(number / 1024).toFixed(1)} KB`;
  return `${(number / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatDuration(value) {
  const number = Number(value);
  if (value === null || value === undefined || Number.isNaN(number)) return "—";
  const seconds = Math.max(0, Math.round(number));
  if (seconds < 60) return `${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  if (minutes < 60) return rest ? `${minutes}m ${rest}s` : `${minutes}m`;
  const hours = Math.floor(minutes / 60);
  const minutesRest = minutes % 60;
  return minutesRest ? `${hours}h ${minutesRest}m` : `${hours}h`;
}

export function relativeTime(iso) {
  if (!iso) return "";
  const timestamp = Date.parse(iso);
  if (Number.isNaN(timestamp)) return "";
  const seconds = Math.round((Date.now() - timestamp) / 1000);
  if (seconds < 45) return "just now";
  if (seconds < 3600) return `${Math.max(1, Math.round(seconds / 60))}m ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)}h ago`;
  if (seconds < 7 * 86400) return `${Math.round(seconds / 86400)}d ago`;
  return new Date(timestamp).toLocaleDateString();
}

export function decisionLabel(decision) {
  return DECISIONS[decision] || titleCase(decision || "—");
}

export function clamp(value, min, max) {
  return Math.min(max, Math.max(min, Number(value)));
}
