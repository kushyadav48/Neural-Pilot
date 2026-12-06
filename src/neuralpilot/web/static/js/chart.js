/* A dependency-free SVG line chart of the composite score by iteration. */

import { esc } from "./dom.js";

export function renderScoreChart(container, iterations) {
  if (!container) return;
  const rows = (iterations || [])
    .map((log) => ({
      iteration: Number(log.iteration) || 0,
      score: Number(log.composite_score) || 0,
    }))
    .sort((a, b) => a.iteration - b.iteration);

  if (!rows.length) {
    container.innerHTML =
      '<p class="empty">The score appears after the first measured pipeline.</p>';
    return;
  }

  const width = 520;
  const height = 186;
  const pad = { top: 16, right: 16, bottom: 26, left: 36 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const maxY = Math.max(1, ...rows.map((row) => row.score));
  const first = rows[0].iteration;
  const last = rows[rows.length - 1].iteration;
  const span = Math.max(1, last - first);

  const x = (iteration) =>
    rows.length === 1
      ? pad.left + innerW / 2
      : pad.left + ((iteration - first) / span) * innerW;
  const y = (score) => pad.top + (1 - score / maxY) * innerH;

  const gridLines = [0, 0.25, 0.5, 0.75, 1]
    .map((share) => {
      const value = share * maxY;
      const yPos = y(value);
      return `<line class="grid-line" x1="${pad.left}" y1="${yPos}" x2="${width - pad.right}" y2="${yPos}" /><text class="axis-label" x="${pad.left - 6}" y="${yPos + 3}" text-anchor="end">${value.toFixed(2)}</text>`;
    })
    .join("");

  const line = rows.map((row) => `${x(row.iteration)},${y(row.score)}`).join(" ");
  const points = rows
    .map(
      (row) => `
      <circle class="point" cx="${x(row.iteration)}" cy="${y(row.score)}" r="3.4" />
      <text class="point-label" x="${x(row.iteration)}" y="${y(row.score) - 10}" text-anchor="middle">${esc(row.score.toFixed(3))}</text>
      <text class="axis-label" x="${x(row.iteration)}" y="${height - 8}" text-anchor="middle">i${esc(row.iteration)}</text>`,
    )
    .join("");

  container.innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Composite score by iteration">
      ${gridLines}
      <polyline class="series" points="${line}" />
      ${points}
    </svg>`;
}
