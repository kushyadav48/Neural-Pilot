/* Shared client state. The server remains the source of truth for every run. */

export const state = {
  config: null,
  dataset: null,
  runs: [],
  runId: null,
  lastStatus: null,
  report: null,
  reportMeta: null,
  reportFor: null,
  pollTimer: null,
  pollToken: 0,
};
