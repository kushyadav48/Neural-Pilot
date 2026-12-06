/* Fetch wrappers for the Neural Pilot API. One error type for every failure. */

const BASE = "/api";

export class ApiError extends Error {
  constructor(message, { code = null, details = null, status = 0 } = {}) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.details = details;
    this.status = status;
  }
}

async function request(path, { method = "GET", body, headers = {} } = {}) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, {
      method,
      headers:
        body && !(body instanceof FormData)
          ? { "content-type": "application/json", ...headers }
          : headers,
      body:
        body instanceof FormData || body === undefined
          ? body
          : JSON.stringify(body),
    });
  } catch (cause) {
    throw new ApiError("Could not reach the Neural Pilot server.", {
      code: "network_error",
    });
  }

  const text = await response.text();
  let payload = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    const error = payload && payload.error ? payload.error : {};
    let message = error.message;
    if (!message && payload && typeof payload.detail === "string") message = payload.detail;
    if (!message && Array.isArray(payload && payload.detail)) {
      message = payload.detail.map((item) => item.msg).join("; ");
    }
    throw new ApiError(message || `Request failed (${response.status}).`, {
      code: error.code || "request_failed",
      details: error.details || null,
      status: response.status,
    });
  }

  return payload;
}

export const api = {
  config: () => request("/config"),
  uploadDataset: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/datasets", { method: "POST", body: form });
  },
  getDataset: (id) => request(`/datasets/${encodeURIComponent(id)}`),
  listRuns: () => request("/runs"),
  createRun: (payload) => request("/runs", { method: "POST", body: payload }),
  getRun: (id) => request(`/runs/${encodeURIComponent(id)}`),
  getProgress: (id) => request(`/runs/${encodeURIComponent(id)}/progress`),
  getActivity: (id) => request(`/runs/${encodeURIComponent(id)}/activity`),
  getReport: (id) => request(`/runs/${encodeURIComponent(id)}/report`),
  clarify: (id, answer) =>
    request(`/runs/${encodeURIComponent(id)}/clarify`, {
      method: "POST",
      body: { answer },
    }),
  cancel: (id) =>
    request(`/runs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  retry: (id) =>
    request(`/runs/${encodeURIComponent(id)}/retry`, { method: "POST" }),
  modelUrl: (id) => `${BASE}/runs/${encodeURIComponent(id)}/model`,
};
