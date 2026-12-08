# Neural Pilot — HTTP API

The console and its API are one FastAPI application (`src/neuralpilot/web/app.py`).
There is no authentication layer: the server binds `127.0.0.1` by default and is meant
to be used by one person on one computer.

- Base URL: `http://127.0.0.1:8000`
- JSON request and response bodies (`application/json`) except uploads (`multipart/form-data`)
  and the model download (`application/octet-stream`)
- Interactive schema: `GET /api/docs` (Swagger UI) and `GET /api/openapi.json`

## Error shape

Every handled error returns one envelope:

```json
{
  "error": {
    "code": "dataset_load_error",
    "message": "the header contains duplicate column names",
    "details": {"columns": ["age"]}
  }
}
```

`details` is present only when the error carries structured context.

| HTTP | `code` | When |
| --- | --- | --- |
| 400 | `dataset_load_error` | the CSV cannot be read (encoding, delimiter, header, row width, limits) |
| 400 | `invalid_objective` | the objective is shorter than three characters |
| 400 | `invalid_budget` | the time limit is outside `NEURALPILOT`'s allowed range |
| 400 | `invalid_iterations` | the iteration cap is outside 2–10 |
| 400 | `invalid_answer` | a clarification answer is blank |
| 400 | `invalid_run_id` | the run id does not match `^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$` |
| 404 | `dataset_not_found` | the dataset id is unknown or its file is gone |
| 404 | `run_not_found` | no run is stored under that id |
| 404 | `model_not_available` | the run has no saved pipeline yet |
| 409 | `run_state_error` | the action is invalid for the run's status (e.g. clarifying a finished run) |
| 409 | `report_not_ready` | the run has not produced a final report |
| 422 | `invalid_request` | the JSON body does not match the endpoint's schema |
| 500 | `internal_error` | an unexpected server failure |

## Runtime configuration

### `GET /api/config`

```json
{
  "version": "0.1.0",
  "model": "meta-llama/Llama-3.3-70B-Instruct",
  "llm_source": "huggingface",
  "budget": {"min_s": 900, "max_s": 7200, "default_s": 900, "step_s": 900},
  "iterations": {"min": 2, "max": 10, "default": 5},
  "limits": {"max_rows": 2000000, "max_cols": 500, "max_upload_bytes": 268435456},
  "shap": true
}
```

## Datasets

### `POST /api/datasets` → `201`

`multipart/form-data` with one field, `file`. Only `.csv` files are accepted. The
transport guard rejects bodies over 256 MiB; the loader additionally enforces
`NEURALPILOT_MAX_ROWS` / `NEURALPILOT_MAX_COLS` and **rejects rather than truncates**.

The response is the validated dataset record. `dataset_id` is a server-generated
32-character hex key: it is the only way to refer to the upload later, and the stored
filesystem path is never returned.

```json
{
  "dataset_id": "3f2b9c0d4e5f60718293a4b5c6d7e8f9",
  "name": "customers.csv",
  "size_bytes": 4211,
  "uploaded_at": "2026-12-06T10:00:00+00:00",
  "summary": {
    "n_rows": 120,
    "n_cols": 4,
    "missing_pct": 0.0,
    "categorical_ratio": 0.25,
    "encoding": "utf-8",
    "delimiter": ",",
    "duplicate_rows": 0
  },
  "columns": [
    {
      "name": "age",
      "dtype": "int64",
      "kind": "numeric",
      "role": "numeric",
      "n_unique": 48,
      "missing_pct": 0.0,
      "is_high_cardinality": false
    }
  ],
  "target_suggestions": [{"column": "churn", "confidence": 0.8}],
  "quality": {"issues": []},
  "warnings": [],
  "notes": []
}
```

### `GET /api/datasets/{dataset_id}`

Returns the same record. `404 dataset_not_found` for an unknown id, malformed ids
included.

## Runs

A run is the full workflow: requirement → planning → verification → execution →
evaluation → reflection → decision → report. It executes in a background thread over a
checkpointed LangGraph graph, so polling endpoints are cheap and a server restart does
not lose work.

Run statuses: `running`, `awaiting_clarification`, `finalized`, `failed`.

### `POST /api/runs` → `201`

```json
{
  "dataset_id": "3f2b9c0d4e5f60718293a4b5c6d7e8f9",
  "goal": "predict which customers will churn",
  "budget_s": 900,
  "max_iterations": 5
}
```

| Field | Rules |
| --- | --- |
| `dataset_id` | exactly 32 characters; must name an uploaded dataset |
| `goal` | 3–4000 characters after trimming |
| `budget_s` | optional; 900–7200 seconds (default 900) |
| `max_iterations` | optional; 2–10 (default 5) |

The response is the run's status payload (see below).

### `GET /api/runs`

```json
{"runs": [{"run_id": "np-…", "status": "finalized", "dataset_name": "customers.csv"}], "count": 1}
```

Newest first, at most 40 records. Works across restarts because the run rail's
timestamps are stored beside the checkpoints.

### `GET /api/runs/{run_id}`

The status payload used by the console:

| Key | Meaning |
| --- | --- |
| `run` | id, status, dataset name, goal, iteration, caps, timestamps, error, cancellation |
| `requirement` | the target column, task type, confidences and assumptions |
| `progress` | `{percent, phase}` derived from the checkpointed state |
| `activity` | the agent activity feed, newest last |
| `metrics` | measured CV and holdout metrics for the current best attempt |
| `iterations` | one row per completed iteration with its decision |
| `constraints` | the constraint table of the best attempt |
| `fallbacks` | every substitution and fallback the run recorded |
| `shap` | the explanation when one was produced, else `null` |
| `clarification` | `{question, round, max_rounds, columns}` while paused, else `null` |
| `report_available` / `model_available` | whether the report and pipeline exist |

Nothing in this payload is invented: every value is read from the graph's checkpointed
state or the persisted report.

### `GET /api/runs/{run_id}/progress`

The live slice: `run_id`, `status`, `iteration`, `max_iterations`, `progress`, `error`.

### `GET /api/runs/{run_id}/activity`

`run_id`, `status`, `progress`, `activity`, `count`.

### `POST /api/runs/{run_id}/clarify`

```json
{"answer": "churn"}
```

Answers the run's one possible question (asked only when the requirement agent's target
confidence is below 0.7). The answer must be 1–500 characters and must name a dataset
column; an answer that names none is asked again once and then fails the run. `409` when
the run is not `awaiting_clarification`.

### `POST /api/runs/{run_id}/cancel`

Requests cancellation. The run finalizes with the best attempt it already completed (its
report records a forced `stop`), or fails cleanly when nothing completed. Returns the
status payload.

### `POST /api/runs/{run_id}/retry` → `201`

Creates a new run with the same dataset, goal, time limit and iteration cap, and starts
it. The response is the new run's status payload.

### `GET /api/runs/{run_id}/report`

```json
{
  "run_id": "np-…",
  "report": {
    "target_column": "churn",
    "problem_type": "classification",
    "model_family": "RandomForest",
    "primary_metric": "f1_weighted",
    "holdout_metrics": {"accuracy": 0.71, "f1_weighted": 0.7},
    "cv_metrics": {"f1_weighted": {"mean": 0.68, "std": 0.03}},
    "composite_score": 0.72,
    "constraint_table": [],
    "best_plan": {},
    "run_history": [],
    "reproducibility": {"seed": 42, "note": "…"},
    "final_decision": "accept"
  },
  "meta": {"created_at": "…", "finished_at": "…", "duration_s": 41.2}
}
```

`409 report_not_ready` before the run finalizes.

### `GET /api/runs/{run_id}/model`

Downloads the fitted pipeline as `application/octet-stream` with the filename
`<run_id>.joblib`. The file is a `ModelBundle` (joblib) holding the fitted scikit-learn
pipeline, the raw feature columns, the class labels, the measured metrics and the run's
metadata, so predictions can be reproduced offline:

```python
import joblib, pandas as pd
bundle = joblib.load("np-….joblib")
bundle.pipeline.predict(pd.read_csv("customers.csv")[bundle.feature_columns])
```

## Pages and assets

- `GET /` — the single-page console
- `GET /assets/<version>/…` — hashed static assets; an unknown version returns 404
- `GET /logo.svg`, `GET /favicon.svg`
