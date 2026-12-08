# Neural Pilot — Troubleshooting

Every failure the application raises deliberately maps to an `error.code`
(see [API.md](./API.md#error-shape)) and to a failed node in the run's status payload.
Start there: `GET /api/runs/{id}` returns `run.error` and `run.failed_node`.

## Setup

### `uv sync` fails or the wrong Python is used

The project requires Python 3.12 (`.python-version`). Install [uv](https://docs.astral.sh/uv/)
and run `uv sync` from the repository root; it provisions the interpreter and writes
`.venv`. If a system Python is picked up instead, run commands through `uv run …` or
activate `.venv` first.

### The `neuralpilot` command is not found

`uv sync` installs the project in editable mode. Use `uv run neuralpilot`, or
`source .venv/bin/activate` (Git Bash) / `.venv\Scripts\activate` (cmd or PowerShell)
and run `neuralpilot`.

### The server does not start on the expected port

`NEURALPILOT_HOST` / `NEURALPILOT_PORT` default to `127.0.0.1:8000`. A `.env` in the
project root is loaded automatically, but variables already set in the real environment
win. Check the startup log line for the actual address, and use another port if 8000 is
taken:

```bash
NEURALPILOT_PORT=8010 uv run neuralpilot
```

## LLM and agent failures

### `llm_not_configured` or HTTP 401/403 from the provider

The agents need a provider and a token; the tests do not.

```bash
cp .env.copy .env
# then set HF_TOKEN (Hugging Face) or NVIDIA_API_KEY (with NEURALPILOT_LLM_SOURCE=nvidia)
```

- Hugging Face: create a token at <https://huggingface.co/settings/tokens>; access to the
  chosen model may also require accepting its licence on the model page.
- NVIDIA NIM: keys start with `nvapi-`; set `NVIDIA_MODEL` and, for a self-hosted NIM,
  `NVIDIA_BASE_URL` (e.g. `http://localhost:8000/v1`).

### `llm_transport_error` / timeouts

The transport retries with exponential backoff (`NEURALPILOT_LLM_TRANSPORT_RETRIES`,
default 3). Persistent timeouts mean the provider is unreachable or the model is too
slow; try another provider/model or a self-hosted NIM. A planning timeout does not lose
the run: the deterministic fallback plan executes and the run records the error.

### `llm_json_error` — the model's reply could not be repaired

`NEURALPILOT_LLM_STRUCTURED_OUTPUT=auto` (default) tries the provider's structured mode
and then one bounded JSON-repair round. Some Hugging Face providers do not honour
function calling; force a method or the repair loop:

```bash
NEURALPILOT_LLM_STRUCTURED_METHOD=json_schema   # or "none", or empty for the default
NEURALPILOT_LLM_STRUCTURED_OUTPUT=off           # always use the repair loop
```

Smaller models produce invalid structured output more often. The run fails cleanly with
this code rather than planning against a malformed plan.

### The run paused with `awaiting_clarification`

That is the workflow, not an error: the requirement agent's target confidence was below
0.7, or it named a column that does not exist. Answer the question with a real column
name (`POST /api/runs/{id}/clarify`). A second answer that names no column fails the run
with `failed_node = "clarify"`; start a new run if that was a mistake.

## Dataset and upload problems

| Message | Cause and fix |
| --- | --- |
| `only .csv files are accepted` | the filename does not end in `.csv`; export the data as CSV |
| `the uploaded file is empty` | zero bytes were received |
| `the file has a header but no data rows` | the file contains only a header |
| `the header contains empty column names` | a column has no name; give every column a header |
| `the header contains duplicate column names` | two columns share a name; rename one |
| `malformed CSV: row N has X fields, expected Y` | a row has the wrong number of fields (a stray delimiter or a quote problem) |
| `dataset has more than N rows; it is rejected rather than truncated` | raise `NEURALPILOT_MAX_ROWS` or upload a smaller file; a run never silently studies a subset |
| `the uploaded file is larger than the 256 MB limit` | the transport guard; raise it only in code, not configuration |

Encoding and delimiter are detected automatically (UTF-8/BOM, then CP1252 and Latin-1;
comma, semicolon, tab, pipe). A fallback encoding is recorded in the dataset warnings
because it can change accented characters.

### Every column was dropped: "there is nothing to train on"

The engine drops identifier, free-text, constant, target-copy and (when
`NEURALPILOT_LEAKAGE_ACTION=drop`) leakage-suspect columns. If every feature is dropped
there is nothing left to learn from. Inspect `GET /api/datasets/{id}`:

- `columns[].role` shows what each column was classified as;
- `quality.issues` names `potential_identifiers`, `high_cardinality_categorical` and
  `target_leakage` with the offending columns.

Add real feature columns, or set `NEURALPILOT_LEAKAGE_ACTION=warn` to report leakage
without dropping it.

## Run outcomes

### The run failed at `understand`

The requirement call failed: no token, an unreachable provider, or invalid structured
output (see above). The message is in `run.error`.

### The run failed at `prepare`

The requirement named a target that is not a column in the uploaded dataset. This should
normally be caught earlier as a clarification; if it reaches `prepare`, the dataset was
changed on disk after upload.

### The run failed at `execute` with `training_error`

A fit or tuning trial failed. The exception message is in `run.error` and the complete
per-stage diagnostics are in the error's `details.diagnostics` and in the run's
`execution_errors`. Common causes: too few rows for the requested CV folds, a model that
cannot handle the encoded data, or an estimator that diverges. The run retries other
plans before it gives up.

### `report_not_ready` (409) or `model_not_available` (404)

The run has not finalized. Poll `GET /api/runs/{id}` until `run.status` is `finalized`;
a failed run never produces a report or a model. A cancelled run that completed at least
one attempt does produce both.

### The report says `feasible: false`

The best attempt did not meet a hard user constraint (metric floor, latency, train time,
model size, interpretability, CV spread). `constraint_table` shows each threshold and
measured value, and `closest_per_violation` names the closest attempt. Relax the
requirement or give the run more iterations.

## Storage

### `run_not_found` after a restart

Runs live in `runs/graph.sqlite3`; the run rail's timestamps live beside the uploads.
Deleting `runs/` deletes the run history. The web server never runs from a temporary
directory, so check that it is started from the project root (or that
`NEURALPILOT_*` store paths point at the same files).

### SQLite "database is locked"

The checkpoint store is opened with one connection per orchestrator. Do not open the
same graph database from several processes at once. Stop any other server instance and
retry; a killed process may leave a stale `-wal`/`-shm` file beside the database, which
SQLite recovers on the next open.

### MLflow errors

Tracking failures never fail a run; they are recorded in `tracking_failures` and the
report. To remove the dependency from a run entirely:

```bash
NEURALPILOT_MLFLOW=off uv run neuralpilot
```

Inspect a local store with:

```bash
mlflow ui --backend-store-uri sqlite:///runs/mlflow.db
```

## Performance

### Runs feel slow

- Tuning dominates. Lower the plan's trial count, or set
  `NEURALPILOT_HPO_MAX_TRIALS` / `NEURALPILOT_HPO_TIMEOUT_S`.
- Large datasets are subsampled for HPO (`NEURALPILOT_HPO_MAX_ROWS`, default 50,000);
  the final fit still uses every training row.
- The first import of XGBoost/CatBoost/SHAP is expensive; the second run is faster.
- `NEURALPILOT_GPU=off` forces CPU everywhere; a failed GPU fit is retried on CPU and
  recorded as a fallback.

Measured budgets on the audit machine are in [AUDIT_REPORT.md](./AUDIT_REPORT.md).

### Fits are not bitwise reproducible

Set `NEURALPILOT_N_JOBS=1`; multi-threaded BLAS/OpenMP reductions change the last bits.
Seeds, splits and tuner samplers are already fixed by `NEURALPILOT_SEED`. Peak RSS is
reported as `null` on platforms where the process memory counter is unavailable (it is
on Windows), which is a reporting gap, not a leak.

## Tests

The suite needs no network, no token and never writes to `runs/`:

```bash
uv run pytest
```

`tests/conftest.py` sets `NEURALPILOT_DOTENV=off` and `LANGSMITH_TRACING=false` before
importing the package, so a developer's `.env` cannot change what the suite measures, and
redirects every store to a per-test temporary directory. If you add tests that import
`neuralpilot` before `conftest` runs, they will pick up your real configuration.
