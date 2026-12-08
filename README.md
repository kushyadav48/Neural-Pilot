# Neural Pilot

Neural Pilot is a machine-learning workflow where four agents plan and reason, while a
deterministic Execution Engine performs the actual work. The LLM selects and parametrizes
trusted components from scikit-learn, XGBoost, CatBoost, Optuna and SHAP; it never writes or
executes code.

The application accepts a CSV dataset and a plain-English prediction goal, then runs this loop:

```
upload CSV + goal
  → Requirement Understanding Agent (target, task type, objective weights)
  → Planning Agent (one trusted pipeline, informed by similar past runs)
  → deterministic verification + registry resolution
  → Execution Engine (preprocess, tune, train, evaluate, log)
  → Reflection Agent (weakest block) → Decision (accept / refine / replan / stop)
  → final report, saved model, assumptions, run history, optional SHAP
```

Only one clarification can be asked during a run, and only when the target-column confidence is
low. The complete architecture, module inventory, contracts, UI design and dependency map are in
[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md).

## Implementation status

**Phase 1 — core architecture and data contracts.** Phases 0–1 are in place: the reference is
analysed and documented, the skeleton, dependency configuration, virtual environment and test
harness exist, and the foundations are implemented — centralised `config.py`, the Pydantic
contracts in `schemas.py`, dataset meta-features, run state (`graph/state.py`), provenance
metadata, the shared exception hierarchy (`errors.py`) and structured logging.

**Phase 2 — dataset intelligence and profiling.** CSV ingestion (`engine/loader.py`) validates
encodings, delimiters, headers, row widths and size limits; profiling
(`engine/profiling.py`) measures column roles, missingness and cardinality and produces the
reference meta-features `[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]`;
`engine/target_detection.py` ranks preliminary targets; `engine/data_quality.py` finds
missingness, duplicates, imbalance, identifiers, high-cardinality categoricals and suspected
leakage; and `engine/dataset_metadata.py` assembles the JSON-safe metadata the agents read
(never raw rows).

**Phase 3 — component registry and plan verification.** `registry.py` holds the trusted
components the planner may name (two encoders, three scalers, six model families, three tuners
and three feature-engineering steps) with their parameters, and resolves anything unregistered
through fixed per-category fallbacks, recording `{requested, selected, reason}`. `verification.py`
checks a plan against the dataset before execution — target existence and values, task
compatibility, target missingness, parameter validity — and warns about class imbalance, an
excessive feature-to-row ratio, fallbacks and skipped feature-engineering steps. Both are pure
functions of the plan and the data; neither calls an LLM. Multi-objective scoring and the
agent/graph layers follow in later phases, so `uv run neuralpilot` starts the server only once
the web layer exists.

**Phase 4 — ML execution engine.** `engine/` executes a verified plan end to end, with no LLM
involved. `data_loading.py` builds the feature matrix and label-encodes the target while
dropping identifier, free-text, constant and target-copy columns; `splits.py` provides
stratified, random, time and group holdouts plus CV folds drawn from the training rows only,
with recorded integrity checks; `preprocessing.py` imputes, scales and encodes inside the
pipeline so every fitted statistic comes from training rows; `feature_engineering.py` wraps
the registered steps with width guardrails; `model_factory.py` builds the six model families
with fixed seeds and CUDA support for XGBoost/CatBoost (with a CPU retry); `hpo.py` runs
Optuna random/TPE searches within the configured trial and time budget; `training.py`,
`evaluation.py` and `explainability.py` produce CV/holdout metrics, latency and optional SHAP;
`persistence.py` writes the complete fitted pipeline to `runs/models/<run_id>.joblib`; and
`diagnostics.py`/`runner.py` record every stage, fallback and error. Its tests use synthetic
classification and regression datasets and never call an LLM.

**Phase 5 — evaluation, scoring and experiment memory.** `scoring.py` computes the
composite score `w_acc·accuracy_norm + w_lat·(1 − latency_norm) + w_interp·interp_norm`
from measured metrics, latency and the registry's interpretability class, with the weights
normalized from the requirement. `validation/constraints.py` checks hard and soft user
limits (metric floor, latency, train time, model size, interpretability, CV spread) and
records each measured value against its threshold; `validation/report.py` assembles the
`ValidationReport` and the Pareto front. `plateau.py` stops a run when the score gains
under 2% over the last two iterations or the same weakest block repeats without a net
gain. `memory/` keeps one SQLite row per run and one per iteration (meta-features,
plan, model configuration, metrics, composite score, weakest block, decision) and
retrieves the most similar past runs by cosine similarity over the scaled
`[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]` vector — no vector
database. `tracking.py` logs an MLflow parent run per run and a nested child run per
candidate, and a tracking error is recorded instead of failing the run.

**Phase 6 — the four agents.** `llm_langchain.py` is the LangChain transport they
share: `HuggingFaceEndpoint` + `ChatHuggingFace` for Hugging Face Inference Providers
or `ChatNVIDIA` for NVIDIA NIM (hosted or through `NVIDIA_BASE_URL`), selected by
`NEURALPILOT_LLM_SOURCE`. Every call asks for structured output — the provider's own
method when it supports one, otherwise a bounded JSON-repair loop (ask, parse, validate,
send the exact error back once) — validates the reply with the Pydantic schema, retries
transport failures with exponential backoff, and can attach names and redacted ids to
LangSmith when `LANGSMITH_TRACING` is on. `agents/requirement_agent.py` names the
target column, task type and objective weights, and queues exactly one question when
target confidence is below 0.7 (low weight confidence uses the defaults silently).
`agents/planning_agent.py` designs the pipeline from the requirement, dataset
meta-features, similar runs, measured attempts and documentation passages, then checks
every component and parameter against the registry, clamps the trial count, limits
evidence to retrieved passages and, on a refinement, keeps every block except the
reflected one unchanged. `agents/reflection_agent.py` names the weakest block and the
change that should fix it, and a deterministic guard drops any suggestion that cannot
change anything or is already the plan's configuration. `agents/decision_agent.py`
keeps the `accept | refine | replan | stop` contract as a rule table; the iteration cap
and a plateau force `stop`, and an infeasible best attempt is never accepted. The
agents accept a `StructuredCaller`, so the whole suite runs on fake callers with no
token and no network.

**Phase 7 — LangGraph orchestration and autonomous execution.** `graph/` compiles a
LangGraph `StateGraph` whose eighteen nodes implement the workflow one step at a
time: `receive_inputs`, `extract_metadata`, `understand`, `clarify`, `prepare`,
`retrieve_knowledge`, `start_iteration`, `plan`, `verify_plan`, `execute`,
`evaluate`, `score`, `record`, `reflect`, `decide`, `finalize`, `persist` and
`fail`. Every conditional edge is a pure function in `graph/routing.py`,
`graph/decision.py` applies the deterministic guardrails after the Decision
Agent, and `graph/plans.py` digests a resolved plan so the same pipeline is
never executed twice and builds the deterministic fallback plan when planner
attempts are rejected. `graph/context.py` holds the seams a node needs (LLM
caller, experiment store, MLflow tracker, dataset cache, cancellation event) and
`graph/resources.py` re-reads the dataset on resume. Checkpoints go to
`runs/graph.sqlite3` through `SqliteSaver`, one thread per run id, with a
serializer allowlist built from the Pydantic contracts, so a run interrupted by
a crash, a restart or a clarification resumes at its last completed node in any
process. `orchestrator.py` is the public interface — `create_run`,
`run_to_completion`, `apply_clarification`, plus `cancel`, `get_state`,
`iterations` and `report`. Verification failures, execution errors, fallbacks,
agent decisions and every iteration are recorded in state and in the experiment
store; the best completed attempt is kept and its model is saved as
`runs/models/<run_id>.joblib` with the final report in
`runs/reports/<run_id>.json`. The graph only ever runs a plan through
`engine.runner.run_plan`, and the suite drives the whole graph with scripted LLM
callers: acceptance, refinement, replanning, stopping, clarification,
cancellation, verification retries, fallback plans, duplicate plans and recovery.

**Phase 8 — web application.** `web/app.py` serves a single-page console and its JSON
API: CSV upload and validation, run creation, status, execution progress and activity,
clarification, cancellation, retry, the measured final report and the saved model.
`web/manager.py` drives each run in its own background thread over the checkpointed
graph, keeps a separate read-only inspector for polling and records per-run timestamps
so the run rail and wall-clock duration survive a restart. `web/datasets.py` writes
uploads under opaque ids, validates them through the engine's loader and profiles them
for the dataset-information panel. `web/views.py` derives status, progress, the agent
activity feed, metrics and iteration history from checkpointed state only; no value is
invented. The console is dependency-free ES modules (`index.html`, `css/app.css`,
`js/*`) reproducing the reference design: rail with run history, upload and dataset
information, objective and run limits, live progress, agent activity, clarification,
measured performance, iteration history, SHAP explanations, the final report and model
download. Every control calls the API. `tests/web/` covers uploads and rejections, run
creation and limit validation, the full run → report → download path, live progress,
SHAP, clarification, cancellation and retry, all offline.

**Phase 9 — end-to-end audit and hardening.** `tests/e2e/` drives the whole product with a
scripted LLM caller: CSV upload → profiling → requirement → planning → verification →
execution → evaluation → reflection → decision → final report, for both classification and
regression. It covers the edge cases (empty/invalid CSV, missing target, missing values,
imbalance, high cardinality, tiny and large datasets, unsupported components, LLM timeouts,
invalid structured output, training failures, cancellation, interrupted execution and
resume), the reliability invariants (determinism, no target or target-copy leakage, holdout
disjointness, fitted statistics from training rows only, experiment and artifact
persistence, checkpoint recovery, secure file handling, API validation) and performance
budgets. `scripts/audit_performance.py` measures profiling, training, HPO and inference on a
synthetic 5,000-row dataset, and `docs/AUDIT_REPORT.md` records the measured results.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Reference analysis, modules, contracts, storage layout, evaluation protocol |
| [docs/AGENT_WORKFLOW.md](./docs/AGENT_WORKFLOW.md) | The four agents, graph nodes, routing, decision rules and recovery |
| [docs/API.md](./docs/API.md) | Every HTTP endpoint, its payloads, statuses and error envelope |
| [docs/TROUBLESHOOTING.md](./docs/TROUBLESHOOTING.md) | Configuration problems, LLM failures, run recovery, test issues |
| [docs/AUDIT_REPORT.md](./docs/AUDIT_REPORT.md) | Phase 9 audit: scope, measured results, limitations, remaining issues |

## Prerequisites

Install [uv](https://docs.astral.sh/uv/). The project targets Python 3.12 (`requires-python
>=3.12`); `uv sync` provisions it automatically. The agents call an LLM through
[Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) by default,
or NVIDIA NIM when `NEURALPILOT_LLM_SOURCE=nvidia`. A token is required for interactive runs
only; the test suite needs no network and no API key.

## Commands

```bash
# First-time setup: create .venv, install runtime and dev dependencies, write uv.lock.
uv sync

# Configure the LLM: copy the template and fill in a token. The project's .env is
# loaded automatically on startup; real environment variables always win.
cp .env.copy .env

# Run the test suite (no network, no token).
uv run pytest

# Lint and type checks.
uv run ruff check .
uv run mypy

# The end-to-end audit suite (drives the real graph and engine with a scripted LLM).
uv run pytest tests/e2e

# Measure profiling, training, HPO and inference time on a synthetic dataset.
uv run python scripts/audit_performance.py

# Start the app.
uv run neuralpilot
# Open http://127.0.0.1:8000
```

`uv run` uses the project virtual environment; activate it with `source .venv/bin/activate`
(Git Bash) or `.venv\Scripts\activate` (cmd/PowerShell) if you prefer a shell.

## Configuration

`.env.copy` lists every supported variable with its default. The essentials:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | — | Hugging Face token; required for agent calls |
| `HF_MODEL` | `meta-llama/Llama-3.3-70B-Instruct` | Hugging Face model |
| `HF_PROVIDER` | `auto` | Hugging Face inference provider |
| `NEURALPILOT_LLM_SOURCE` | `huggingface` | `huggingface` or `nvidia` |
| `NVIDIA_API_KEY` / `NVIDIA_MODEL` / `NVIDIA_BASE_URL` | — / `meta/llama-3.3-70b-instruct` / — | NVIDIA NIM |
| `NEURALPILOT_LLM_BACKEND` | `langchain` | `langchain` or `hf` (rollback) |
| `NEURALPILOT_HOST` / `NEURALPILOT_PORT` | `127.0.0.1` / `8000` | Web server |
| `NEURALPILOT_MAX_ITERATIONS` | `5` | Maximum refinement iterations |
| `NEURALPILOT_LOG_LEVEL` | `INFO` | Logging level |
| `NEURALPILOT_LOG_JSON` | `off` | Emit one JSON object per log record |
| `NEURALPILOT_RUN_BUDGET_S` | `900` | Wall-clock budget per run |
| `NEURALPILOT_SEED` | `42` | Seed for splits, samplers and estimators |
| `NEURALPILOT_MLFLOW` | `on` | MLflow tracking (`off` disables it) |
| `NEURALPILOT_GPU` | `on` | CUDA for XGBoost/CatBoost where available (`off` forces CPU) |
| `NEURALPILOT_N_JOBS` | `-1` | Threads for fits; `1` gives bitwise-reproducible models |
| `NEURALPILOT_SHAP` | `on` | Permit SHAP explanations (`off` disables them) |

The full table, storage layout and evaluation protocol are documented in
[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md).

## Project layout

```
src/neuralpilot/
  config.py         tunables: paths, weights, thresholds, budgets, .env loading
  schemas.py        Pydantic contracts shared by the agents and the engine
  errors.py         shared exception hierarchy for the documented failure modes
  meta_features.py  dataset meta-features and the safe column summary
  provenance.py     code and library versions recorded with every run
  registry.py       trusted components, parameter rules and deterministic fallbacks
  verification.py   pre-execution plan checks (deterministic, no LLM)
  __init__.py       console entry point, logging configuration (text or JSON)
  agents/           the LLM reasoning steps (requirement, planning, reflection)
  engine/           deterministic execution: loader, profiling, target detection,
                    data quality, dataset metadata, splits, preprocessing, HPO,
                    training, evaluation, explainability, tracking, runner
  graph/            run state; LangGraph orchestration and deterministic decisions
  knowledge/        documentation RAG (ingest, store, retrieve)
  memory/           experiment log, similarity, migrations
  validation/       constraint checks and the validation report
  accounts/         users, sessions, run ownership
  web/              FastAPI app and the vanilla-JS console
tests/              offline pytest suite (engine/, graph/, web/, e2e/, fixtures/)
scripts/            operational scripts (performance audit)
docs/               architecture, agent workflow, API, troubleshooting, audit report
data/               uploaded datasets (git-ignored)
runs/               sqlite stores, models, MLflow, knowledge index (git-ignored)
```

## Author

Kush Yadav — kushyadav0111@gmail.com

## Scope

Deferred by the spec and not part of this rebuild: parallel A/B/C planning, a vector database
for experiment retrieval, web search, cross-iteration ensembling, Pareto optimization and full
retrieval-augmented planning against papers.
