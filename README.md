# Neural Pilot

Neural Pilot is a machine-learning workflow where four LLM agents plan and reason, while a
deterministic Execution Engine performs the actual work. The LLM selects and parametrizes
trusted components from scikit-learn, XGBoost, CatBoost, Optuna, and SHAP; it never writes or
executes code.

The application accepts a CSV dataset and a plain-English prediction goal, then runs this loop:

![Agentic Planning Execution Loop](<media/Agentic Planning Execution Loop.png>)

The complete architecture, agent contracts, deterministic rules, data flow, and deferred scope
are documented in [NeuralPilot-Spec.md](./NeuralPilot-Spec.md). This README is the practical
guide for understanding the product and running it locally.

## What the product does

1. You create an account, upload a CSV, and describe what you want to predict.
2. The Requirement Understanding Agent identifies the target, task type, and objective weights.
3. The Planning Agent proposes one trusted pipeline using dataset metadata, similar past runs, and cited passages from the documentation index.
4. Deterministic verification checks the plan before execution and applies logged fallbacks when needed.
5. The Execution Engine preprocesses data, trains and tunes a model, validates it, and records each step.
6. Reflection and Decision agents either accept the result, refine it, replan it, or stop it.
7. The UI reports the saved model artifact, metrics, assumptions, run history, and optional SHAP explanations.

Only one clarification can be asked during a run, and only when the target-column confidence is low.

## Prerequisites

Install [uv](https://docs.astral.sh/uv/) and use Python supported by the project configuration.
The four agents call an LLM through [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers)
by default, or through [NVIDIA NIM](https://build.nvidia.com) when `NEURALPILOT_LLM_SOURCE=nvidia`.
A Hugging Face token (or an NVIDIA API key for NVIDIA) is required for interactive runs. The test suite does not need a
network connection or an API key.

Building the documentation index (optional, see "Documentation knowledge") needs a network
connection because it fetches the curated pages. A run never needs the network for it.

## Commands

All common setup, startup, debugging, and verification commands are collected here:

```bash
# First-time setup: run from the project directory.
uv sync

# Configure the LLM. The project's .env is loaded automatically on startup,
# so editing it is enough; real environment variables always take precedence.
# Set NEURALPILOT_DOTENV=off to ignore the file.

# Or configure the variables directly instead of using .env.
export HF_TOKEN=hf_...
export HF_MODEL="meta-llama/Llama-3.3-70B-Instruct"  # default
export HF_PROVIDER="auto"                              # default

# Or switch the source to NVIDIA. The agents then use NVIDIA_API_KEY instead of HF_TOKEN.
export NEURALPILOT_LLM_SOURCE=nvidia                   # default: huggingface
export NVIDIA_API_KEY=nvapi-...
export NVIDIA_MODEL="meta/llama-3.3-70b-instruct"      # default
# Optional: point at a self-hosted NIM instead of the hosted endpoint.
export NVIDIA_BASE_URL="http://localhost:8000/v1"

# Normal startup.
uv run neuralpilot
# Open http://127.0.0.1:8000, sign up, upload a CSV, and describe the prediction goal.

# Detailed terminal progress logging.
NEURALPILOT_LOG_LEVEL=DEBUG uv run neuralpilot

# Start on another port when 8000 is already in use.
NEURALPILOT_PORT=8001 uv run neuralpilot
# Open http://127.0.0.1:8001

# Quick smoke run with one orchestration iteration.
NEURALPILOT_MAX_ITERATIONS=1 NEURALPILOT_LOG_LEVEL=INFO uv run neuralpilot

# Build the documentation index the planner reads (optional, needs network).
uv run python -m neuralpilot.knowledge.ingest
# Score retrieval on the labelled queries.
uv run python -m neuralpilot.knowledge.evaluate

# Run the complete test suite. No network or HF_TOKEN is required.
uv run pytest
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | None | Hugging Face access token; required for agent calls |
| `HF_MODEL` | `meta-llama/Llama-3.3-70B-Instruct` | Hugging Face model |
| `HF_PROVIDER` | `auto` | Hugging Face inference provider |
| `NEURALPILOT_LLM_SOURCE` | `huggingface` | Provider the agents call: `huggingface` or `nvidia` |
| `NVIDIA_API_KEY` | None | NVIDIA API key (`nvapi-...`); required when `NEURALPILOT_LLM_SOURCE=nvidia` |
| `NVIDIA_MODEL` | `meta/llama-3.3-70b-instruct` | NVIDIA NIM model used when `NEURALPILOT_LLM_SOURCE=nvidia` |
| `NVIDIA_BASE_URL` | None | Self-hosted NIM endpoint; blank uses `https://integrate.api.nvidia.com/v1` |
| `NEURALPILOT_LLM_BACKEND` | `langchain` | `langchain` (LangChain chat model) or `hf` (original client, rollback only; Hugging Face only) |
| `NEURALPILOT_LLM_STRUCTURED_OUTPUT` | `auto` | `auto` tries the provider's structured output and falls back to JSON repair; `on` or `off` |
| `NEURALPILOT_LLM_STRUCTURED_METHOD` | per source | How structure is requested: `function_calling`, `json_schema`, or `none` (provider decides). Defaults to `function_calling` for `huggingface` and `none` for `nvidia` |
| `NEURALPILOT_LLM_TRANSPORT_RETRIES` | `3` | Retries for a failed LLM transport call before the run records an error |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | `false` / None / `neuralpilot-dev` | Optional LangSmith tracing; payloads are redacted before they are sent |
| `NEURALPILOT_DOTENV` | `on` | `off` ignores the project's `.env`; variables already in the environment always win |
| `NEURALPILOT_HOST` | `127.0.0.1` | Web server host |
| `NEURALPILOT_PORT` | `8000` | Web server port |
| `NEURALPILOT_COOKIE_SECURE` | `0` | `1` marks the session cookie `Secure`; use it behind HTTPS |
| `NEURALPILOT_MAX_ITERATIONS` | `5` | Default maximum refinement iterations; the new-run form lets the user pick 2 to 10 per run |
| `NEURALPILOT_LOG_LEVEL` | `INFO` | Logging level, such as `INFO` or `DEBUG` |
| `NEURALPILOT_RUN_BUDGET_S` | `900` | Default wall-clock budget per run; the form lets the user pick 15 to 120 minutes per run. The best attempt so far is kept when it runs out |
| `NEURALPILOT_SEED` | `42` | Seed for splits, samplers and estimators |
| `NEURALPILOT_HPO_MAX_TRIALS` | `50` | Cap on Optuna trials per attempt (larger plan values are clamped) |
| `NEURALPILOT_HPO_TIMEOUT_S` | `300` | Optuna timeout per attempt |
| `NEURALPILOT_HPO_MAX_ROWS` | `50000` | Training rows used for tuning/CV on large data; the final fit uses all of them |
| `NEURALPILOT_MAX_ROWS` / `NEURALPILOT_MAX_COLS` | `2000000` / `500` | Upload size limits |
| `NEURALPILOT_LEAKAGE_ACTION` | `drop` | `drop` excludes columns that predict the target on their own; `warn` only reports them |
| `NEURALPILOT_LATENCY_REFERENCE_MS_PER_1K` | `100` | Reference latency that maps measured latency to the 0-1 latency score; keeps the score comparable across runs |
| `NEURALPILOT_MIN_SIMILARITY` | `0.5` | Past experiments less similar than this are not shown to the planner |
| `NEURALPILOT_MAX_CANDIDATES` | `3` | Plans measured per iteration: the planner's plan plus deterministic challengers (set `1` for planner-only) |
| `NEURALPILOT_RAG` | `on` | `off` hides the documentation index from the planner; runs behave as if no index was built |
| `NEURALPILOT_MLFLOW` | `on` | Log every attempt and the final model to MLflow (`off` disables it) |
| `MLFLOW_TRACKING_URI` | `sqlite:///runs/mlflow.db` | MLflow tracking store; view with `mlflow ui --backend-store-uri <uri>` |
| `NEURALPILOT_MLFLOW_ARTIFACTS` | `runs/mlartifacts` | Artifact root for MLflow |

### Accounts and run history

The web page asks for a sign-up before a run. An email address and a password of at least 8
characters are enough. Passwords are stored as scrypt hashes, and a login sets an HTTP-only
session cookie that lasts 7 days. The browser never sees the session token: the server stores
only its hash.

Each run belongs to the account that started it. `GET /api/runs` lists only that user's runs, and
run routes answer 404 for a run owned by another user. Once a run finishes, the page reads its
report from the experiment store, so a run can be reopened after a server restart. A run that
was still active when the server stopped is shown as `interrupted`. `POST /api/runs/{run_id}/retry`
starts a new run from the same upload and goal after a failure. The auth routes are
`POST /api/auth/signup`, `POST /api/auth/login`, `POST /api/auth/logout` and `GET /api/auth/me`.

### Documentation knowledge

The planner can read short passages from curated library documentation. The pages are listed in
`knowledge_sources/*.yaml`: each entry names its URL, the registry components it explains, the
task types it applies to, and a trust level. `python -m neuralpilot.knowledge.ingest` fetches
those pages, splits them into passages, adds one card per registry component, and writes the
index to `runs/knowledge/chroma` (Chroma vector store). Re-running it is safe: passage ids are
content hashes.

During a run the index is only read. The planner gets up to six passages that fit the task and
name only components the registry still has. A plan may cite passage ids; an id that was not
retrieved for that run is dropped from the plan and listed as a warning. Without a built index,
or with `NEURALPILOT_RAG=off`, the planner gets no passages and the run is unchanged.
`python -m neuralpilot.knowledge.evaluate` scores retrieval on labelled queries and reports
recall@5 and MRR.

### Evaluation protocol

Each run makes one stratified (classification) or random (regression) holdout split, or a
time/group split when the goal asks for one. Every plan is measured by cross-validation on
the training part only, using a single primary metric (`f1_weighted`, `f1_macro` for
imbalanced targets, or `r2`) for tuning, selection and reporting. The best attempt across
iterations is finalized and scored once on the holdout. Identifier, constant, raw timestamp
and free-text columns, and columns that predict the target almost perfectly on their own, are
excluded from the features and listed in the report's assumptions. Plans already tried in a
run are not repeated. `POST /api/runs/{run_id}/cancel` stops a run after the current trial and
keeps its best attempt.

Each iteration measures the planner's plan and up to two deterministic challengers: an
interpretable baseline, a family suited to the data size, and the plan of a similar past run
(as a warm start only). Components the registry cannot use are replaced by a ranked
alternative, and every substitution is recorded in the report. The user's hard constraints
(for example a latency limit, or "must be interpretable") are checked on measured values; a
feasible attempt always beats an infeasible one, and the report shows the constraint table, the
Pareto front and, when nothing is feasible, the closest attempt for each violated limit.

The new-run form lets the user set the time limit and the iteration cap for that run. The web
page shows the current task while a run is active. The terminal logs each phase, iteration,
verification retry, and tuning trial. A complete plan, training, validation, reflection, and
decision cycle advances the iteration counter.

### GPU training

GPU mode is automatic by default when calling `run_pipeline` or `engine.run_attempt`: if `nvidia-smi` reports an
available NVIDIA GPU, XGBoost and CatBoost training and tuning use CUDA. Scikit-learn model
families continue to use CPU because they do not provide CUDA implementations. Callers can
override this with `use_gpu=False` or request it explicitly with `use_gpu=True`; an explicit
request falls back to CPU and records the reason in the run fallbacks when no GPU is available.
The selected device is recorded in the model-family diagnostics.

### Orchestration and tracing

The run loop is a LangGraph `StateGraph` (`graph/`). Each step is a node; routing between
them is a set of plain functions in `graph/routing.py`. Graph state is checkpointed after
every node in `runs/graph.sqlite3` (one thread per run id), which is what lets the run pause
for the clarifying question and continue from the last finished step after a crash. LLM
calls go through a LangChain chat model with transport retries and a JSON-repair fallback.
With `LANGSMITH_TRACING=true`, each run is one LangSmith trace with a span per graph node,
agent and LLM call; field names like `df`/`rows`/`api_key`, tabular data, SHAP feature names
and secret values are masked before anything is sent.

With `NEURALPILOT_MLFLOW=on` (default), each run is one MLflow parent run with its holdout
metrics and final model, and each candidate attempt is a child run with its parameters and
cross-validated metrics (`cv_*`). Tracking errors are logged and never fail a run.

Generated files are written under the project root: uploaded CSVs go to `data/`, the
SQLite experiment log is `runs/experiments.sqlite3`, accounts, sessions and run ownership are
in `runs/accounts.sqlite3`, graph checkpoints are in `runs/graph.sqlite3`, the documentation
index is in `runs/knowledge/chroma`, final model artifacts are saved as
`runs/models/<run_id>.joblib`, and MLflow's store and artifacts are in `runs/mlflow.db` and
`runs/mlartifacts/`.

## Project layout

```
src/neuralpilot/
  __init__.py       `neuralpilot` entry point: logging, settings summary, uvicorn server
  config.py         tunables (default weights, thresholds, plateau/iteration limits, env vars, .env loader)
  meta_features.py  dataset meta-feature extraction (shared by agents + retrieval)
  registry.py       component registry and deterministic fallback
  verification.py   deterministic plan verification
  plan_resolution.py  maps a plan onto usable registry components, records each substitution
  candidates.py     deterministic challenger plans measured next to the planner's plan
  reflection_guard.py  checks reflection claims and suggestions before the graph routes on them
  engine/           execution engine: loader, splits, preprocessing, feature_engineering,
                    model_factory, hpo, training, evaluation, explainability, tracking, runner
  execution.py      run_pipeline(): one-call compatibility wrapper over engine/
  profiling.py      column roles (id/constant/datetime/text) and single-feature leakage scan
  provenance.py     code version and library versions recorded with each run
  scoring.py        weighted multi-objective validation
  plateau.py        deterministic plateau detection
  validation/       hard-constraint checks, Pareto front and per-run validation report
  repository.py     SQLite experiment log and nearest-neighbor retrieval
  memory/           experiment store, similarity and schema migrations
  knowledge/        documentation index: sources, fetch, chunks, Chroma store, ingest, retrieve, evaluate
  accounts/         users, scrypt password hashing, sessions and run ownership
  llm_client.py     LLMClient protocol, original Hugging Face client, default-client selection
  langchain_llm.py  LangChain client (Hugging Face or NVIDIA): structured output, JSON repair, transport backoff
  observability.py  LangSmith tracing setup and payload redaction
  selection.py      best-attempt rule and deterministic next-untried-plan fallback
  reporting.py      final report and experiment records built from graph state
  schemas.py        shared Pydantic contracts for agent I/O and execution results
  agents/           the requirement, planning and reflection LLM agents
  graph/            LangGraph orchestration: state, nodes, routing, decision, build (checkpointer)
  orchestrator.py   façade over the graph: create_run, run_to_completion, apply_clarification
  web/              sign-in, upload, clarification, progress, history and report UI
                    (app.py, auth.py, history.py, static/index.html, static/css, static/js)
```

Other folders: `knowledge_sources/` holds the curated documentation sources, `media/` the logo
and diagrams, `archive/` the sample dataset, `scripts/` helper scripts, and `langflow_benchmark/`
a separate harness that compares NeuralPilot with a Langflow agent (see its own README).

## Reading path for the code

If you are learning the project structure, read it in the same order the run executes:

1. `schemas.py`, `config.py`, and `meta_features.py` define the contracts, defaults, and dataset summaries.
2. `agents/requirement_agent.py`, `planning_agent.py`, and `reflection_agent.py` define the LLM-only reasoning steps; `graph/decision.py` applies the decision rules.
3. `registry.py`, `verification.py`, `plan_resolution.py`, `profiling.py`, `engine/`, `validation/`, `scoring.py`, and `plateau.py` implement deterministic behavior (`engine/runner.py` shows how the engine pieces fit together).
4. `repository.py` and `memory/` store and retrieve previous experiments; `knowledge/` retrieves documentation passages.
5. `orchestrator.py` is the entry point for a run; `graph/routing.py` shows the whole control flow at a glance and `graph/nodes.py` has one function per step.
6. `web/app.py`, `web/auth.py`, and `web/history.py` serve the API; `web/static/index.html` and `web/static/js/` are the page.

## Scope and technical reference

Read [NeuralPilot-Spec.md](./NeuralPilot-Spec.md) to learn the complete project structure and
internal workings: the four agent contracts, execution boundaries, verification rules, fallback
behavior, scoring, plateau detection, experiment retrieval, orchestration flow, and build order.
It also records what is explicitly deferred, including multi-strategy parallel planning, web
search, and cross-iteration ensembling. Items the first version deferred that now exist, such as
the vector index and documentation retrieval, are in `knowledge/` and `accounts/`.
