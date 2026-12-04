# Neural Pilot — Architecture Reference

Rebuild of the reference project [`Pawan4356/NEURAL-PILOT`](https://github.com/Pawan4356/NEURAL-PILOT)
(default branch `main`, 34 commits, 2026-08-11 → 2026-10-26). This document is the Phase 0
analysis: architecture, modules, contracts, execution workflow, UI design and dependencies as
they exist in the reference. It is the map every later phase implements against.

**Guiding principle:** agents think, the execution engine works. The LLM never writes or
executes code; it only selects and parametrizes trusted components from scikit-learn,
XGBoost, CatBoost, Optuna and SHAP. All execution is deterministic, local and logged.

## 1. Verified reference metrics

| Item | Value |
| --- | --- |
| Python source | 9,744 lines across 70 modules under `src/neuralpilot/` |
| Tests | 4,878 lines, 29 modules under `tests/` (no network, no API key) |
| Python | `>=3.12`, `.python-version` = `3.12` |
| Build backend | `uv_build` (`>=0.11.16,<0.12.0`), package installed in editable mode by `uv sync` |
| Entry point | `neuralpilot = "neuralpilot:main"` → uvicorn on `127.0.0.1:8000` |
| Runtime stores | `runs/experiments.sqlite3`, `runs/graph.sqlite3`, `runs/accounts.sqlite3`, `runs/models/`, `runs/mlflow.db`, `runs/mlartifacts/`, `runs/knowledge/` |
| Reference docs | `README.md`, `NeuralPilot-Spec.md`, `NeuralPilot-Audit-and-Roadmap.md`, `Reference-UI.html` |

## 2. Layers

```
                 ┌──────────────────────────────────────────────┐
  Browser  ────► │ web/  FastAPI app + vanilla ES-module console│
                 └───────────────────┬──────────────────────────┘
                                     │ create_run / run_to_completion / cancel
                 ┌───────────────────▼──────────────────────────┐
                 │ orchestrator.py  façade over the graph        │
                 └───────────────────┬──────────────────────────┘
                                     │
   ┌─────────────────────────────────▼───────────────────────────────────┐
   │ graph/  LangGraph StateGraph: nodes + pure routers + SQLite checkpointer │
   │ understand · clarify · prepare · retrieve_knowledge · start_iteration    │
   │ plan · resolve_plan · execute · reflect · decide · finalize · persist    │
   └───────┬───────────────────┬──────────────────────┬────────────────────┘
           │                   │                      │
   ┌───────▼────────┐  ┌───────▼─────────┐  ┌─────────▼──────────┐
   │ agents/        │  │ engine/         │  │ knowledge/ memory/ │
   │ LLM reasoning  │  │ deterministic   │  │ RAG + experiments  │
   │ (3 LLM calls)  │  │ execution       │  │ SQLite + Chroma    │
   └───────┬────────┘  └───────┬─────────┘  └─────────┬──────────┘
           │                   │                      │
   llm_client / langchain_llm   registry · verification · scoring · plateau
                                profiling · selection · candidates · plan_resolution
                                validation · reporting · provenance
```

Determinism boundary: everything under `agents/` may call an LLM; everything else is pure
Python over measured values.

## 3. Execution workflow

### 3.1 Run creation

`orchestrator.create_run(path, name, goal)` loads the uploaded CSV through `engine/loader.py`,
builds the initial `NPState` (run id, dataset fingerprint, goal, seed, budget, iteration cap)
and returns it. The web app starts a background thread that calls `run_to_completion`.

### 3.2 Graph nodes

| Node | Responsibility |
| --- | --- |
| `understand` | Requirement Understanding Agent → `RequirementSpec`; low target confidence sets `clarification_question` |
| `clarify` | Validates the user's answer against dataset columns (`apply_clarification_answer`); re-asks up to `MAX_CLARIFICATION_ROUNDS` (2), then fails |
| `prepare` | Deterministic: column roles, leakage scan, holdout split, primary metric, meta-features, budget start |
| `retrieve_knowledge` | Similar past experiments (SQLite cosine) + documentation passages (RAG); may be empty |
| `start_iteration` | Increments the iteration counter, resets per-iteration planning fields, checks budget/cancel/iteration guardrails |
| `plan` | Planning Agent (refine: revise only the reflected block) → `PlanSpec` |
| `resolve_plan` | Verification + registry resolution + duplicate-signature rejection; retried up to `MAX_PLAN_ATTEMPTS` (3) |
| `execute` | Engine runs the planner's plan plus deterministic challengers; `ValidationReport` per candidate |
| `reflect` | Reflection Agent → weakest block and proposed change |
| `decide` | Deterministic decision rules → `DecisionOutput` |
| `finalize` | Builds the final report, saves the chosen pipeline to `runs/models/<run_id>.joblib` |
| `persist` | Writes the experiment record, closes MLflow parent run |
| `fail` | Records the error and status; keeps the best attempt when there is one |

Every node is wrapped by `graph/build.py:guarded`, which converts an unexpected exception into
`{"error", "failed_node"}`; routers send any state with `error` to `fail`.

### 3.3 Routing

`graph/routing.py` holds pure functions of state (no LLM, no data):

```
START → understand ─┬→ clarify ─┬→ prepare → retrieve_knowledge → start_iteration
                    │           └→ clarify (invalid answer, bounded)
                    └→ prepare
start_iteration ─┬→ plan → resolve_plan ─┬→ execute → reflect → decide
                 ├→ finalize             ├→ plan (retry)
                 └→ fail                 └→ finalize | fail
decide ─┬→ start_iteration (refine / replan)
        └→ finalize → persist → END
fail → END
```

`after_*` routers check `state["error"]` first. `after_start_iteration` and
`after_resolve_plan` honour a forced stop and finalize the best attempt. `recursion_limit()`
computes a hard upper bound (`4 + 2*MAX_PLAN_ATTEMPTS` per iteration plus setup) so a routing
bug cannot loop forever.

### 3.4 State and checkpoints

`graph/state.py:NPState` is a `TypedDict` of primitives, dicts and Pydantic models only —
DataFrames, splits and fitted pipelines stay in `graph/resources.py`, keyed by dataset
fingerprint or run id. Lists appended across iterations (`attempts`, `score_history`,
`weakest_block_history`, `iteration_logs`, `unsupported_recommendations`) use
`Annotated[list, operator.add]`. `CHECKPOINT_TYPES` lists the models msgpack may rebuild.

The graph is compiled with `SqliteSaver` at `config.GRAPH_DB_PATH` (`runs/graph.sqlite3`),
one thread per `run_id`. `interrupt()` at the clarification step is what lets a run pause and
resume after a crash or a restart.

### 3.5 One iteration's measurement

`engine/runner.py`:

```
prepare_dataset   once    profile → split → leakage scan → primary metric
run_attempt       per plan  preprocess → FE → HPO (CV on train) → CV summary
                            → fit on train → latency (1,000 rows, 3 repeats)
holdout_evaluate  once    score the chosen pipeline on the untouched holdout
```

A complete plan → training → validation → reflection → decision cycle advances the iteration
counter. The holdout is scored once, on the best attempt.

## 4. The four-agent architecture

The spec names four agents. In the reference code three are LLM calls and the fourth (Decision)
was converted to a deterministic rule table in Phase 9 of the roadmap, keeping the same output
contract and guardrails. This is the implemented architecture and the rebuild follows it.

### 4.1 Requirement Understanding Agent (`agents/requirement_agent.py`)

Input: raw goal text + dataset meta-features (column names, dtypes, counts — never raw rows).
Output `RequirementSpec`:

- `target_column`, `target_confidence` (0–1)
- `problem_type`: `classification | regression`
- `constraint_weights`: `{accuracy: 0.7, latency: 0.15, interpretability: 0.15}` unless the goal
  states a priority; `weight_confidence`
- `assumptions`, optional `primary_metric`, `time_column`, `group_column`
- `constraints[]`: `min_primary_metric`, `max_latency_ms_per_1k`, `max_train_seconds`,
  `max_model_mb`, `interpretability` (`glass_box | explainable`), `max_cv_std`

Clarification rule: if `target_confidence < 0.7` the agent must ask one question, relayed by
the UI. If `weight_confidence < 0.7` it does **not** ask; defaults are used and the assumption
is reported. Unsupported constraints are dropped and noted in `assumptions`.

### 4.2 Planning Agent (`agents/planning_agent.py`)

Input: requirement spec, meta-features, top-k similar past experiments, previous attempts,
unsupported-component recommendations, optional documentation passages.
Output `PlanSpec`: preprocessing steps (category `encoder | scaler`, component, params,
rationale), feature-engineering steps, model family, tuning strategy, each with a one-line
rationale. On refine it revises only the reflected block and keeps the rest fixed.

### 4.3 Reflection Agent (`agents/reflection_agent.py`)

Input: the `ValidationReport` (metrics, latency, per-block diagnostics, constraint results).
Output `ReflectionOutput`: `weakest_block` (`preprocessing | feature_engineering |
model_family | hyperparameters`), a proposed action, rationale. `reflection_guard.py` strips
proposals that cannot change anything (e.g. re-tuning a `NoTuning` plan) so the decision step
never loops on an untried-looking change that is already tried.

### 4.4 Decision Agent → deterministic rules (`graph/decision.py`)

`decide_route()` returns `DecisionOutput(decision, rationale, forced)`. First rule that
applies wins:

1. cancelled by the user → `stop` (forced)
2. compute budget exhausted → `stop` (forced)
3. `iteration >= max_iterations` → `stop` (forced)
4. best attempt feasible, ≥2 iterations done, and nothing proposed or last gain below the
   plateau threshold → `accept`
5. plateau on score or weakest block → `stop` (forced)
6. reflection proposed a change → `refine`
7. otherwise → `replan`

An infeasible best attempt is never accepted.

## 5. Deterministic layer

### 5.1 Component registry (`registry.py`)

Categories and implemented names:

| Category | Names |
| --- | --- |
| `encoder` | `OneHotEncoder`, `OrdinalEncoder` |
| `scaler` | `MinMaxScaler`, `RobustScaler`, `StandardScaler` |
| `model_family` | `CatBoost`, `DecisionTree`, `GradientBoosting`, `LinearModel`, `RandomForest`, `XGBoost` |
| `tuner` | `NoTuning`, `OptunaRandom`, `OptunaTPE` |

Fallback is a fixed decision tree per category, never similarity search: unsupported encoder →
`OrdinalEncoder` for cardinality ≤ 10 else `OneHotEncoder`; scaler → `StandardScaler`; model →
`RandomForest` (classifier or regressor by task); tuner → `OptunaRandom`. Each fallback is
logged as `{requested, used, reason}`. Feature engineering has its own small registry
(`PolynomialFeatures`, `SelectKBest`, `PCA`); unknown steps are skipped with a diagnostic.

### 5.2 Plan verification (`verification.py`)

Runs before every execution, all checks hardcoded: target exists; target has ≥2 classes
(classification) or is numeric (regression); class imbalance ratio warning (implemented
threshold 8:1); `n_features > n_rows/10` warning; target missing values block above 70%;
component names must resolve (fallback, not rejection). Warnings are recorded on the plan.

### 5.3 Plan resolution (`plan_resolution.py`)

Exact name or registered alias is used as is; otherwise a ranked alternative is substituted
and recorded as `UnsupportedRecommendation`. A substitution that would change the task is
refused and the plan is rejected with an actionable message. Pure and deterministic.

### 5.4 Candidate generation (`candidates.py`)

Each iteration measures the planner's plan plus up to `MAX_CANDIDATES - 1` (default 2)
challengers: `baseline` (interpretable), `profile` (family suited to data size), `memory`
(warm start from a similar run). Signatures already executed in the run are skipped, glass-box
constraints are respected, and the iteration's HPO budget is shared
(`MIN_TRIALS_PER_CANDIDATE = 5`, `CHALLENGER_MIN_BUDGET_S = 30`).

### 5.5 Multi-objective scoring (`scoring.py`)

```
score = w_acc·accuracy_norm + w_lat·(1 − latency_norm) + w_interp·interp_norm
```

Weights are normalized from the requirement. Latency is ms per 1,000 predicted rows against a
fixed reference (100 ms), so scores are comparable across iterations and runs.

Interpretability lookup: `linear 1.0`, `tree 1.0`, `random_forest 0.6`, `gbm 0.6`,
`hist_gbm 0.6`, `extra_trees 0.6`, `xgboost 0.4`, `catboost 0.4`, `deep 0.1`. Glass-box
classes for constraints are `linear` and `tree`.

Classification metrics: accuracy, balanced accuracy, weighted/macro F1, ROC AUC. Regression:
R², RMSE, MAE. The primary metric is resolved deterministically (`f1_weighted`, `f1_macro`
for imbalanced targets, or `r2`) and used for tuning, selection and reporting.

### 5.6 Plateau detection (`plateau.py`)

Plateau is true when the composite score gains < 2% over the last 2 iterations, or the same
weakest block appears twice with no net gain. The decision step then forces `stop`.

### 5.7 Constraints (`validation/`)

Hard constraints decide feasibility; soft ones are reported. The report shows the constraint
table, the Pareto front over measured attempts and, when nothing is feasible, the closest
attempt per violated limit. A feasible attempt always beats an infeasible one.

## 6. Knowledge and memory

| Path | Purpose |
| --- | --- |
| `runs/experiments.sqlite3` | `ExperimentRepository`: per-run meta-features, plan, scores, weakest-block history, final decision (`repository.py` re-exports `memory/`) |
| `runs/graph.sqlite3` | LangGraph checkpoints |
| `runs/accounts.sqlite3` | Users, sessions, run ownership |
| `runs/models/<run_id>.joblib` | Accepted/stopped final pipeline |
| `runs/mlflow.db`, `runs/mlartifacts/` | MLflow parent run per run, child run per candidate |
| `runs/knowledge/` | Chroma index built offline from `knowledge_sources/*.yaml` |
| `data/` | Uploaded CSVs |

Retrieval: cosine similarity over the hand-built vector
`[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]`, filtered by
`MIN_SIMILARITY` (0.5), top-3. Interface seam: `retrieve_similar_experiments(meta_features, k)`.
Documentation RAG is separate: templated dataset description → nearest chunks → filtered by
task type and by whether the named components still exist in the registry → at most 6 passages.
Runs without an index behave exactly as before.

Observability: optional LangSmith tracing (`LANGSMITH_TRACING`, redacted payloads, one trace per
run, a span per node/agent/LLM call) and MLflow tracking that is wrapped so a tracking error is
logged and never fails a run.

## 7. Shared contracts (`schemas.py`)

Pydantic v2 models, used as the structured-output schemas for the agents and as the persisted
shapes: `Constraint`, `ConstraintResult`, `ConstraintWeights`, `RequirementSpec`,
`PreprocessingStep`, `FeatureEngineeringStep`, `TuningStrategy`, `PlanSpec`, `CandidatePlan`,
`UnsupportedRecommendation`, `VerificationResult`, `BlockDiagnostics`, `SplitSpec`,
`MetricSummary`, `ResourceUsage`, `AttemptResult`, `ExecutionResult`, `AttemptSummary`,
`ValidationReport`, `ReflectionSuggestion`, `ReflectionOutput`, `DecisionOutput`,
`IterationLog`, `BestAttempt`.

The persisted final report is formalised as `FinalReport` with its nested `TuningBlock`,
`RunHistoryEntry` and `ReproducibilityBlock`, using exactly the keys
`reporting.build_final_report` produces. `errors.py` collects the exception family the phases
raise (`DatasetLoadError`, `InvalidTargetError`, `InvalidPlanError`,
`UnsupportedComponentError`, `ExecutionError`/`TrainingError` and the `LLMError` group); each
also keeps the builtin it replaced.

Enumerations: `ProblemType`, `PrimaryMetric`, `SplitStrategy`, `WeakestBlock`, `Decision`,
`ConstraintName`, `CandidateSource`.

## 8. Web application and UI

### 8.1 Server

FastAPI app in `web/app.py` (356 lines), static files served through a `StaticFiles` subclass
with versioned asset URLs (`/assets/{version}/{path}`, version = content hash) so browsers never
serve stale CSS/JS. Routes:

- `GET /` → `static/index.html`
- `GET /api/config` → runtime limits for the form (budget range, iteration range, split, model)
- `GET /api/runs`, `POST /api/runs`, `GET /api/runs/{id}`
- `POST /api/runs/{id}/clarify`, `POST /api/runs/{id}/retry`, `POST /api/runs/{id}/cancel`
- `GET /api/runs/{id}/model`
- `GET /logo.svg`, `GET /favicon.svg` (theme-aware)
- auth router (`web/auth.py`): `/signup`, `/login`, `/logout`, `/me`

Runs execute in a background thread per run; polling `GET /api/runs/{id}` returns a serialized
state (status, iteration, activity feed, report). Every run endpoint resolves ownership through
`_owned_run()` — UI visibility is never the access control.

### 8.2 Screens

Single page, no framework, `index.html` (850 lines): an SVG icon sprite, then

1. **Sign-in / sign-up** split screen — logo, `Sign in to Neural<i>Pilot</i>`, email/password,
   inline error, password reveal, toggle to sign up.
2. **App shell** — a left rail with brand, primary `New run` button, the user's run list and
   account/avatar footer; a top bar with breadcrumb, theme toggle and the active model chip;
   a `main.stage` that swaps screens (`data-screen="new"`, `data-screen="run"`).
3. **New run** — drag-and-drop CSV, dataset summary chips, goal textarea, time-budget and
   iteration steppers, start button.
4. **Run** — run id, live status chip, agent activity feed (timeline of phases and decisions),
   iteration/state/score stats, chart of composite score by iteration, clarification card when
   the run pauses, and the final report: model family, composite score, metrics, constraint
   table, Pareto front, assumptions, saved-model download, and the report as plain text.

### 8.3 Visual design

Tokens live at the top of `static/css/app.css` (624 lines) and are taken from the logo.

| Token | Light | Dark |
| --- | --- | --- |
| `--paper` | `#F4F6FA` | `#0C101B` |
| `--surface` | `#FFFFFF` | `#141A29` |
| `--sunk` | `#EBEFF6` | `#1A2133` |
| `--line` | `#DCE1EC` | `#262E45` |
| `--ink` / `--ink-2` / `--ink-3` | `#121726` / `#4B5470` / `#6F7893` | `#E9ECF5` / `#AAB2C9` / `#7C85A0` |
| `--blue` | `#3A78CD` | `#5B9AEB` |
| `--go` / `--warn` / `--stop` | `#1B8A5F` / `#9A6208` / `#B8384C` | `#4CC38A` / `#E3A83F` / `#F08294` |

Typography: `Bricolage Grotesque` (headings), `Hanken Grotesk` (body 15px/1.55),
`JetBrains Mono` (ids, metrics). Radii 16/10/6 px, one motion scale (120/160/220 ms, single
ease-out), tabular numerals for metrics, hidden scrollbars, focus-visible ring in brand blue.
Theme is stored in `localStorage` (`neuralpilot-theme`) with `data-theme` on `<html>`.

`Reference-UI.html` is the earlier standalone mock (Inter/JetBrains Mono, amber accent,
`#12151A` dark background, 1100px wrap) that the final redesign superseded; it still documents
the intended information architecture: configure run → agent activity feed → final report.

### 8.4 Front-end modules

| Module | Responsibility |
| --- | --- |
| `app.js` | boot: config, auth, history, run screen |
| `api.js` | fetch wrappers, `SIGNED_OUT_EVENT` on 401 |
| `auth.js` | sign-in/up form, validation, session |
| `shell.js` | rail/bar/stage visibility, breadcrumb, mobile rail |
| `state.js` | shared client state, polling handle |
| `runs.js` | create run, poll, clarify, retry, cancel, form limits |
| `history.js` | rail run list, selection |
| `renderers.js` | activity feed and live run rendering |
| `report.js` / `report-text.js` | final report screen and its plain-text form |
| `chart.js` | SVG composite-score-by-iteration chart |
| `format.js` | metric/second/feature formatting, suspicious-score rule |
| `dom.js` | element lookup with named errors, escaping |
| `theme.js` | theme toggle and reveal animation |
| `avatar.js` | deterministic per-account avatar hue |
| `route-loop.js` | decorative sign-in diagram animation |

## 9. Configuration

`config.py` loads the project `.env` at import (real environment wins; `NEURALPILOT_DOTENV=off`
disables it), creates `data/` and `runs/`, and exposes every tunable: default weights,
confidence thresholds, verification ratios, interpretability table, plateau settings,
iteration/budget caps, loading limits, profiling/leakage, evaluation protocol, compute budgets,
retrieval, graph paths, candidates, MLflow, RAG and LLM transport.

| Variable | Default | Purpose |
| --- | --- | --- |
| `HF_TOKEN` | — | Hugging Face token; required for agent calls |
| `HF_MODEL` | `meta-llama/Llama-3.3-70B-Instruct` | Hugging Face model |
| `HF_PROVIDER` | `auto` | Hugging Face inference provider |
| `NEURALPILOT_LLM_SOURCE` | `huggingface` | `huggingface` or `nvidia` |
| `NVIDIA_API_KEY` | — | NVIDIA NIM key (`nvapi-...`) |
| `NVIDIA_MODEL` | `meta/llama-3.3-70b-instruct` | NVIDIA model |
| `NVIDIA_BASE_URL` | — | Self-hosted NIM; blank = hosted endpoint |
| `NEURALPILOT_LLM_BACKEND` | `langchain` | `langchain` or `hf` (rollback) |
| `NEURALPILOT_LLM_STRUCTURED_OUTPUT` | `auto` | Provider structured output with JSON-repair fallback |
| `NEURALPILOT_LLM_STRUCTURED_METHOD` | per source | `function_calling`, `json_schema`, `none` |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` / `LANGSMITH_PROJECT` | `false` / — / `neuralpilot-dev` | Optional tracing (payloads redacted) |
| `NEURALPILOT_DOTENV` | `on` | `off` ignores `.env` |
| `NEURALPILOT_HOST` / `NEURALPILOT_PORT` | `127.0.0.1` / `8000` | Web server |
| `NEURALPILOT_MAX_ITERATIONS` | `5` | Refinement iterations |
| `NEURALPILOT_LOG_LEVEL` | `INFO` | Logging level |
| `NEURALPILOT_RUN_BUDGET_S` | `900` | Wall-clock budget per run |
| `NEURALPILOT_SEED` | `42` | Splits, samplers, estimators |
| `NEURALPILOT_HPO_MAX_TRIALS` / `_TIMEOUT_S` / `_MAX_ROWS` | `50` / `300` / `50000` | Tuning budget |
| `NEURALPILOT_MAX_ROWS` / `_MAX_COLS` | `2000000` / `500` | Upload limits |
| `NEURALPILOT_LEAKAGE_ACTION` | `drop` | `drop` or `warn` |
| `NEURALPILOT_MIN_SIMILARITY` | `0.5` | Past-experiment filter |
| `NEURALPILOT_MAX_CANDIDATES` | `3` | Plans measured per iteration |
| `NEURALPILOT_MLFLOW` | `on` | MLflow logging |
| `MLFLOW_TRACKING_URI` | `sqlite:///runs/mlflow.db` | MLflow store |
| `NEURALPILOT_MLFLOW_ARTIFACTS` | `runs/mlartifacts` | MLflow artifacts |

Also read by the code but not in `.env.copy`: `NEURALPILOT_COOKIE_SECURE`, `NEURALPILOT_RAG`,
`NEURALPILOT_LATENCY_REFERENCE_MS_PER_1K`, `NEURALPILOT_LLM_TRANSPORT_RETRIES`.

No `.env` is required for tests: `tests/conftest.py` sets `NEURALPILOT_DOTENV=off` before
importing `neuralpilot.config` and asserts nothing was loaded.

## 10. Dependencies

| Group | Packages |
| --- | --- |
| ML core | `scikit-learn>=1.9.0`, `xgboost>=3.4.0`, `catboost>=1.2.10`, `optuna>=4.9.0`, `shap>=0.52.0`, `numpy<2.5`, `pandas>=3.0.5` |
| Agents / orchestration | `langgraph>=1.2`, `langgraph-checkpoint-sqlite>=3.0`, `langchain-core>=1.4.7`, `langchain-huggingface>=1.2.3`, `langchain-nvidia-ai-endpoints>=1.5.0`, `huggingface-hub>=1.27.0`, `langsmith>=0.4` |
| Tracking / RAG | `mlflow>=3.17.2`, `chromadb>=1.5.9` |
| Web | `fastapi>=0.141.1`, `uvicorn[standard]>=0.52.1`, `jinja2>=3.1.6`, `python-multipart>=0.0.32` |
| Contracts / config | `pydantic>=2.13.4`, `pyyaml>=6.0.3` |
| Build | `uv_build>=0.11.16,<0.12.0` |
| Dev | `pytest>=9.1.1`, `ruff` (rebuild tooling; not in the reference) |

`numpy<2.5` is a real compatibility bound: SHAP, CatBoost and XGBoost wheels must agree on the
NumPy ABI, so the ceiling is part of the dependency contract. Exact resolved versions are
pinned in `uv.lock`.

## 11. Test architecture

`uv run pytest` runs offline. Layout:

- `tests/conftest.py` — disables `.env`, redirects every runtime store to `tmp_path`, disables
  MLflow, resets the cached LLM client.
- `tests/test_*.py` — one module per concern: agents (fake LLM), verification, registry,
  plan resolution, scoring, plateau, repository/memory, constraints, candidates/ diversity,
  loader encodings, execution, orchestrator (incl. loop), decision, tracking, tracing
  redaction, accounts, web, RAG, LLM adapter.
- `tests/engine/` — engine and split tests.
- `tests/graph/` — routing table and an end-to-end graph run.
- `tests/fixtures/` — CSV encodings: `cp1252_accents.csv`, `semicolon_decimal_comma.csv`,
  `thousands_separator.csv`, `junk_header.csv`.
- `tests/rag_eval/queries.yaml` — retrieval evaluation queries.

LLM behaviour is exercised through fake clients; no test needs a token or network.

## 12. Outside the application

- `knowledge_sources/*.yaml` — curated library notes (scikit-learn, XGBoost, CatBoost, Optuna)
  used only to build the RAG index.
- `archive/WA_Fn-UseC_-Telco-Customer-Churn.csv` — sample dataset used for manual runs.
- `langflow_benchmark/` — a separate, self-contained benchmark harness (Langflow flows,
  datasets, comparison scripts) with its own requirements. It is not imported by the app and is
  out of scope for this rebuild.

## 13. Rebuilt repository (Phase 0 state)

```
NEURAL-PILOT/
├── .env.copy                 # environment template, copied from the reference
├── .gitignore                # reference ignores + pytest/ruff caches
├── .python-version           # 3.12
├── README.md                 # product guide and setup
├── pyproject.toml            # deps, entry point, pytest + ruff config
├── uv.lock                   # resolved lockfile
├── docs/
│   └── ARCHITECTURE.md       # this document
├── data/.gitkeep             # uploaded datasets (ignored)
├── runs/.gitkeep             # sqlite stores, models, mlflow, knowledge (ignored)
├── knowledge_sources/        # RAG source documents (phase 8)
├── scripts/                  # maintenance/benchmark scripts
├── tests/
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_logging.py
│   ├── engine/  graph/  fixtures/
└── src/neuralpilot/
    ├── __init__.py           # main(), text/JSON logging, __version__
    ├── config.py             # all tunables, .env loading (reference copy)
    ├── schemas.py            # every Pydantic contract (Phase 1)
    ├── errors.py             # shared exception hierarchy (Phase 1)
    ├── meta_features.py      # dataset meta-features (Phase 1)
    ├── provenance.py         # code/library versions (Phase 1)
    ├── graph/state.py        # NPState, CHECKPOINT_TYPES, plan_reset (Phase 1)
    ├── accounts/  agents/  engine/  knowledge/  memory/
    └── validation/  web/static/{css,js}
```

The module files that make up the runtime (schemas, registry, verification, engine components,
agents, graph nodes, web app) are added by their phases, in the reference's own build order —
see section 3 of `NeuralPilot-Spec.md`. No empty placeholder modules are committed: the
package docstrings above are the contract each phase fills in.

## 14. Phase map

| Phase | Scope | Reference source |
| --- | --- | --- |
| 0 (done) | Docs, structure, deps, env, logging, tests | — |
| 1 (done) | `schemas.py`, `errors.py`, `meta_features.py`, `provenance.py`, `graph/state.py`, structured logging | contracts |
| 2 | Registry, verification, profiling, scoring, plateau, loader, splits | deterministic core |
| 3 | Engine package + `execution.run_pipeline` | `engine/` |
| 4 | LLM clients (`llm_client`, `langchain_llm`, `observability`) and the three agents | `agents/`, `llm_*` |
| 5 | Memory/repository, plan resolution, candidates, constraints, reporting | knowledge |
| 6 | Graph (state, nodes, routing, decision, checkpointer) + orchestrator | `graph/` |
| 7 | Web app, auth, accounts, UI assets | `web/` |
| 8 | Knowledge ingestion and retrieval | `knowledge/` |

## 15. Deferred scope (do not build)

Parallel A/B/C strategy planning, vector-database retrieval for experiments, web search,
cross-iteration ensembling, Pareto *optimization* (the front is reported only), and full
retrieval-augmented planning against papers. These remain deferred exactly as the spec states.
