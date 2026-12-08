# Phase 9 — end-to-end audit report

This is the final audit of the rebuilt Neural Pilot. It records what was exercised, what the
measurements were, what remains imperfect, and how the rebuild differs from the reference
project. It adds no product features; the only source change it made is the hardening fix
described in §6.

The audit ran on Windows 11, Python 3.12, CPU only (no CUDA device present), in the project
`.venv`, with `NEURALPILOT_DOTENV=off` and no network access.

## 1. Method

| Layer | How it was exercised |
| --- | --- |
| Workflow | `tests/e2e/` drives the real LangGraph graph and the real execution engine with a **scripted `StructuredCaller`**: no token, no network, no mocked engine |
| Datasets | Synthetic CSV files written to `tmp_path` with known structure (binary and multiclass classification, regression, missing values, imbalance, high cardinality, identifiers, target copies, 5,000-row) |
| Unit / integration | The pre-existing 521-test suite (`tests/engine`, `tests/graph`, `tests/web`, `tests/fixtures`) |
| Static | `ruff check .`, `mypy` over `src/neuralpilot` |
| Performance | `scripts/audit_performance.py` on a deterministic 5,000 × 9 synthetic dataset |

The audit's own suite is `tests/e2e/`:

| File | Part | Coverage |
| --- | --- | --- |
| `test_full_workflow.py` | A | CSV upload → profiling → requirement → planning → verification → execution → evaluation → reflection → decision → final report, for classification and regression; model reload and prediction; experiment-row and report persistence |
| `test_edge_cases.py` | B | empty CSV, invalid/ragged CSV, missing target column, missing values, imbalanced classes, high-cardinality categoricals, tiny datasets, large datasets, unsupported components, LLM timeouts, invalid structured output, training failures, cancellation, interrupted execution (`SystemExit`) and resume |
| `test_reliability.py` | C | determinism across repeated runs, target-copy leakage drop, holdout disjointness, scaler statistics fitted on training rows only, experiment/report/model persistence, reusable saved bundle, paused-run recovery across orchestrators, upload-name traversal, API validation |
| `test_performance.py` | D | budget assertions for profiling, training, HPO and inference latency |

## 2. Test results

```
.venv/Scripts/python.exe -m pytest -q
```

| Suite | Tests | Result |
| --- | --- | --- |
| Full suite (unit + integration + e2e) | 550 | passed |
| `tests/e2e` alone | 29 | passed |

Every workflow test asserts on measured engine output (metrics in the report, the saved
`.joblib`, the SQLite experiment row), not on agent text alone.

## 3. Static checks

| Check | Command | Result |
| --- | --- | --- |
| Lint | `ruff check .` | clean |
| Types | `mypy` (`[tool.mypy]`, 62 files, `check_untyped_defs`) | clean |

`ruff format --check` is **not** part of the gate: the project was never formatted with it and
72 files would change mechanically. Lint rules, which do affect correctness, pass.

Seven narrow, line-scoped suppressions remain, none of them repository-wide: a `Literal` derived
from a runtime string, the component registry's category key type, the `_DEFAULT_ACTIONS` table,
the Starlette middleware override, the optional `psutil` import, and
`HuggingFaceEndpoint(repo_id=…)` (the published stub demands the legacy `model` alias). Each has
a comment.

`engine/training.py` reads `resource.getrusage` through `getattr` with `# noqa: B009`, because
typeshed only declares those members on POSIX and the linter's normal attribute access would not
type-check on Windows.

## 4. Measured performance

`scripts/audit_performance.py`, 5,000 rows × 9 columns, CPU, `NEURALPILOT_N_JOBS` default:

| Metric | Measured | Budget in `tests/e2e` |
| --- | --- | --- |
| Profiling | 0.31 s | < 15 s |
| Training (verify + fit + evaluate, one iteration) | 0.56 s | < 60 s |
| HPO, 5 RandomForest trials | 13.70 s | < 120 s |
| Inference latency | 5.8 ms / 1,000 rows | < 250 ms |
| Holdout R² (synthetic linear-plus-noise target) | 0.9991 | — |
| Saved model size | 3.0 KB | — |
| Peak RSS | not available on Windows | — |

The numbers scale with the model family and the trial count, not with the orchestration: the
graph and agents add no measurable overhead next to a fit.

## 5. Correctness guarantees the audit re-checked

- **Determinism** — two runs of the same dataset, plan and seed produce identical metrics.
- **No target leakage** — a column that copies the target is dropped with a recorded note.
- **No train/test contamination** — holdout indices are disjoint, and imputers/scalers/encoders
  are fitted inside the pipeline on training rows only (asserted on fitted statistics).
- **Persistence** — the experiment row, the report JSON and the model bundle are all present and
  reloadable after the run, and a stale run resumes from its checkpoint.
- **Secure file handling** — upload names are sanitised (no traversal, opaque dataset ids), and
  the dataset responses no longer publish the server-side path.
- **API validation** — malformed run, clarify, upload and dataset requests return the documented
  `{"error": {"code", "message", "details"}}` envelope with 4xx statuses.

## 6. Hardening change made in this phase

`src/neuralpilot/web/app.py` previously returned the internal `path` of an uploaded dataset in
`POST /api/datasets` and `GET /api/datasets/{id}`. That is server filesystem information the
client never uses, so a `_public_dataset()` filter now strips it from both responses. The
end-to-end API test asserts the key is absent. Nothing else in the API changed.

## 7. Known limitations

- **Peak memory is unmeasured on Windows.** `resource.getrusage` is POSIX-only and `psutil` is
  not a runtime dependency, so the performance record reports `null` there.
- **The audit never calls a live model.** Scripted callers prove the graph, contracts, retries,
  JSON repair and guardrails, but not provider-specific output quality. A live smoke run is the
  only way to validate a token, a provider and a model's instruction-following.
- **SHAP, MLflow and CatBoost depend on the environment.** They are exercised where installed and
  are allowed to degrade with a recorded diagnostic; the audit did not force a GPU path.
- **Single node only.** Runs are threads over one SQLite checkpointer; there is no distributed
  execution, and SQLite is the concurrency bound.
- **No formatting baseline.** `ruff format` was never adopted, so the repository is lint-clean
  but not format-clean.
- **The UI was not driven in a browser during this phase.** The web tests exercise the HTTP
  contract end to end; visual behaviour is covered only by those contract tests.

## 8. Differences from the reference repository

The rebuild keeps the reference's product behaviour and contracts but not every internal design:

| Area | Reference (`Pawan4356/NEURAL-PILOT`) | This rebuild |
| --- | --- | --- |
| Plan resolution | `plan_resolution.py` + `candidates.py` (parallel candidate plans) | `graph/plans.py`: one resolved plan, digested for duplicate detection, plus a deterministic fallback plan |
| LLM transport | `llm_client` | `llm_langchain.py` over LangChain (`HuggingFaceEndpoint`/`ChatHuggingFace`, `ChatNVIDIA`), structured output with a bounded JSON-repair loop |
| Experiment retrieval | Chroma vector store | SQLite rows + cosine similarity over the five scaled meta-features (no vector database) |
| Decision step | Deterministic rule table (as in the reference's own later phase) | Same contract, re-implemented in `agents/decision_agent.py` with the iteration cap, plateau and infeasibility guardrails |
| Deferred by the spec | — | parallel A/B/C planning, vector-DB retrieval, web search, cross-iteration ensembling, Pareto *optimization* (the front is reported only) |

The reference analysis, module inventory and dependency map are in
[docs/ARCHITECTURE.md](./ARCHITECTURE.md).

## 9. Remaining issues

1. **Live-model validation is outstanding** — a human with a token should run one real workflow
   against the configured provider before shipping.
2. **Peak memory** — record it on Linux/macOS, or add `psutil` if it becomes a product
   requirement.
3. **Formatting** — either adopt `ruff format` once as a dedicated commit or drop it from the
   gate permanently; today it is neither enforced nor clean.
4. **SQLite concurrency** — acceptable for a local single-user console; a multi-user deployment
   would need a server-side checkpointer.

## 10. Verdict

The documented workflow works end to end for classification and regression, the edge cases fail
in controlled and recorded ways rather than crashing, the reliability invariants hold under test,
performance is comfortably inside the budgets, and lint and type checks are clean. The items in
§9 are known and bounded; none is a silent failure.
