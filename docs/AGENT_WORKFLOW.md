# Neural Pilot — Agent Workflow

Four agents reason; the execution engine does the work. The LLM never writes or runs
code, it only selects and parametrizes trusted components from the registry.

This document describes the workflow as built in `src/neuralpilot/graph/nodes.py`,
`agents/` and `graph/`. The reference-level rationale is in
[ARCHITECTURE.md](./ARCHITECTURE.md); the HTTP surface is in [API.md](./API.md).

## The loop

```
receive_inputs → extract_metadata → understand ─┬─► clarify ─┐
                                               └─► prepare ◄─┘
prepare → retrieve_knowledge → start_iteration → plan → verify_plan ─┬─► execute
                                                ▲                    └─► plan (retry)
                                                │
execute → evaluate → score → record → reflect → decide ─┬─► start_iteration (refine/replan)
                                                        ├─► finalize (accept/stop)
                                                        └─► finalize (iteration cap)
finalize → persist → end            any failure → fail → end
```

Every conditional edge is a pure function in `graph/routing.py`; `graph/decision.py`
applies deterministic guardrails after the Decision Agent. Nodes never call each other
directly.

## Agents and their contracts

| Agent | Module | Output | Input it receives |
| --- | --- | --- | --- |
| Requirement Understanding | `agents/requirement_agent.py` | `RequirementSpec` | goal text, dataset column summary |
| Planning | `agents/planning_agent.py` | `PlanSpec` | requirement, meta-features, similar past runs, measured attempts, documentation passages |
| Reflection | `agents/reflection_agent.py` | `ReflectionOutput` | the iteration's validation report and diagnostics |
| Decision | `graph/decision.py` (rules over the Decision Agent contract) | `DecisionOutput` | scores, plateau state, best attempt, cancellation/budget flags |

Every agent accepts a `StructuredCaller`, so the whole suite runs on scripted callers
with no token and no network.

### Requirement Understanding

Names the target column, the task type (`classification` / `regression`) and the
objective weights. A deterministic guard checks the answer against the dataset:

- a target column that is not in the dataset sets confidence to 0 and queues the one
  clarification question, so nothing is planned against a guessed column;
- target confidence below 0.7 queues that question; weight confidence below 0.7 quietly
  uses the default weights;
- unsupported constraints are dropped and noted in `assumptions` instead of failing the
  parse.

### Planning

Designs exactly one pipeline: encoder, scaler, optional feature-engineering steps, a
model family and a tuning strategy. Deterministic guards then:

- check every component against `registry.py`, recording an `UnsupportedRecommendation`
  when it cannot be used and leaving the registry's fixed fallback to resolve it;
- drop parameters that are invalid for the chosen component;
- clamp the trial count to `NEURALPILOT_HPO_MAX_TRIALS`;
- keep only evidence ids that were actually retrieved for this run;
- on a refinement, keep every block except the reflected one unchanged.

### Reflection

Names the weakest block (`preprocessing`, `feature_engineering`, `model_family`,
`hyperparameters`) and, optionally, one concrete change. A deterministic guard drops a
suggestion that cannot change anything or is already the plan's configuration, and
records why in `guard_notes`.

### Decision

The contract allows `accept | refine | replan | stop`. The orchestrator owns the
guardrails: the iteration cap and a plateau force `stop`; an infeasible best attempt is
never accepted; iteration 1 is never accepted, because there is no second measurement to
compare against.

## Plan verification and de-duplication

`verify_plan` runs before anything executes:

1. the plan is resolved through the registry (fixed per-category fallbacks, each
   recorded as `{requested, selected, reason}`);
2. `verification.py` checks the target, task compatibility, target missingness and
   parameter validity against the dataset;
3. `graph/plans.py` digests the resolved plan; a signature that was already proposed or
   measured is rejected, so the same pipeline is never executed twice.

A rejected plan is retried up to `MAX_PLAN_ATTEMPTS` (3). When the planner fails
entirely (a provider outage, invalid output), a deterministic fallback plan built from
registry defaults runs instead; if even that cannot be verified, the run stops and keeps
its best completed attempt.

## Execution, evaluation and scoring

`execute` calls `RunContext.executor`, which defaults to `engine.runner.run_plan` and is
the only way a plan reaches the engine. The engine loads the data, splits it, fits
preprocessing and feature engineering inside the pipeline, tunes, cross-validates, fits
the final model, measures the holdout, optionally explains it with SHAP and saves the
bundle. Failures are recorded on the iteration, not raised: the graph decides whether to
retry.

`evaluate` turns the measured attempt into a `ValidationReport` (composite score,
constraint table, feasibility). `score` and `record` persist the score and the
experiment row. No LLM is involved in any of these steps.

## Control: budget, cancellation, clarification, interruption

- **Clarification.** At most one question, asked only below the confidence threshold.
  `interrupt()` stores it in the checkpoint; `Orchestrator.apply_clarification` resumes
  the graph with the answer. A second unusable answer fails the run with an actionable
  message.
- **Cancellation.** A per-run event makes the cancel visible before the next expensive
  step; the checkpointed `cancelled` flag keeps it visible after a restart. A run that
  completed an attempt finalizes with it; one that did not fails cleanly.
- **Budget and iteration cap.** Checked at `start_iteration`; the best attempt is kept.
- **Interruption.** Checkpoints are written after every node, one thread per run id, in
  `runs/graph.sqlite3`. Any process that opens the same file can resume the run with
  `Orchestrator(context=RunContext(...)).run_to_completion(run_id)`.

## State and artifacts

`NPState` (`graph/state.py`) holds only primitives, dicts and Pydantic models.
DataFrames, splits and fitted pipelines never enter a checkpoint; nodes re-read the
dataset by path and the engine writes fitted pipelines to `runs/models/`.

On success the run produces:

- `runs/models/<run_id>.joblib` — the best fitted pipeline with its metadata;
- `runs/reports/<run_id>.json` — the `FinalReport`;
- one `runs` row and one row per iteration in `runs/experiments.sqlite3`;
- an MLflow parent run with one nested child per iteration when tracking is enabled;
- the checkpointed thread in `runs/graph.sqlite3`.

## Determinism boundary

Everything under `agents/` may call an LLM and is not reproducible. Everything after
planning is: seeds are fixed (`NEURALPILOT_SEED`), splits and folds are reproducible,
tuner samplers are seeded, and LLM-planned values are recorded in the report. Set
`NEURALPILOT_N_JOBS=1` for bitwise-identical fits across machines.
