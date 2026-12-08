"""Optuna hyperparameter search over the registry's parameter ranges.

Only the parameters a registry component declares are searched; the planner can
choose the tuner and the trial budget, never the search space. Three tuners are
honoured:

- ``NoTuning``: no search, the registry defaults are used;
- ``OptunaRandom``: a seeded random sampler — the reproducibility baseline;
- ``OptunaTPE``: a seeded TPE sampler.

Trial budgets are clamped to ``config.HPO_MAX_TRIALS`` and the timeout to
``config.HPO_TIMEOUT_S``; the clamped values are recorded, not hidden. Failed
trials are counted and their messages kept. A search in which every trial failed
raises ``TrainingError`` instead of quietly returning defaults. Seeds are passed
to the sampler, so the same plan, data and seed reproduce the same trials.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import optuna
from optuna.samplers import RandomSampler, TPESampler

from .. import config, registry
from ..errors import InvalidPlanError, TrainingError

optuna.logging.set_verbosity(optuna.logging.WARNING)

__all__ = ["HpoOutcome", "optimize", "suggest_params"]

_SAMPLERS = {
    "OptunaRandom": "random",
    "OptunaTPE": "tpe",
}
_LOG_INT = {"n_estimators", "iterations"}
_INT_CHOICES: dict[str, list[int]] = {
    "max_depth": [3, 4, 6, 8, 12],
    "depth": [4, 6, 8],
    "min_samples_leaf": [1, 2, 4, 8],
    "min_samples_split": [2, 4, 8, 16],
}
_LOG_FLOAT = {"learning_rate": (0.01, 0.3), "reg_lambda": (1e-4, 10.0), "l2_leaf_reg": (0.5, 10.0)}
_UNIT_FLOAT = {"subsample", "colsample_bytree"}
_NULLABLE_CATEGORICAL = "__none__"


@dataclass(frozen=True)
class HpoOutcome:
    """What the search did, including what it could not do."""

    best_params: dict[str, Any] = field(default_factory=dict)
    best_value: float | None = None
    n_trials_completed: int = 0
    n_trials_failed: int = 0
    n_trials_requested: int = 0
    stopped_reason: str = "no_tuning"
    duration_s: float = 0.0
    sampler: str = "none"
    direction: str = "maximize"
    notes: list[str] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)

    def describe(self) -> dict[str, Any]:
        return {
            "tuner": "NoTuning" if self.stopped_reason == "no_tuning" else self.sampler,
            "direction": self.direction,
            "requested_trials": self.n_trials_requested,
            "completed_trials": self.n_trials_completed,
            "failed_trials": self.n_trials_failed,
            "stopped_reason": self.stopped_reason,
            "best_value": self.best_value,
            "duration_s": self.duration_s,
            "notes": list(self.notes),
        }


def suggest_params(trial: optuna.Trial, family: str) -> dict[str, Any]:
    """Draw one valid parameter set for ``family`` from its registry rules."""
    spec = registry.get_component("model_family", family)
    params: dict[str, Any] = {}
    for name, rule in spec.params.items():
        value = _suggest(trial, name, rule)
        if value is None and not rule.nullable:
            continue
        params[name] = value
    return params


def optimize(
    evaluate: Callable[[dict[str, Any], int], float],
    *,
    family: str,
    tuner: str,
    n_trials: int,
    timeout_s: float | None,
    seed: int,
    direction: str,
    warm_start: dict[str, Any] | None = None,
) -> HpoOutcome:
    """Run the search. ``evaluate(params, trial_number) -> score`` must be pure.

    A higher-is-better ``direction`` maximises; ``minimize`` minimises.
    """
    registry.get_component("model_family", family)  # rejects an unknown family
    requested = max(0, int(n_trials))
    notes: list[str] = []
    if tuner == "NoTuning" or requested == 0:
        return HpoOutcome(
            n_trials_requested=requested,
            stopped_reason="no_tuning",
            direction=direction,
            notes=["tuning was not requested; registry defaults are used"]
            if tuner == "NoTuning"
            else ["the trial budget is zero; registry defaults are used"],
        )
    if tuner not in _SAMPLERS:
        raise InvalidPlanError(f"tuner '{tuner}' is not executable")

    capped = min(requested, config.HPO_MAX_TRIALS)
    if capped < requested:
        notes.append(
            f"trial budget capped from {requested} to {config.HPO_MAX_TRIALS}"
        )
    budget_timeout = config.HPO_TIMEOUT_S
    timeout = budget_timeout if timeout_s is None else min(float(timeout_s), budget_timeout)
    if timeout_s is not None and float(timeout_s) > budget_timeout:
        notes.append(f"timeout capped to {budget_timeout:g}s")

    sampler = (
        RandomSampler(seed=int(seed))
        if _SAMPLERS[tuner] == "random"
        else TPESampler(seed=int(seed), n_startup_trials=min(5, capped))
    )
    study = optuna.create_study(
        direction=cast('Literal["minimize", "maximize"]', direction),
        sampler=sampler,
        study_name=f"neuralpilot-{family.lower()}-{seed}",
    )
    if warm_start:
        compatible = _filter_warm_start(family, warm_start)
        if compatible:
            study.enqueue_trial(compatible)
            notes.append(
                "trial 1 starts from the warm-start parameters: "
                + ", ".join(sorted(compatible))
            )

    failures: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, family)
        trial.set_user_attr("params", params)
        try:
            return float(evaluate(params, trial.number))
        except Exception as exc:  # noqa: BLE001 - counted, then re-raised to Optuna
            failures.append(
                {
                    "trial": trial.number,
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "params": params,
                }
            )
            raise

    started = time.perf_counter()
    study.optimize(
        objective,
        n_trials=capped,
        timeout=timeout if timeout and timeout > 0 else None,
        catch=(Exception,),
        n_jobs=1,
        show_progress_bar=False,
    )
    duration = time.perf_counter() - started

    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise TrainingError(
            "no hyperparameter trial completed successfully",
            details={
                "family": family,
                "tuner": tuner,
                "failed_trials": len(failures),
                "failures": failures[-3:],
            },
        )

    best_trial = study.best_trial
    best_params = dict(best_trial.user_attrs.get("params") or best_trial.params)
    stopped_reason = "timeout" if timeout and duration >= timeout else "complete"
    if stopped_reason == "timeout":
        notes.append(f"search stopped after the {timeout:g}s timeout")
    if failures:
        notes.append(f"{len(failures)} trial(s) failed and were skipped")

    return HpoOutcome(
        best_params=best_params,
        best_value=float(best_trial.value) if best_trial.value is not None else None,
        n_trials_completed=len(completed),
        n_trials_failed=len(failures),
        n_trials_requested=requested,
        stopped_reason=stopped_reason,
        duration_s=float(duration),
        sampler=tuner,
        direction=direction,
        notes=notes,
        failures=failures,
    )


# --- Search space ---------------------------------------------------------------


def _suggest(trial: optuna.Trial, name: str, rule: registry.ParamRule) -> Any:
    if rule.kind == "bool":
        return bool(trial.suggest_categorical(name, [True, False]))
    if rule.kind == "choice":
        choices = [value for value in rule.choices if value is not None]
        if rule.nullable:
            choices.append(_NULLABLE_CATEGORICAL)
        if not choices:
            return None
        chosen = trial.suggest_categorical(name, choices)
        return None if chosen == _NULLABLE_CATEGORICAL else chosen
    if rule.kind == "int":
        if rule.nullable and name in _INT_CHOICES:
            options = [value for value in _INT_CHOICES[name] if _within(value, rule)]
            if not options:
                return None
            chosen = trial.suggest_categorical(name, [*options, _NULLABLE_CATEGORICAL])
            return None if chosen == _NULLABLE_CATEGORICAL else int(cast("int | float", chosen))
        if name in _INT_CHOICES:
            options = [value for value in _INT_CHOICES[name] if _within(value, rule)]
            return trial.suggest_categorical(name, options)
        low = int(rule.minimum) if rule.minimum is not None else 1
        high = int(rule.maximum) if rule.maximum is not None else low * 100
        if name in _LOG_INT:
            low = max(low, 50)
            high = max(high, low + 1)
            return int(trial.suggest_int(name, low, high, log=True))
        return int(trial.suggest_int(name, low, high))
    if rule.kind in ("float", "number"):
        if name in _UNIT_FLOAT:
            unit_low = max(rule.minimum or 0.5, 0.5)
            unit_high = min(rule.maximum or 1.0, 1.0)
            return float(trial.suggest_float(name, unit_low, unit_high))
        if name in _LOG_FLOAT:
            default_low, default_high = _LOG_FLOAT[name]
            log_low = max(rule.minimum if rule.minimum is not None else default_low, 1e-6)
            maximum = rule.maximum if rule.maximum is not None else default_high
            log_high = min(maximum, default_high * 100)
            return float(trial.suggest_float(name, log_low, log_high, log=True))
        float_low = rule.minimum if rule.minimum is not None else 0.0
        float_high = rule.maximum if rule.maximum is not None else max(float_low + 1.0, 1.0)
        if rule.exclusive_minimum and float_low <= 0:
            float_low = 1e-3
        return float(trial.suggest_float(name, float_low, float_high))
    return None


def _within(value: int, rule: registry.ParamRule) -> bool:
    if rule.minimum is not None and value < rule.minimum:
        return False
    return not (rule.maximum is not None and value > rule.maximum)


def _filter_warm_start(family: str, params: dict[str, Any]) -> dict[str, Any]:
    spec = registry.get_component("model_family", family)
    compatible: dict[str, Any] = {}
    for name, value in params.items():
        rule = spec.params.get(name)
        if rule is None or rule.check(name, value) is not None:
            continue
        if rule.kind == "choice" and value not in rule.choices:
            continue
        compatible[name] = value
    return compatible
