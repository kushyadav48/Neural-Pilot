"""Optuna search: samplers, budgets, timeouts, seeds and failure accounting."""

from __future__ import annotations

import time

import pytest

from neuralpilot import config, registry
from neuralpilot.engine import hpo
from neuralpilot.errors import InvalidPlanError, TrainingError, UnsupportedComponentError


def _objective(params, trial_number):
    depth = float(params.get("max_depth") or 0)
    return 1.0 - abs(depth - 6) / 100.0


def _search(**overrides):
    values = {
        "family": "RandomForest",
        "tuner": "OptunaRandom",
        "n_trials": 4,
        "timeout_s": None,
        "seed": 3,
        "direction": "maximize",
    }
    values.update(overrides)
    return hpo.optimize(_objective, **values)


def test_random_sampler_completes_the_requested_trials():
    outcome = _search()

    assert outcome.n_trials_completed == 4
    assert outcome.stopped_reason == "complete"
    assert outcome.sampler == "OptunaRandom"
    assert set(outcome.best_params) <= set(
        registry.get_component("model_family", "RandomForest").params
    )


def test_tpe_sampler_completes_the_requested_trials():
    outcome = _search(tuner="OptunaTPE", n_trials=3)

    assert outcome.n_trials_completed == 3
    assert outcome.sampler == "OptunaTPE"


def test_search_is_reproducible_for_a_fixed_seed():
    first = _search(n_trials=6, seed=11)
    second = _search(n_trials=6, seed=11)

    assert first.best_params == second.best_params
    assert first.best_value == pytest.approx(second.best_value)


def test_timeout_stops_a_long_search():
    def slow(params, trial_number):
        time.sleep(0.12)
        return 1.0

    outcome = hpo.optimize(
        slow,
        family="RandomForest",
        tuner="OptunaRandom",
        n_trials=100,
        timeout_s=0.35,
        seed=2,
        direction="maximize",
    )

    assert outcome.stopped_reason == "timeout"
    assert outcome.n_trials_completed < 100
    assert outcome.n_trials_completed >= 1


def test_trial_budget_is_capped_by_configuration(monkeypatch):
    monkeypatch.setattr(config, "HPO_MAX_TRIALS", 2)
    outcome = _search(n_trials=10)

    assert outcome.n_trials_completed == 2
    assert any("capped" in note for note in outcome.notes)


def test_notuning_skips_the_search():
    outcome = _search(tuner="NoTuning")

    assert outcome.stopped_reason == "no_tuning"
    assert outcome.n_trials_completed == 0
    assert outcome.best_params == {}


def test_zero_trial_budget_skips_the_search():
    outcome = _search(n_trials=0)

    assert outcome.stopped_reason == "no_tuning"
    assert outcome.n_trials_completed == 0


def test_failed_trials_are_counted_and_a_total_failure_raises():
    def always_fails(params, trial_number):
        raise ValueError("bad trial")

    with pytest.raises(TrainingError) as info:
        hpo.optimize(
            always_fails,
            family="RandomForest",
            tuner="OptunaRandom",
            n_trials=3,
            timeout_s=None,
            seed=1,
            direction="maximize",
        )
    details = info.value.details
    assert details["failed_trials"] == 3
    assert details["failures"][-1]["message"] == "bad trial"


def test_partial_failures_keep_the_successful_trials():
    calls = {"count": 0}

    def flaky(params, trial_number):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("first trial fails")
        return 0.5

    outcome = hpo.optimize(
        flaky,
        family="RandomForest",
        tuner="OptunaRandom",
        n_trials=2,
        timeout_s=None,
        seed=1,
        direction="maximize",
    )

    assert outcome.n_trials_completed == 1
    assert outcome.n_trials_failed == 1
    assert outcome.failures[0]["type"] == "RuntimeError"


def test_warm_start_is_used_for_the_first_trial():
    def only_warm_start_wins(params, trial_number):
        matches = params.get("n_estimators") == 100 and params.get("max_depth") == 4
        return 1.0 if matches else 0.0

    outcome = hpo.optimize(
        only_warm_start_wins,
        family="RandomForest",
        tuner="OptunaRandom",
        n_trials=3,
        timeout_s=None,
        seed=3,
        direction="maximize",
        warm_start={"n_estimators": 100, "max_depth": 4},
    )

    assert outcome.best_params["n_estimators"] == 100
    assert outcome.best_params.get("max_depth") == 4
    assert any("warm-start" in note for note in outcome.notes)


def test_unknown_tuner_is_rejected():
    with pytest.raises(InvalidPlanError, match="not executable"):
        _search(tuner="GridSearch")


def test_unknown_family_is_rejected():
    with pytest.raises(UnsupportedComponentError):
        _search(family="QuantumNet")


def test_minimize_direction_is_honoured():
    seen: list[float] = []

    def objective(params, trial_number):
        value = float(params.get("n_estimators", 100))
        seen.append(value)
        return value

    outcome = hpo.optimize(
        objective,
        family="RandomForest",
        tuner="OptunaRandom",
        n_trials=3,
        timeout_s=None,
        seed=4,
        direction="minimize",
    )

    assert outcome.direction == "minimize"
    assert outcome.best_value == pytest.approx(min(seen))
