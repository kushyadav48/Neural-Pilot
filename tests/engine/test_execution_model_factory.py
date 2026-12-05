"""Model factory: every family, both tasks, seeds, class weights and devices."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from neuralpilot import config, registry
from neuralpilot.engine import model_factory
from neuralpilot.errors import UnsupportedComponentError

CPU = model_factory.detect_device(False)


def _data(problem_type: str, rows: int = 80):
    rng = np.random.default_rng(8)
    features = pd.DataFrame(rng.normal(size=(rows, 3)), columns=list("abc"))
    if problem_type == "classification":
        # XGBoost needs numeric labels; execution data loading encodes them.
        target = pd.Series((features["a"] + features["b"] > 0).astype(int))
    else:
        target = pd.Series(2.0 * features["a"] - features["b"] + rng.normal(0, 0.2, rows))
    return features, target


def _fast_params(family: str) -> dict:
    if family == "CatBoost":
        return {"iterations": 5}
    if family == "XGBoost":
        return {"n_estimators": 5}
    return {}


@pytest.mark.parametrize("family", registry.component_names("model_family"))
@pytest.mark.parametrize("problem_type", ["classification", "regression"])
def test_every_family_builds_and_fits_both_tasks(family, problem_type):
    features, target = _data(problem_type)
    build = model_factory.build_model(
        family,
        problem_type,
        params=_fast_params(family),
        device=CPU,
        seed=3,
    )
    build.estimator.fit(features, target)

    assert len(build.estimator.predict(features)) == len(features)
    assert build.family == family


def test_unknown_family_raises():
    with pytest.raises(UnsupportedComponentError):
        model_factory.build_model("QuantumNet", "classification", device=CPU)


def test_seeds_and_jobs_are_applied_to_scikit_learn():
    build = model_factory.build_model(
        "RandomForest", "classification", device=CPU, seed=17
    )
    params = build.estimator.get_params()

    assert params["random_state"] == 17
    assert params["n_jobs"] == config.N_JOBS


def test_seeded_random_forests_predict_identically(monkeypatch):
    # Thread-parallel aggregation can change the last bits; one core is bitwise.
    monkeypatch.setattr(config, "N_JOBS", 1)
    features, target = _data("regression")
    first = model_factory.build_model("RandomForest", "regression", device=CPU, seed=5)
    second = model_factory.build_model("RandomForest", "regression", device=CPU, seed=5)
    first.estimator.fit(features, target)
    second.estimator.fit(features, target)

    assert np.array_equal(first.estimator.predict(features), second.estimator.predict(features))


def test_xgboost_receives_device_and_hist_tree_method():
    build = model_factory.build_model(
        "XGBoost", "regression", params={"n_estimators": 5}, device=CPU, seed=2
    )
    params = build.estimator.get_params()

    assert params["device"] == "cpu"
    assert params["tree_method"] == "hist"
    assert params["random_state"] == 2


def test_catboost_is_quiet_seeded_and_on_cpu():
    build = model_factory.build_model(
        "CatBoost", "classification", params={"iterations": 5}, device=CPU, seed=5
    )
    params = build.estimator.get_params()

    assert params["verbose"] is False
    assert params["random_seed"] == 5
    assert params["task_type"] == "CPU"
    assert params["allow_writing_files"] is False


def test_class_weight_is_balanced_for_an_imbalanced_target():
    target = pd.Series([0] * 95 + [1] * 5)

    assert model_factory.resolve_class_weight(target, "classification") == "balanced"
    assert model_factory.resolve_class_weight(target, "regression") is None
    assert model_factory.resolve_class_weight(pd.Series([0, 1] * 50), "classification") is None

    forest = model_factory.build_model(
        "RandomForest", "classification", device=CPU, class_weight="balanced"
    )
    assert forest.estimator.get_params()["class_weight"] == "balanced"

    boosted = model_factory.build_model(
        "XGBoost",
        "classification",
        params={"n_estimators": 5},
        device=CPU,
        class_weight="balanced",
        class_counts={0: 90, 1: 10},
    )
    assert boosted.estimator.get_params()["scale_pos_weight"] == pytest.approx(9.0)

    catboost = model_factory.build_model(
        "CatBoost", "classification", params={"iterations": 5}, device=CPU,
        class_weight="balanced",
    )
    assert catboost.estimator.get_params()["auto_class_weights"] == "Balanced"


def test_disabling_gpu_forces_cpu_paths():
    info = model_factory.detect_device(False)

    assert info.gpu_requested is False
    assert info.gpu_available is False
    assert info.xgboost_device == "cpu"
    assert info.catboost_task_type == "CPU"
    assert "disabled" in info.reason


def test_device_probe_reports_every_library():
    info = model_factory.detect_device(None)

    payload = info.to_dict()
    assert set(payload) == {
        "gpu_requested",
        "gpu_available",
        "xgboost_device",
        "catboost_task_type",
        "xgboost_cuda",
        "catboost_gpu",
        "reason",
    }
    assert info.xgboost_device in {"cpu", "cuda"}
    assert info.catboost_task_type in {"CPU", "GPU"}


def test_model_build_describes_effective_settings():
    build = model_factory.build_model(
        "RandomForest", "classification", device=CPU, seed=4
    )
    described = build.describe()

    assert described["model_family"] == "RandomForest"
    assert described["device"]["xgboost_device"] == "cpu"
    assert described["params"]["random_state"] == 4
