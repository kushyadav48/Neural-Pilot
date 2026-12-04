"""Configuration defaults and `.env` loading.

These assertions pin the constants the spec treats as fixed (§3.1, §4.1, §4.4,
§4.5) so a later phase cannot drift from them silently.
"""

import importlib
import os

import pytest

from neuralpilot import config


def test_default_weights_match_the_spec():
    weights = config.DEFAULT_CONSTRAINT_WEIGHTS
    assert weights == {"accuracy": 0.7, "latency": 0.15, "interpretability": 0.15}
    assert sum(weights.values()) == pytest.approx(1.0)


def test_confidence_thresholds_match_the_spec():
    assert config.TARGET_CONFIDENCE_THRESHOLD == 0.7
    assert config.WEIGHT_CONFIDENCE_THRESHOLD == 0.7


def test_plateau_settings_match_the_spec():
    assert config.PLATEAU_SCORE_DELTA_PCT == 2.0
    assert config.PLATEAU_LOOKBACK_ITERS == 2


def test_interpretability_table_covers_every_interpretability_class():
    # Every class the engine can report must have a score, otherwise scoring
    # would raise KeyError on a valid model family.
    for name in ("linear", "tree", "random_forest", "gbm", "xgboost", "catboost", "deep"):
        assert name in config.INTERPRETABILITY_TABLE
    assert config.GLASS_BOX_CLASSES == ("linear", "tree")


def test_paths_live_under_the_project_root():
    assert config.DATA_DIR.parent == config.PROJECT_ROOT
    assert config.DATA_DIR == config.PROJECT_ROOT / "data"
    assert config.RUNS_DIR == config.PROJECT_ROOT / "runs"
    # The stores themselves are redirected by the isolation fixture, so only
    # their documented file names are asserted here.
    assert config.DB_PATH.name == "experiments.sqlite3"
    assert config.GRAPH_DB_PATH.name == "graph.sqlite3"
    assert config.ACCOUNTS_DB_PATH.name == "accounts.sqlite3"
    assert config.MODELS_DIR.name == "models"


def test_limits_are_positive():
    assert config.MAX_ROWS > 0 and config.MAX_COLS > 0
    assert config.MAX_ITERATIONS >= 1
    assert config.MAX_PLAN_ATTEMPTS >= 1
    assert config.CV_FOLDS >= 2
    assert 0 < config.HOLDOUT_FRACTION < 1
    assert config.MAX_CANDIDATES >= 1
    assert config.MAX_CLARIFICATION_ROUNDS >= 1


def test_dotenv_does_not_override_the_environment(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "NEURALPILOT_TEST_KEPT=from-file\n"
        'NEURALPILOT_TEST_QUOTED="quoted value"\n'
        "export NEURALPILOT_TEST_EXPORTED=exported\n"
        "NEURALPILOT_TEST_BLANK\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("NEURALPILOT_DOTENV", "on")
    monkeypatch.setenv("NEURALPILOT_TEST_KEPT", "from-environment")

    loaded = config.load_dotenv(env_file)

    assert os.environ["NEURALPILOT_TEST_KEPT"] == "from-environment"
    assert os.environ["NEURALPILOT_TEST_QUOTED"] == "quoted value"
    assert os.environ["NEURALPILOT_TEST_EXPORTED"] == "exported"
    assert "NEURALPILOT_TEST_KEPT" not in loaded
    assert "NEURALPILOT_TEST_QUOTED" in loaded
    assert "NEURALPILOT_TEST_BLANK" not in loaded


def test_dotenv_can_be_disabled(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("NEURALPILOT_TEST_IGNORED=1\n", encoding="utf-8")
    monkeypatch.setenv("NEURALPILOT_DOTENV", "off")

    assert config.load_dotenv(env_file) == []
    assert "NEURALPILOT_TEST_IGNORED" not in os.environ


def test_missing_dotenv_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURALPILOT_DOTENV", "on")
    assert config.load_dotenv(tmp_path / "absent.env") == []


def test_active_llm_model_follows_the_selected_source(monkeypatch):
    monkeypatch.setattr(config, "LLM_SOURCE", "huggingface")
    assert config.active_llm_model() == config.LLM_CONFIG.model
    monkeypatch.setattr(config, "LLM_SOURCE", "nvidia")
    assert config.active_llm_model() == config.NVIDIA_CONFIG.model


def test_iteration_and_budget_limits_are_consistent():
    assert isinstance(config.MAX_ITERATIONS, int) and isinstance(config.SEED, int)
    assert config.MAX_ITERATIONS_MIN <= config.MAX_ITERATIONS <= config.MAX_ITERATIONS_MAX
    assert config.RUN_BUDGET_MIN_S <= config.RUN_BUDGET_S <= config.RUN_BUDGET_MAX_S
    assert config.MAX_ITERATIONS_MIN >= 2  # iteration 1 never accepts


def test_iteration_cap_and_seed_are_configurable(monkeypatch):
    monkeypatch.setenv("NEURALPILOT_MAX_ITERATIONS", "7")
    monkeypatch.setenv("NEURALPILOT_SEED", "13")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.MAX_ITERATIONS == 7
        assert reloaded.SEED == 13
    finally:
        monkeypatch.delenv("NEURALPILOT_MAX_ITERATIONS", raising=False)
        monkeypatch.delenv("NEURALPILOT_SEED", raising=False)
        importlib.reload(config)
    assert config.MAX_ITERATIONS == 5
    assert config.SEED == 42


def test_the_seed_default_is_the_documented_one():
    assert config.SEED == 42
    assert config.LLM_CONFIG.temperature == 0.2
    assert config.LLM_CONFIG.max_tokens > 0


def test_llm_config_reads_the_documented_variables(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("HF_MODEL", "org/model")
    llm = config.LLMConfig()
    assert llm.api_key == "hf_test"
    assert llm.model == "org/model"
    assert llm.timeout > 0 and 0 <= llm.temperature <= 1
