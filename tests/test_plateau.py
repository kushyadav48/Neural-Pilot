"""Plateau detection: score gains, repeated weakest blocks and the report."""

from __future__ import annotations

import pytest

from neuralpilot import config, plateau


def test_short_history_has_no_plateau_yet():
    assert plateau.relative_gain_pct([0.5, 0.7]) is None
    assert not plateau.score_plateau([0.5, 0.7])


def test_score_gain_below_two_percent_is_a_plateau():
    # Baseline two iterations back is 0.9, so this window gains 0.33%.
    scores = [0.8, 0.9, 0.902, 0.903]

    assert plateau.relative_gain_pct(scores) == pytest.approx(100 * 0.003 / 0.9)
    assert plateau.score_plateau(scores)
    report = plateau.detect_plateau(scores)
    assert report.plateau and report.reason == "score"
    assert report.gain_pct == pytest.approx(100 * 0.003 / 0.9)


def test_a_real_improvement_over_two_iterations_is_not_a_plateau():
    scores = [0.4, 0.8, 0.9, 0.902]

    assert plateau.relative_gain_pct(scores) == pytest.approx(100 * 0.102 / 0.8)
    assert not plateau.score_plateau(scores)
    assert not plateau.detect_plateau(scores).plateau


def test_declining_scores_are_a_plateau():
    scores = [0.4, 0.8, 0.9, 0.85]

    assert plateau.relative_gain_pct(scores) > 0  # 0.85 still beats 0.8
    assert not plateau.score_plateau(scores)
    assert plateau.score_plateau([0.4, 0.8, 0.9, 0.79])


def test_zero_baseline_is_an_infinite_gain_unless_still_zero():
    assert plateau.relative_gain_pct([0.0, 0.0, 0.5]) == float("inf")
    assert not plateau.score_plateau([0.0, 0.0, 0.5])
    assert plateau.relative_gain_pct([0.0, 0.0, 0.0]) == 0.0
    assert plateau.score_plateau([0.0, 0.0, 0.0])


def test_repeated_weakest_block_needs_no_net_score_gain():
    blocks = ["preprocessing", "model_family", "model_family"]
    improving = [0.5, 0.6, 0.7]
    flat = [0.5, 0.7, 0.7]

    assert not plateau.weakest_block_plateau(blocks, improving)
    assert plateau.weakest_block_plateau(blocks, flat)
    assert plateau.weakest_block_plateau(blocks, [0.5, 0.7, 0.6])
    assert not plateau.weakest_block_plateau(blocks, [0.5, 0.7, 0.71])

    report = plateau.detect_plateau(flat, blocks)
    assert report.plateau and report.reason == "weakest_block"
    assert report.weakest_block == "model_family"
    assert "two consecutive reflections" in report.explanation


def test_changing_weakest_block_is_not_a_plateau():
    blocks = ["preprocessing", "hyperparameters"]
    scores = [0.6, 0.6, 0.601]

    assert not plateau.weakest_block_plateau(blocks, scores)
    report = plateau.detect_plateau(scores, blocks)
    assert report.plateau and report.reason == "score"


def test_plateau_report_is_deterministic():
    scores = [0.8, 0.9, 0.902, 0.903]
    blocks = ["hyperparameters", "hyperparameters", "model_family"]

    first = plateau.detect_plateau(scores, blocks)
    second = plateau.detect_plateau(list(scores), list(blocks))

    assert first == second
    assert first.weakest_block == "model_family"
    assert config.PLATEAU_SCORE_DELTA_PCT == 2.0
