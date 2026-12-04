"""Preliminary target ranking: names, data shape and the user's objective."""

import pandas as pd
import pytest

from neuralpilot.engine.profiling import profile_dataset
from neuralpilot.engine.target_detection import detect_target_candidates


def test_a_named_binary_target_is_ranked_first(classification_frame):
    profile = profile_dataset(classification_frame)
    detection = detect_target_candidates(profile, objective="predict customer churn")

    assert detection.primary_candidate == "churn"
    top = detection.candidates[0]
    assert top.problem_type_hint == "classification"
    assert top.score == pytest.approx(1.0)
    assert detection.is_confident is True
    assert any("common target name" in reason for reason in top.reasons)
    assert any("classification" in reason for reason in top.reasons)


def test_identifiers_text_and_timestamps_are_never_candidates(classification_frame, text_frame):
    profile = profile_dataset(classification_frame)
    names = {candidate.column for candidate in detect_target_candidates(profile).candidates}
    assert "customer_id" not in names
    assert "signup_date" not in names

    text_names = {
        candidate.column
        for candidate in detect_target_candidates(profile_dataset(text_frame)).candidates
    }
    assert "message" not in text_names
    assert "ticket_id" not in text_names
    assert "country" not in text_names  # constant


def test_a_numeric_target_needs_the_objective_to_be_confident(regression_frame):
    profile = profile_dataset(regression_frame)
    without = detect_target_candidates(profile)
    assert without.primary_candidate == "price"
    assert without.is_confident is False
    assert without.candidates[0].problem_type_hint == "regression"

    with_objective = detect_target_candidates(profile, objective="estimate the sale price")
    assert with_objective.primary_candidate == "price"
    assert with_objective.is_confident is True
    assert with_objective.candidates[0].score > without.candidates[0].score


def test_the_objective_raises_the_matching_column(imbalanced_frame):
    profile = profile_dataset(imbalanced_frame)
    without = detect_target_candidates(profile)
    with_objective = detect_target_candidates(profile, objective="predict the outcome")

    assert with_objective.primary_candidate == "outcome"
    assert with_objective.candidates[0].score > without.candidates[0].score
    assert with_objective.is_confident is True


def test_an_evenly_ranked_pair_is_not_confident():
    frame = pd.DataFrame({"score_a": [0, 1] * 100, "score_b": [1, 0] * 100})
    detection = detect_target_candidates(profile_dataset(frame))
    scores = {candidate.column: candidate.score for candidate in detection.candidates}

    assert scores["score_a"] == scores["score_b"]
    assert detection.is_confident is False
    assert detection.candidates[0].column == "score_a"  # deterministic tie-break


def test_candidates_are_ordered_by_score_then_name(classification_frame):
    detection = detect_target_candidates(profile_dataset(classification_frame))
    ordered = [(-candidate.score, candidate.column) for candidate in detection.candidates]
    assert ordered == sorted(ordered)


def test_detection_records_that_it_is_preliminary(classification_frame):
    detection = detect_target_candidates(profile_dataset(classification_frame))
    assert detection.notes
    assert "preliminary" in detection.notes[0]
