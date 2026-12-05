"""Cosine-similarity retrieval over the scaled experiment vector."""

from __future__ import annotations

import pytest

from neuralpilot import config
from neuralpilot.memory import similarity


def _meta(
    n_rows: int = 1000,
    n_cols: int = 10,
    n_classes: int = 2,
    missing_pct: float = 1.0,
    categorical_ratio: float = 0.3,
) -> dict:
    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_classes": n_classes,
        "missing_pct": missing_pct,
        "categorical_ratio": categorical_ratio,
    }


def test_memory_vector_is_scaled_and_bounded():
    vector = similarity.memory_vector(
        _meta(n_rows=1000, n_cols=10_000, n_classes=10_000)
    )

    assert len(vector) == 5
    assert all(0.0 <= value <= 1.0 for value in vector)
    assert 0.0 < vector[0] < 1.0  # rows are log-scaled, never raw
    assert vector[1] == 1.0 and vector[2] == 1.0


def test_identical_metadata_scores_one_and_ties_break_on_run_id():
    records = [
        {"run_id": "b", "meta_features": _meta()},
        {"run_id": "a", "meta_features": _meta()},
    ]

    hits = similarity.retrieve_similar(_meta(), records)

    assert [hit["run_id"] for hit in hits] == ["a", "b"]
    assert hits[0]["similarity"] == pytest.approx(1.0)


def test_a_nearer_row_count_outranks_a_much_smaller_one():
    records = [
        {"run_id": "far", "meta_features": _meta(n_rows=50)},
        {"run_id": "near", "meta_features": _meta(n_rows=1000)},
    ]

    hits = similarity.retrieve_similar(_meta(n_rows=900), records, k=2)

    assert [hit["run_id"] for hit in hits] == ["near", "far"]
    assert hits[0]["similarity"] > hits[1]["similarity"]


def test_min_similarity_and_k_limit_the_results():
    records = [
        {"run_id": "same", "meta_features": _meta(n_rows=1000)},
        {"run_id": "other", "meta_features": _meta(n_rows=1_000_000)},
    ]

    strict = similarity.retrieve_similar(_meta(n_rows=1000), records, min_similarity=0.999)

    assert [hit["run_id"] for hit in strict] == ["same"]
    assert similarity.retrieve_similar(_meta(n_rows=1000), records, k=0) == []
    assert config.RETRIEVAL_TOP_K >= 1
    assert config.MIN_SIMILARITY == 0.5


def test_exclude_run_id_zero_vectors_and_missing_metadata():
    records = [{"run_id": "run-a", "meta_features": _meta(n_rows=1000)}]

    assert similarity.retrieve_similar(_meta(n_rows=1000), records, k=1)
    assert (
        similarity.retrieve_similar(
            _meta(n_rows=1000), records, exclude_run_id="run-a"
        )
        == []
    )
    assert similarity.cosine_similarity([0.0] * 5, [1.0, 0.0, 0.0, 0.0, 0.0]) == 0.0
    assert similarity.retrieve_similar(_meta(), [{"run_id": "empty"}]) == []


def test_cosine_similarity_rejects_mismatched_dimensions():
    with pytest.raises(ValueError, match="same length"):
        similarity.cosine_similarity([1.0, 0.0], [1.0])
