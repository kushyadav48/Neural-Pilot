"""Nearest-neighbour retrieval over the hand-built experiment vector (§6).

Retrieval is plain cosine similarity: no vector database, no embeddings model,
no randomness. The five raw meta-features have very different scales (rows can
be millions, a ratio is 0–1), so each is divided by a fixed domain scale
first; the result is in [0, 1]⁵ and the same metadata always yields the same
vector:

    [log1p(n_rows) / log1p(MAX_ROWS), n_cols / MAX_COLS,
     n_classes / TARGET_MAX_CLASSES, missing_pct / 100, categorical_ratio]

``cosine_similarity`` returns 0.0 when either vector is all zeros instead of
dividing by zero. ``retrieve_similar`` keeps records at or above
``config.MIN_SIMILARITY``, ordered by descending similarity and, for exact
ties, by ``run_id`` so the order never depends on dict or SQLite row order.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .. import config
from ..meta_features import DatasetMetaFeatures

__all__ = ["cosine_similarity", "memory_vector", "retrieve_similar"]


def memory_vector(
    meta_features: DatasetMetaFeatures | Mapping[str, Any],
) -> list[float]:
    """The scaled retrieval vector for a dataset's meta-features."""
    rows = _number(meta_features, "n_rows")
    columns = _number(meta_features, "n_cols")
    classes = _number(meta_features, "n_classes")
    missing = _number(meta_features, "missing_pct")
    categorical = _number(meta_features, "categorical_ratio")
    row_scale = math.log1p(max(float(config.MAX_ROWS), 1.0))
    return [
        _unit(math.log1p(max(rows, 0.0)) / row_scale),
        _unit(max(columns, 0.0) / max(float(config.MAX_COLS), 1.0)),
        _unit(max(classes, 0.0) / max(float(config.TARGET_MAX_CLASSES), 1.0)),
        _unit(max(missing, 0.0) / 100.0),
        _unit(categorical),
    ]


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    """Cosine similarity of two equal-length vectors (0.0 for a zero vector)."""
    first = [float(value) for value in left]
    second = [float(value) for value in right]
    if len(first) != len(second) or not first:
        raise ValueError("cosine similarity needs two vectors of the same length")
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    norm_left = math.sqrt(sum(value * value for value in first))
    norm_right = math.sqrt(sum(value * value for value in second))
    if norm_left == 0.0 or norm_right == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_left * norm_right)))


def retrieve_similar(
    query: DatasetMetaFeatures | Mapping[str, Any],
    records: Sequence[Any],
    *,
    k: int = config.RETRIEVAL_TOP_K,
    min_similarity: float = config.MIN_SIMILARITY,
    exclude_run_id: str | None = None,
) -> list[dict[str, Any]]:
    """The ``k`` most similar past experiments: ``[{"run_id", "similarity"}]``.

    ``records`` may be ``ExperimentRecord`` objects or mappings with a
    ``run_id`` and ``meta_features``; records without metadata are skipped
    because they cannot be compared.
    """
    limit = int(k)
    if limit <= 0:
        return []
    query_vector = memory_vector(query)
    excluded = None if exclude_run_id is None else str(exclude_run_id)
    scored: list[dict[str, Any]] = []
    for record in records:
        meta_features = _meta_features(record)
        if meta_features is None:
            continue
        run_id = _run_id(record)
        if excluded is not None and run_id == excluded:
            continue
        similarity = cosine_similarity(query_vector, memory_vector(meta_features))
        if similarity < float(min_similarity):
            continue
        scored.append({"run_id": run_id, "similarity": similarity})
    scored.sort(key=lambda item: (-item["similarity"], item["run_id"]))
    return scored[:limit]


def _meta_features(record: Any) -> DatasetMetaFeatures | Mapping[str, Any] | None:
    if isinstance(record, Mapping):
        meta = record.get("meta_features")
        return meta if meta else record
    return getattr(record, "meta_features", None)


def _run_id(record: Any) -> str:
    value = record.get("run_id") if isinstance(record, Mapping) else getattr(
        record, "run_id", None
    )
    if value is None:
        raise ValueError("a retrieved experiment needs a run_id")
    return str(value)


def _number(
    meta_features: DatasetMetaFeatures | Mapping[str, Any], name: str
) -> float:
    if isinstance(meta_features, Mapping):
        value = meta_features.get(name, 0.0)
    else:
        value = getattr(meta_features, name, 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _unit(value: float) -> float:
    return float(min(max(value, 0.0), 1.0))
