"""Public experiment-store API, re-exported from `memory`.

Existing imports (``from neuralpilot.repository import ...``) keep working;
the implementation lives in ``memory.store`` and ``memory.similarity``. The
default store is ``runs/experiments.sqlite3``.

``retrieve_similar_experiments`` is the seam the graph's
``retrieve_knowledge`` node calls: it reads the stored records and returns
the nearest past runs by cosine similarity, or nothing when the store is
empty.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import config
from .memory.similarity import cosine_similarity, memory_vector, retrieve_similar
from .memory.store import ExperimentRecord, ExperimentRepository

__all__ = [
    "ExperimentRecord",
    "ExperimentRepository",
    "cosine_similarity",
    "memory_vector",
    "retrieve_similar",
    "retrieve_similar_experiments",
]


def retrieve_similar_experiments(
    meta_features: Any,
    k: int = config.RETRIEVAL_TOP_K,
    *,
    path: str | Path | None = None,
    min_similarity: float = config.MIN_SIMILARITY,
    exclude_run_id: str | None = None,
) -> list[dict[str, Any]]:
    """The nearest past runs in the experiment store (possibly empty)."""
    repository = ExperimentRepository(path)
    records: Sequence[Any] = repository.records() if k > 0 else ()
    return retrieve_similar(
        meta_features,
        records,
        k=k,
        min_similarity=min_similarity,
        exclude_run_id=exclude_run_id,
    )
