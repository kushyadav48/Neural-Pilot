"""Experiment memory: SQLite log, similarity and schema migrations.

Modules:

- ``store.py``       ``ExperimentRepository`` and ``ExperimentRecord``: one row
                     per run (meta-features, plan, model configuration,
                     metrics, composite score, weakest block, decision) and one
                     row per iteration (execution history).
- ``similarity.py``  cosine similarity over the scaled
                     ``[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]``
                     vector; no vector database.
- ``migrations.py``  versioned schema (``SCHEMA_VERSION``, ``BASE_SCHEMA``).

``neuralpilot.repository`` re-exports the public names so existing imports
keep working. The store is ``runs/experiments.sqlite3``.
"""
