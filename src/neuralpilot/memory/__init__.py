"""Experiment memory: SQLite log, similarity and schema migrations.

Planned modules:

- ``store.py``       ``ExperimentRepository`` and ``ExperimentRecord``.
- ``similarity.py``  cosine similarity over
                     ``[n_rows, n_cols, n_classes, missing_pct, categorical_ratio]``.
- ``migrations.py``  versioned schema (``SCHEMA_VERSION``, ``BASE_SCHEMA``).

``neuralpilot.repository`` re-exports the public names so existing imports
keep working. The store is ``runs/experiments.sqlite3``.
"""
