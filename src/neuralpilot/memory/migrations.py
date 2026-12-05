"""Versioned schema of the SQLite experiment store (``runs/experiments.sqlite3``).

``SCHEMA_VERSION`` is the version this code expects. ``apply_migrations``
creates the ``meta`` table, applies every migration newer than the stored
version in order, and records the new version — in one idempotent call, so an
empty, current or older store always ends up on ``SCHEMA_VERSION``.

Each migration script uses ``IF NOT EXISTS`` and is applied once, in order; a
new schema change appends a migration instead of editing an old one.
"""

from __future__ import annotations

import sqlite3

__all__ = [
    "BASE_SCHEMA",
    "MIGRATIONS",
    "SCHEMA_VERSION",
    "apply_migrations",
    "current_version",
]

SCHEMA_VERSION = 1

BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_fingerprint TEXT,
    n_rows INTEGER NOT NULL DEFAULT 0,
    n_cols INTEGER NOT NULL DEFAULT 0,
    n_classes INTEGER NOT NULL DEFAULT 0,
    missing_pct REAL NOT NULL DEFAULT 0,
    categorical_ratio REAL NOT NULL DEFAULT 0,
    meta_features TEXT NOT NULL DEFAULT '{}',
    plan TEXT NOT NULL DEFAULT '{}',
    model_family TEXT,
    model_config TEXT NOT NULL DEFAULT '{}',
    metrics TEXT NOT NULL DEFAULT '{}',
    cv_metrics TEXT NOT NULL DEFAULT '{}',
    composite_score REAL,
    accuracy_norm REAL,
    latency_norm REAL,
    interp_norm REAL,
    primary_metric TEXT,
    latency_ms_per_1k REAL,
    weakest_block TEXT,
    final_decision TEXT,
    decision_rationale TEXT,
    feasible INTEGER,
    constraint_results TEXT NOT NULL DEFAULT '[]',
    model_path TEXT
);
CREATE INDEX IF NOT EXISTS runs_created ON runs (created_at DESC, run_id);

CREATE TABLE IF NOT EXISTS iterations (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    iteration INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    signature TEXT NOT NULL DEFAULT '',
    plan_source TEXT NOT NULL DEFAULT 'planner',
    plan_summary TEXT NOT NULL DEFAULT '{}',
    composite_score REAL NOT NULL,
    accuracy_norm REAL NOT NULL,
    latency_norm REAL NOT NULL,
    interp_norm REAL NOT NULL,
    primary_metric TEXT NOT NULL DEFAULT '',
    cv_mean REAL NOT NULL DEFAULT 0,
    cv_std REAL NOT NULL DEFAULT 0,
    latency_ms_per_1k REAL NOT NULL DEFAULT 0,
    weakest_block TEXT NOT NULL,
    decision TEXT NOT NULL,
    decision_rationale TEXT NOT NULL DEFAULT '',
    decision_forced INTEGER NOT NULL DEFAULT 0,
    candidates TEXT NOT NULL DEFAULT '[]',
    plan_adjustments TEXT NOT NULL DEFAULT '[]',
    fallbacks TEXT NOT NULL DEFAULT '[]',
    verification_warnings TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, iteration)
);
"""

MIGRATIONS: tuple[tuple[int, str], ...] = ((1, _SCHEMA_V1),)


def current_version(connection: sqlite3.Connection) -> int:
    """Stored schema version, or 0 for a store that has no ``meta`` row yet."""
    try:
        row = connection.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
    except sqlite3.Error:
        return 0
    if row is None:
        return 0
    try:
        return int(row[0])
    except (TypeError, ValueError):
        return 0


def apply_migrations(connection: sqlite3.Connection) -> int:
    """Bring ``connection`` to ``SCHEMA_VERSION`` and return the final version."""
    connection.executescript(BASE_SCHEMA)
    version = current_version(connection)
    for number, script in MIGRATIONS:
        if number <= version:
            continue
        connection.executescript(script)
        version = number
    connection.execute(
        "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(version),),
    )
    # Also visible to tools that only read SQLite's built-in version pragma.
    connection.execute(f"PRAGMA user_version = {int(version)}")
    connection.commit()
    return version
