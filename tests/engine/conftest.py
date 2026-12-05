"""Synthetic datasets shared by the Phase 2 tests.

Each fixture covers one shape the profiler must handle: a classification
dataset with ids, categoricals and timestamps; a regression dataset; one with
missing values; one with free text and a constant; an imbalanced target; and two
frames with planted leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def classification_frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 200
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(n)],
            "age": rng.integers(18, 70, n).astype(float),
            "monthly_charges": np.round(rng.uniform(10, 120, n), 2),
            "contract": rng.choice(["month-to-month", "one_year", "two_year"], n),
            "signup_date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "churn": rng.choice(["no", "yes"], n, p=[0.8, 0.2]),
        }
    )


@pytest.fixture
def regression_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 300
    area = rng.uniform(40, 200, n)
    rooms = rng.integers(1, 6, n).astype(float)
    building_age = rng.integers(0, 60, n).astype(float)
    price = (
        50_000
        + 1_500 * area
        + 8_000 * rooms
        - 400 * building_age
        + rng.normal(0, 5_000, n)
    )
    return pd.DataFrame(
        {"area": area, "rooms": rooms, "building_age": building_age, "price": price}
    )


@pytest.fixture
def missing_frame(classification_frame) -> pd.DataFrame:
    frame = classification_frame.copy()
    frame.loc[frame.index[:40], "age"] = np.nan
    frame.loc[frame.index[:10], "contract"] = None
    return frame


@pytest.fixture
def text_frame() -> pd.DataFrame:
    n = 120
    return pd.DataFrame(
        {
            "ticket_id": [f"T{i:05d}" for i in range(n)],
            "message": [f"ticket {i} mentions billing page {i % 7}" for i in range(n)],
            "priority": ["low", "high"] * (n // 2),
            "resolved": [i % 2 for i in range(n)],
            "country": ["IE"] * n,
        }
    )


@pytest.fixture
def high_cardinality_frame() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    return pd.DataFrame(
        {
            "zip": [f"Z{i % 40:03d}" for i in range(200)],
            "value": rng.normal(size=200),
        }
    )


@pytest.fixture
def imbalanced_frame() -> pd.DataFrame:
    rng = np.random.default_rng(13)
    return pd.DataFrame(
        {
            "feature": rng.normal(size=200),
            "outcome": ["rare"] * 10 + ["common"] * 190,
        }
    )


@pytest.fixture
def leaky_frame() -> pd.DataFrame:
    target = ["no"] * 70 + ["yes"] * 30
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(100)],
            "churn": target,
            "churn_copy": list(target),
            "churn_reason": ["price", "support", "moved"] * 33 + ["price"],
            "plan_code": ["B" if value == "yes" else "A" for value in target],
            "usage": rng.uniform(0.0, 1.0, 100),
        }
    )


@pytest.fixture
def leaky_regression_frame(regression_frame) -> pd.DataFrame:
    frame = regression_frame.copy()
    frame["price_dup"] = frame["price"]
    frame["doubled_value"] = frame["price"] * 2.0 + 10.0
    return frame


# --- Phase 4 execution fixtures -------------------------------------------------


@pytest.fixture
def exec_classification_frame() -> pd.DataFrame:
    """A churn-like classification frame: numeric signal, categoricals, a date,
    an identifier, a copy of the target and missing values."""
    rng = np.random.default_rng(21)
    n = 240
    signal = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "noise": rng.normal(size=n),
            "segment": rng.choice(["core", "growth", "smb"], n),
            "weight": rng.uniform(10, 100, n),
            "signup": pd.date_range("2024-01-01", periods=n, freq="D"),
            "customer_ref": [f"R{i:05d}" for i in range(n)],
            "target_copy": np.where(signal > 0, "yes", "no"),
            "converted": np.where(signal + 0.6 * rng.normal(size=n) > 0.4, "yes", "no"),
        }
    )
    frame.loc[frame.index[:12], "weight"] = np.nan
    frame.loc[frame.index[12:18], "segment"] = None
    return frame


@pytest.fixture
def exec_regression_frame() -> pd.DataFrame:
    """A regression frame with a clean linear signal and a categorical."""
    rng = np.random.default_rng(22)
    n = 220
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "kind": rng.choice(["a", "b"], n),
            "yield_kg": 20 + 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.5, n),
        }
    )


@pytest.fixture
def exec_ordered_frame() -> pd.DataFrame:
    """A frame with a monotone timestamp and repeated groups."""
    n = 180
    rng = np.random.default_rng(23)
    return pd.DataFrame(
        {
            "when": pd.date_range("2023-01-01", periods=n, freq="D"),
            "account": [f"A{i // 6:03d}" for i in range(n)],
            "x": rng.normal(size=n),
            "value": rng.normal(size=n) * 2 + 5,
        }
    )
