"""Deterministic plateau detection (§4.5, §5.6).

A run has plateaued when either condition holds, checked in this order:

1. the composite score gained less than ``config.PLATEAU_SCORE_DELTA_PCT``
   (2%) over the last ``config.PLATEAU_LOOKBACK_ITERS`` (2) iterations; or
2. the same weakest block was identified in two consecutive reflections
   without a net score improvement between them.

Both checks are pure functions of the recorded history: no LLM, no floating
comparison tricks beyond the stated percentage, and the same history always
yields the same answer. The decision step turns a plateau into a forced
``stop``.

The relative gain is ``100·(latest − base) / |base|`` where ``base`` is the
score ``lookback`` iterations ago. With fewer than ``lookback + 1`` scores the
gain is undefined and nothing is a plateau yet. A zero baseline counts as an
infinite gain if the score is now positive, and as 0% if it is still zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from . import config

__all__ = [
    "PlateauReport",
    "detect_plateau",
    "relative_gain_pct",
    "score_plateau",
    "weakest_block_plateau",
]


@dataclass(frozen=True)
class PlateauReport:
    plateau: bool
    reason: Literal["score", "weakest_block"] | None
    gain_pct: float | None
    weakest_block: str | None
    explanation: str


def relative_gain_pct(
    scores: Sequence[float], *, lookback: int = config.PLATEAU_LOOKBACK_ITERS
) -> float | None:
    """Score gain (%) over the last ``lookback`` iterations, or None if too short."""
    window = max(1, int(lookback))
    if len(scores) < window + 1:
        return None
    base = float(scores[-(window + 1)])
    latest = float(scores[-1])
    if base == 0.0:
        return 0.0 if latest <= 0.0 else math.inf
    return 100.0 * (latest - base) / abs(base)


def score_plateau(
    scores: Sequence[float],
    *,
    lookback: int = config.PLATEAU_LOOKBACK_ITERS,
    delta_pct: float = config.PLATEAU_SCORE_DELTA_PCT,
) -> bool:
    """True when the score gain over ``lookback`` iterations is below ``delta_pct``."""
    gain = relative_gain_pct(scores, lookback=lookback)
    return gain is not None and gain < float(delta_pct)


def weakest_block_plateau(
    weakest_blocks: Sequence[str], scores: Sequence[float]
) -> bool:
    """True for two identical weakest blocks with no net score improvement."""
    if len(weakest_blocks) < 2 or len(scores) < 2:
        return False
    repeated = weakest_blocks[-1] == weakest_blocks[-2]
    return repeated and float(scores[-1]) <= float(scores[-2])


def detect_plateau(
    scores: Sequence[float],
    weakest_blocks: Sequence[str] = (),
    *,
    lookback: int = config.PLATEAU_LOOKBACK_ITERS,
    delta_pct: float = config.PLATEAU_SCORE_DELTA_PCT,
) -> PlateauReport:
    """Check both plateau conditions and explain the first one that holds."""
    window = max(1, int(lookback))
    gain = relative_gain_pct(scores, lookback=window)
    latest_block = weakest_blocks[-1] if weakest_blocks else None

    if score_plateau(scores, lookback=window, delta_pct=delta_pct):
        return PlateauReport(
            plateau=True,
            reason="score",
            gain_pct=gain,
            weakest_block=latest_block,
            explanation=(
                f"composite score gained {_fmt(gain)}% over the last {window} "
                f"iteration(s), below {float(delta_pct):g}%"
            ),
        )
    if weakest_block_plateau(weakest_blocks, scores):
        block = str(weakest_blocks[-1])
        return PlateauReport(
            plateau=True,
            reason="weakest_block",
            gain_pct=gain,
            weakest_block=block,
            explanation=(
                f"weakest block '{block}' was identified in two consecutive "
                "reflections without a net score improvement"
            ),
        )
    return PlateauReport(
        plateau=False,
        reason=None,
        gain_pct=gain,
        weakest_block=latest_block,
        explanation=(
            "no plateau: the score is still improving or the weakest block changed"
        ),
    )


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "inf"
    return f"{value:.2f}"
