"""Decision Agent (§3.4, §4.4, Phase 6).

This is the fourth agent and, as in the reference architecture, it is a
deterministic rule table rather than an LLM call: the same score history, the
same weakest block and the same reflection always produce the same outcome. It
keeps the documented ``accept | refine | replan | stop`` contract.

Inputs (the Phase 6 contract): current composite score (the last entry of
``scores``), the historical scores, the weakest block, the iteration count and
plateau status (detected here, from the same history).

Rules, first match wins:

1. the run was cancelled by the user → ``stop`` (forced);
2. the run's compute budget is exhausted → ``stop`` (forced);
3. ``iteration >= max_iterations`` → ``stop`` (forced);
4. plateau on score or on a repeated weakest block → ``stop`` (forced);
5. a feasible best attempt exists, at least two iterations are done and the
   reflection proposes nothing → ``accept``;
6. the reflection proposes a change → ``refine``;
7. otherwise → ``replan``.

An infeasible best attempt is never accepted. The forced guardrails come before
acceptance, so a run that reaches its iteration cap or plateaus always ends.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from .. import config
from ..plateau import detect_plateau
from ..schemas import DecisionOutput, ReflectionOutput

__all__ = ["DEFAULT_LOOKBACK", "decide"]

logger = logging.getLogger(__name__)

DEFAULT_LOOKBACK = config.PLATEAU_LOOKBACK_ITERS


def decide(
    *,
    iteration: int,
    max_iterations: int,
    scores: Sequence[float] = (),
    weakest_blocks: Sequence[str] = (),
    reflection: ReflectionOutput | None = None,
    best_iteration: int | None = None,
    best_feasible: bool = True,
    cancelled: bool = False,
    budget_exhausted: bool = False,
) -> DecisionOutput:
    """Return the decision for this iteration, with its rationale."""
    if cancelled:
        return DecisionOutput(
            decision="stop",
            rationale="the run was cancelled by the user",
            forced=True,
        )
    if budget_exhausted:
        return DecisionOutput(
            decision="stop",
            rationale="the run's compute budget is exhausted",
            forced=True,
        )
    if iteration >= max_iterations:
        return DecisionOutput(
            decision="stop",
            rationale=(
                f"iteration {iteration} reached the cap of {max_iterations}, "
                "so the run stops"
            ),
            forced=True,
        )

    plateau = detect_plateau(scores, weakest_blocks)
    if plateau.plateau:
        return DecisionOutput(
            decision="stop",
            rationale=(
                f"the score has plateaued: {plateau.explanation}"
                if plateau.reason == "score"
                else f"the weakest block has plateaued: {plateau.explanation}"
            ),
            forced=True,
        )

    proposed = _proposed(reflection)
    if best_iteration is not None and best_feasible and iteration >= 2 and not proposed:
        return DecisionOutput(
            decision="accept",
            rationale=(
                f"the best attempt (iteration {best_iteration}) is feasible and "
                "no reflection proposed a change worth another iteration"
            ),
        )
    if proposed:
        assert reflection is not None
        return DecisionOutput(
            decision="refine",
            rationale=(
                reflection.rationale
                or reflection.diagnosis
                or f"the reflection proposed '{reflection.proposed_action}'"
            ),
        )
    if best_iteration is not None and not best_feasible:
        return DecisionOutput(
            decision="replan",
            rationale=(
                f"the best attempt (iteration {best_iteration}) violates a hard "
                "constraint, so it cannot be accepted and the pipeline is re-planned"
            ),
        )
    if best_iteration is not None:
        return DecisionOutput(
            decision="replan",
            rationale=(
                f"only {iteration} iteration(s) are done; another plan is measured "
                "before the best attempt can be accepted"
            ),
        )
    return DecisionOutput(
        decision="replan",
        rationale=(
            "no feasible best attempt has been measured and the reflection has "
            "nothing actionable, so the pipeline is re-planned"
        ),
    )


def _proposed(reflection: ReflectionOutput | None) -> bool:
    """Whether the checked reflection asks for a concrete change."""
    if reflection is None:
        return False
    return reflection.proposed_action != "none" and bool(reflection.suggestions)
