"""Feature engineering built from the registry's trusted steps.

The planner may name ``PolynomialFeatures``, ``SelectKBest`` or ``PCA``; it may
never supply code. Each requested step becomes a scikit-learn transformer inside
the same pipeline as the preprocessor, so it is fitted on training rows only.

Two guardrails keep a plan executable instead of failing on a width it could not
know in advance:

- ``PolynomialFeatures`` is skipped (identity transform) when the encoded width
  exceeds ``config.POLYNOMIAL_MAX_INPUT_WIDTH``;
- ``SelectKBest`` clamps ``k`` and ``PCA`` clamps an integer ``n_components`` to
  the available width.

A skipped or clamped step is recorded on the transformer (``skipped_``,
``reason_``) and collected after fitting into the execution diagnostics, so the
skip is visible rather than silent. Unknown operations are skipped with a
warning; invalid parameters reject the plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.utils.validation import check_array

from .. import config, registry
from ..errors import InvalidPlanError
from ..schemas import FeatureEngineeringStep, ProblemType

__all__ = [
    "ClampedPCA",
    "ClampedSelectKBest",
    "FeatureEngineeringBuild",
    "GuardedPolynomialFeatures",
    "build_feature_engineering",
    "collect_feature_engineering_notes",
]

_DEFAULT_SELECT_K = 10


class GuardedPolynomialFeatures(BaseEstimator, TransformerMixin):
    """PolynomialFeatures that becomes a pass-through on very wide inputs."""

    def __init__(
        self,
        degree: int = 2,
        interaction_only: bool = False,
        include_bias: bool = False,
        max_input_width: int = config.POLYNOMIAL_MAX_INPUT_WIDTH,
    ) -> None:
        self.degree = degree
        self.interaction_only = interaction_only
        self.include_bias = include_bias
        self.max_input_width = max_input_width

    def fit(self, X, y=None):  # noqa: N803 - sklearn convention
        values = check_array(X, accept_sparse=True, dtype=None)
        self.n_features_in_ = int(values.shape[1])
        self.skipped_ = self.n_features_in_ > int(self.max_input_width)
        if self.skipped_:
            self.reason_ = (
                f"PolynomialFeatures skipped: encoded width {self.n_features_in_} "
                f"exceeds {self.max_input_width}"
            )
            self._inner = None
            return self
        self.reason_ = ""
        self._inner = PolynomialFeatures(
            degree=int(self.degree),
            interaction_only=bool(self.interaction_only),
            include_bias=bool(self.include_bias),
        ).fit(values)
        return self

    def transform(self, X):  # noqa: N803 - sklearn convention
        if self._inner is None:
            return X
        return self._inner.transform(X)

    def get_feature_names_out(self, input_features=None):
        if self._inner is None:
            if input_features is None:
                return np.asarray(
                    [f"x{i}" for i in range(getattr(self, "n_features_in_", 0))],
                    dtype=object,
                )
            return np.asarray(input_features, dtype=object)
        return self._inner.get_feature_names_out(input_features)


class ClampedSelectKBest(SelectKBest):
    """SelectKBest that clamps ``k`` to the number of available features."""

    k: Any

    def fit(self, X, y=None):  # noqa: N803 - sklearn convention
        requested: Any = self.k
        effective: Any = requested
        if isinstance(requested, (int, np.integer)):
            width = int(check_array(X, accept_sparse=True, dtype=None).shape[1])
            effective = min(int(requested), width)
            self.k = effective
        try:
            super().fit(X, y)
        finally:
            self.k = requested
        self.requested_k_ = requested
        self.effective_k_ = effective
        return self


class ClampedPCA(PCA):
    """PCA that clamps an integer ``n_components`` to the available width.

    PCA defines its own ``fit_transform`` (a Pipeline calls that for every step
    but the last), so both entry points clamp the same way.
    """

    n_components: Any

    def fit(self, X, y=None):  # noqa: N803 - sklearn convention
        requested: Any = self.n_components
        self.n_components = _clamped_components(requested, X)
        try:
            super().fit(X, y)
        finally:
            self.n_components = requested
        self.requested_n_components_ = requested
        return self

    def fit_transform(self, X, y=None, **params):  # noqa: N803 - sklearn convention
        requested = self.n_components
        self.n_components = _clamped_components(requested, X)
        try:
            transformed = super().fit_transform(X, y, **params)
        finally:
            self.n_components = requested
        self.requested_n_components_ = requested
        return transformed


@dataclass(frozen=True)
class FeatureEngineeringBuild:
    pipeline: Pipeline | None
    steps: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def build_feature_engineering(
    steps: Sequence[FeatureEngineeringStep] | None,
    *,
    problem_type: ProblemType,
) -> FeatureEngineeringBuild:
    """Validate and build the planned feature-engineering pipeline."""
    if problem_type not in ("classification", "regression"):
        raise ValueError(f"unsupported problem type '{problem_type}'")
    resolution = registry.resolve_feature_engineering(list(steps or []))
    if resolution.errors:
        raise InvalidPlanError(
            "feature engineering is not executable: " + "; ".join(resolution.errors)
        )

    transformers: list[tuple[str, Any]] = []
    described: list[dict[str, Any]] = []
    notes: list[str] = list(resolution.warnings)

    for step in resolution.kept:
        params = dict(step.params)
        if step.name == "PolynomialFeatures":
            transformer = GuardedPolynomialFeatures(
                degree=int(params.get("degree", config.POLYNOMIAL_MAX_DEGREE)),
                interaction_only=bool(params.get("interaction_only", False)),
                include_bias=bool(params.get("include_bias", False)),
            )
        elif step.name == "SelectKBest":
            score_func = params.get("score_func")
            if score_func is None:
                score_func = (
                    "f_classif" if problem_type == "classification" else "f_regression"
                )
                notes.append(
                    f"SelectKBest used '{score_func}' by default for {problem_type}"
                )
            transformer = ClampedSelectKBest(
                k=int(params.get("k", _DEFAULT_SELECT_K)), score_func=_score_func(score_func)
            )
        elif step.name == "PCA":
            transformer = ClampedPCA(
                n_components=params.get("n_components", 0.95),
                whiten=bool(params.get("whiten", False)),
            )
        else:  # pragma: no cover - resolution already rejects unknown names
            raise InvalidPlanError(f"'{step.name}' is not executable")
        transformers.append((_unique_key(step.name, transformers), transformer))
        described.append({"name": step.name, "params": params})

    pipeline = Pipeline(transformers) if transformers else None
    return FeatureEngineeringBuild(pipeline=pipeline, steps=described, notes=notes)


def collect_feature_engineering_notes(pipeline: Pipeline | None) -> list[str]:
    """Read the guardrail outcomes a fitted feature-engineering pipeline recorded."""
    if pipeline is None:
        return []
    notes: list[str] = []
    for _, step in pipeline.steps:
        if getattr(step, "skipped_", False):
            notes.append(str(getattr(step, "reason_", "feature step skipped")))
        if isinstance(step, ClampedSelectKBest):
            effective_k = getattr(step, "effective_k_", None)
            requested = getattr(step, "requested_k_", None)
            if (
                effective_k is not None
                and requested is not None
                and int(effective_k) < int(requested)
            ):
                notes.append(
                    f"SelectKBest k clamped from {requested} to {effective_k} "
                    "(fewer encoded features than requested)"
                )
        if isinstance(step, ClampedPCA):
            requested = getattr(step, "requested_n_components_", None)
            fitted = getattr(step, "n_components_", None)
            if (
                isinstance(requested, (int, np.integer))
                and fitted is not None
                and int(fitted) < int(requested)
            ):
                notes.append(
                    f"PCA n_components clamped from {requested} to {fitted}"
                )
    return notes


# --- Internals ------------------------------------------------------------------


def _clamped_components(requested: Any, features: Any) -> Any:
    if isinstance(requested, (int, np.integer)) and not isinstance(requested, bool):
        width = int(
            np.asarray(check_array(features, accept_sparse=True, dtype=None)).shape[1]
        )
        if int(requested) > width:
            return width
    return requested


def _score_func(name: str):
    if name == "f_classif":
        from sklearn.feature_selection import f_classif

        return f_classif
    if name == "f_regression":
        from sklearn.feature_selection import f_regression

        return f_regression
    raise InvalidPlanError(f"unsupported SelectKBest score function '{name}'")


def _unique_key(name: str, existing: list[tuple[str, Any]]) -> str:
    base = name.lower()
    used = {key for key, _ in existing}
    if base not in used:
        return base
    index = 2
    while f"{base}_{index}" in used:
        index += 1
    return f"{base}_{index}"
