"""Deterministic registry of trusted ML components.

The Planning Agent (an LLM) may only *name* components from this registry; the
engine decides what those names mean. Everything here is fixed at import time
and free of randomness, so the same plan and dataset always resolve to the same
pipeline. Heavy libraries (scikit-learn, XGBoost, CatBoost) are imported when a
component is built, not when this module is imported.

Fallbacks are a fixed decision tree per category, never a similarity search:

- encoder: ``OrdinalEncoder`` at cardinality <= 10, else ``OneHotEncoder``;
- scaler: ``StandardScaler``;
- model family: ``RandomForest``, classifier or regressor by task type;
- tuner: ``OptunaRandom``.

Feature engineering has its own small registry. An operation that is not in it
is skipped with a diagnostic instead of being guessed at.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Literal, cast

from . import config
from .errors import InvalidPlanError, UnsupportedComponentError
from .schemas import FeatureEngineeringStep, PlanSpec, ProblemType

__all__ = [
    "CATEGORIES",
    "ComponentSpec",
    "FeatureEngineeringResolution",
    "ParamRule",
    "REGISTRY",
    "Resolution",
    "build_component",
    "component_names",
    "default_encoder",
    "default_model",
    "default_scaler",
    "default_tuner",
    "feature_engineering_names",
    "get_component",
    "is_feature_engineering",
    "is_registered",
    "resolve_component",
    "resolve_feature_engineering",
    "resolve_plan_components",
    "validate_component_params",
    "validate_feature_engineering_params",
]

Category = Literal["encoder", "scaler", "model_family", "tuner", "feature_engineering"]
CATEGORIES: tuple[Category, ...] = (
    "encoder",
    "scaler",
    "model_family",
    "tuner",
    "feature_engineering",
)
_TASKS = ("classification", "regression")


# --- Parameter rules -----------------------------------------------------------


@dataclass(frozen=True)
class ParamRule:
    """One accepted parameter: its type, allowed values and numeric bounds."""

    kind: Literal["bool", "int", "float", "number", "str", "choice"]
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: bool = False
    nullable: bool = False

    def check(self, name: str, value: Any) -> str | None:
        """Return a deterministic error message, or None when the value is valid."""
        if value is None:
            return None if self.nullable else f"'{name}' may not be null"
        if self.kind == "bool":
            if not isinstance(value, bool):
                return f"'{name}' must be a boolean"
            return None
        if self.kind in ("int", "float", "number"):
            if self.kind == "number":
                expected: tuple[type, ...] = (int, float)
            elif self.kind == "int":
                expected = (int,)
            else:
                expected = (float,)
            if isinstance(value, bool) or not isinstance(value, expected):
                label = "an integer" if self.kind == "int" else "a number"
                return f"'{name}' must be {label}"
            return self._bound_error(name, cast("int | float", value))
        if self.kind == "str":
            return None if isinstance(value, str) else f"'{name}' must be a string"
        if value not in self.choices:
            return f"'{name}' must be one of {list(self.choices)}"
        return None

    def _bound_error(self, name: str, value: int | float) -> str | None:
        if self.minimum is not None:
            below = value < self.minimum or (
                self.exclusive_minimum and value == self.minimum
            )
            if below:
                relation = ">" if self.exclusive_minimum else ">="
                return f"'{name}' must be {relation} {self.minimum:g}"
        if self.maximum is not None and value > self.maximum:
            return f"'{name}' must be <= {self.maximum:g}"
        return None


def _bool() -> ParamRule:
    return ParamRule("bool")


def _int(*, minimum: float | None = None, maximum: float | None = None) -> ParamRule:
    return ParamRule("int", minimum=minimum, maximum=maximum)


def _number(
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> ParamRule:
    return ParamRule(
        "number", minimum=minimum, maximum=maximum, exclusive_minimum=exclusive_minimum
    )


def _float(
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
) -> ParamRule:
    return ParamRule(
        "float", minimum=minimum, maximum=maximum, exclusive_minimum=exclusive_minimum
    )


def _choice(*choices: Any, nullable: bool = False) -> ParamRule:
    return ParamRule("choice", choices=choices, nullable=nullable)


# --- Components ----------------------------------------------------------------


@dataclass(frozen=True)
class ComponentSpec:
    """One trusted component: its name, category, parameters and estimator class.

    ``classes`` maps a task type (``classification`` / ``regression``) or
    ``default`` to a ``"module:Class"`` path resolved lazily at build time.
    Tuners have no estimator: they configure the HPO block, so ``classes`` is
    empty and ``buildable`` is False.
    """

    name: str
    category: Category
    library: str
    description: str
    params: dict[str, ParamRule] = field(default_factory=dict)
    classes: dict[str, str] = field(default_factory=dict)
    interpretability: str | None = None

    @property
    def buildable(self) -> bool:
        return bool(self.classes)

    def validate_params(self, params: Mapping[str, Any] | None = None) -> list[str]:
        """Deterministic parameter validation; returns every problem found."""
        values = dict(params or {})
        problems: list[str] = []
        for key in values:
            if key not in self.params:
                allowed = ", ".join(sorted(self.params)) or "none"
                problems.append(
                    f"'{key}' is not a {self.name} parameter (allowed: {allowed})"
                )
        for key, rule in self.params.items():
            if key not in values:
                continue
            problem = rule.check(key, values[key])
            if problem is not None:
                problems.append(problem)
        return problems

    def estimator_class(self, problem_type: ProblemType | None = None) -> type:
        key = "default" if "default" in self.classes else problem_type
        if key is None or key not in self.classes:
            raise InvalidPlanError(
                f"'{self.name}' needs a task type (classification or regression)"
            )
        module, _, attribute = self.classes[key].partition(":")
        return getattr(import_module(module), attribute)

    def build(
        self,
        *,
        problem_type: ProblemType | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> Any:
        """Validate ``params`` and instantiate the underlying estimator."""
        values = dict(params or {})
        problems = self.validate_params(values)
        if problems:
            raise InvalidPlanError(
                f"invalid parameters for '{self.name}': " + "; ".join(problems)
            )
        if not self.buildable:
            raise InvalidPlanError(
                f"'{self.name}' is a {self.category} component and has no estimator"
            )
        return self.estimator_class(problem_type)(**values)


def _spec(
    name: str,
    category: Category,
    library: str,
    description: str,
    *,
    params: dict[str, ParamRule] | None = None,
    classes: dict[str, str] | None = None,
    interpretability: str | None = None,
) -> ComponentSpec:
    return ComponentSpec(
        name=name,
        category=category,
        library=library,
        description=description,
        params=dict(params or {}),
        classes=dict(classes or {}),
        interpretability=interpretability,
    )


_MAX_ITERATIONS = _int(minimum=1, maximum=5000)
_LEARNING_RATE = _float(minimum=0.0, maximum=1.0, exclusive_minimum=True)
_OPTIONAL_MAX_DEPTH = ParamRule("int", minimum=1, maximum=1000, nullable=True)
_MIN_SAMPLES_LEAF = _int(minimum=1, maximum=100_000)
_MIN_SAMPLES_SPLIT = _int(minimum=2, maximum=100_000)
_MAX_FEATURES = _choice("sqrt", "log2", nullable=True)

REGISTRY: dict[Category, dict[str, ComponentSpec]] = {
    "encoder": {
        "OneHotEncoder": _spec(
            "OneHotEncoder",
            "encoder",
            "scikit-learn",
            "One column per category; the default for high-cardinality features.",
            params={
                "handle_unknown": _choice("ignore", "error", "infrequent_if_exist"),
                "sparse_output": _bool(),
                "drop": _choice("first", "if_binary", nullable=True),
            },
            classes={"default": "sklearn.preprocessing:OneHotEncoder"},
        ),
        "OrdinalEncoder": _spec(
            "OrdinalEncoder",
            "encoder",
            "scikit-learn",
            "One integer column; cheap, and the default for low-cardinality features.",
            params={
                "handle_unknown": _choice("error", "use_encoded_value"),
                "encoded_missing_value": _int(minimum=-1),
                "unknown_value": _int(minimum=-1),
            },
            classes={"default": "sklearn.preprocessing:OrdinalEncoder"},
        ),
    },
    "scaler": {
        "MinMaxScaler": _spec(
            "MinMaxScaler",
            "scaler",
            "scikit-learn",
            "Scales each feature into [0, 1]; sensitive to outliers.",
            params={"clip": _bool()},
            classes={"default": "sklearn.preprocessing:MinMaxScaler"},
        ),
        "RobustScaler": _spec(
            "RobustScaler",
            "scaler",
            "scikit-learn",
            "Centres on the median and scales by the interquartile range.",
            params={"with_centering": _bool(), "with_scaling": _bool(), "unit_variance": _bool()},
            classes={"default": "sklearn.preprocessing:RobustScaler"},
        ),
        "StandardScaler": _spec(
            "StandardScaler",
            "scaler",
            "scikit-learn",
            "Zero mean and unit variance; the default scaler.",
            params={"with_mean": _bool(), "with_std": _bool()},
            classes={"default": "sklearn.preprocessing:StandardScaler"},
        ),
    },
    "model_family": {
        "CatBoost": _spec(
            "CatBoost",
            "model_family",
            "catboost",
            "Gradient boosting with ordered target statistics.",
            params={
                "iterations": _MAX_ITERATIONS,
                "depth": _int(minimum=1, maximum=16),
                "learning_rate": _LEARNING_RATE,
                "l2_leaf_reg": _float(minimum=0.0, maximum=100.0),
            },
            classes={
                "classification": "catboost:CatBoostClassifier",
                "regression": "catboost:CatBoostRegressor",
            },
            interpretability="catboost",
        ),
        "DecisionTree": _spec(
            "DecisionTree",
            "model_family",
            "scikit-learn",
            "A single tree: the most interpretable non-linear model.",
            params={
                "max_depth": _OPTIONAL_MAX_DEPTH,
                "min_samples_leaf": _MIN_SAMPLES_LEAF,
                "min_samples_split": _MIN_SAMPLES_SPLIT,
                "max_features": _MAX_FEATURES,
            },
            classes={
                "classification": "sklearn.tree:DecisionTreeClassifier",
                "regression": "sklearn.tree:DecisionTreeRegressor",
            },
            interpretability="tree",
        ),
        "GradientBoosting": _spec(
            "GradientBoosting",
            "model_family",
            "scikit-learn",
            "Sequential boosted trees; strong on small and medium tabular data.",
            params={
                "n_estimators": _MAX_ITERATIONS,
                "learning_rate": _LEARNING_RATE,
                "max_depth": _int(minimum=1, maximum=32),
                "subsample": _float(minimum=0.0, maximum=1.0, exclusive_minimum=True),
                "min_samples_leaf": _MIN_SAMPLES_LEAF,
            },
            classes={
                "classification": "sklearn.ensemble:GradientBoostingClassifier",
                "regression": "sklearn.ensemble:GradientBoostingRegressor",
            },
            interpretability="gbm",
        ),
        "LinearModel": _spec(
            "LinearModel",
            "model_family",
            "scikit-learn",
            "Logistic or ordinary least squares regression; fully transparent.",
            params={"fit_intercept": _bool()},
            classes={
                "classification": "sklearn.linear_model:LogisticRegression",
                "regression": "sklearn.linear_model:LinearRegression",
            },
            interpretability="linear",
        ),
        "RandomForest": _spec(
            "RandomForest",
            "model_family",
            "scikit-learn",
            "Bagged trees; the default model family for either task.",
            params={
                "n_estimators": _MAX_ITERATIONS,
                "max_depth": _OPTIONAL_MAX_DEPTH,
                "min_samples_leaf": _MIN_SAMPLES_LEAF,
                "min_samples_split": _MIN_SAMPLES_SPLIT,
                "max_features": _MAX_FEATURES,
            },
            classes={
                "classification": "sklearn.ensemble:RandomForestClassifier",
                "regression": "sklearn.ensemble:RandomForestRegressor",
            },
            interpretability="random_forest",
        ),
        "XGBoost": _spec(
            "XGBoost",
            "model_family",
            "xgboost",
            "Regularised gradient boosting; the usual accuracy benchmark.",
            params={
                "n_estimators": _MAX_ITERATIONS,
                "learning_rate": _LEARNING_RATE,
                "max_depth": _int(minimum=1, maximum=32),
                "subsample": _float(minimum=0.0, maximum=1.0, exclusive_minimum=True),
                "colsample_bytree": _float(minimum=0.0, maximum=1.0, exclusive_minimum=True),
                "reg_lambda": _float(minimum=0.0),
            },
            classes={
                "classification": "xgboost:XGBClassifier",
                "regression": "xgboost:XGBRegressor",
            },
            interpretability="xgboost",
        ),
    },
    "tuner": {
        "NoTuning": _spec(
            "NoTuning",
            "tuner",
            "built-in",
            "No search: the model runs on its registry defaults.",
        ),
        "OptunaRandom": _spec(
            "OptunaRandom",
            "tuner",
            "optuna",
            "Optuna random sampler; the default tuner.",
        ),
        "OptunaTPE": _spec(
            "OptunaTPE",
            "tuner",
            "optuna",
            "Optuna tree-structured Parzen estimator; adapts to past trials.",
        ),
    },
    "feature_engineering": {
        "PolynomialFeatures": _spec(
            "PolynomialFeatures",
            "feature_engineering",
            "scikit-learn",
            "Adds interaction and power features up to a bounded degree.",
            params={
                "degree": _int(minimum=1, maximum=config.POLYNOMIAL_MAX_DEGREE),
                "interaction_only": _bool(),
                "include_bias": _bool(),
            },
            classes={"default": "sklearn.preprocessing:PolynomialFeatures"},
        ),
        "SelectKBest": _spec(
            "SelectKBest",
            "feature_engineering",
            "scikit-learn",
            "Keeps the k features with the strongest univariate score.",
            params={
                "k": _int(minimum=1),
                "score_func": _choice("f_classif", "f_regression"),
            },
            classes={"default": "sklearn.feature_selection:SelectKBest"},
        ),
        "PCA": _spec(
            "PCA",
            "feature_engineering",
            "scikit-learn",
            "Projects onto the principal components that keep the most variance.",
            params={
                "n_components": _number(minimum=0.0, exclusive_minimum=True),
                "whiten": _bool(),
            },
            classes={"default": "sklearn.decomposition:PCA"},
        ),
    },
}


# --- Registry access -----------------------------------------------------------


def _category_map(category: Category) -> dict[str, ComponentSpec]:
    if category not in REGISTRY:
        raise ValueError(f"unknown component category '{category}'")
    return REGISTRY[category]


def component_names(category: Category) -> list[str]:
    """Registered names of one category, in documentation order."""
    return list(_category_map(category))


def is_registered(category: Category, name: str | None) -> bool:
    if not name:
        return False
    return name.strip() in _category_map(category)


def get_component(category: Category, name: str) -> ComponentSpec:
    components = _category_map(category)
    spec = components.get(name.strip())
    if spec is None:
        raise UnsupportedComponentError(
            name,
            category=category,
            message=f"component '{name}' is not registered in category '{category}'",
        )
    return spec


def validate_component_params(
    category: Category, name: str, params: Mapping[str, Any] | None = None
) -> list[str]:
    """Validate a component's parameters; an unknown component is a problem."""
    try:
        spec = get_component(category, name)
    except UnsupportedComponentError as error:
        return [error.message]
    return spec.validate_params(params)


def build_component(
    category: Category,
    name: str,
    *,
    problem_type: ProblemType | None = None,
    params: Mapping[str, Any] | None = None,
) -> Any:
    """Instantiate a registered estimator (encoder, scaler, model or feature step)."""
    return get_component(category, name).build(problem_type=problem_type, params=params)


# --- Deterministic fallbacks ---------------------------------------------------


def default_encoder(n_unique: int) -> tuple[str, str]:
    """Encoder fallback for a categorical cardinality, with its reason."""
    if n_unique <= config.ENCODER_ORDINAL_MAX_CARDINALITY:
        return "OrdinalEncoder", (
            f"cardinality {n_unique} is at most {config.ENCODER_ORDINAL_MAX_CARDINALITY}, "
            "so the compact OrdinalEncoder is used"
        )
    return "OneHotEncoder", (
        f"cardinality {n_unique} exceeds {config.ENCODER_ORDINAL_MAX_CARDINALITY}, so an "
        "ordinal code would imply an ordering; OneHotEncoder is used"
    )


def default_scaler() -> tuple[str, str]:
    return "StandardScaler", "StandardScaler is the default scaler"


def default_model(problem_type: ProblemType) -> tuple[str, str]:
    if problem_type == "classification":
        estimator = "RandomForestClassifier"
    elif problem_type == "regression":
        estimator = "RandomForestRegressor"
    else:
        raise ValueError(f"unsupported problem type '{problem_type}'")
    return "RandomForest", (
        f"RandomForest is the default model family ({estimator} for {problem_type})"
    )


def default_tuner() -> tuple[str, str]:
    return "OptunaRandom", "OptunaRandom is the default tuner"


@dataclass(frozen=True)
class Resolution:
    """What a category request resolved to, and why it changed (if it did)."""

    category: Category
    requested: str | None
    selected: str
    reason: str
    is_fallback: bool

    def to_fallback(self) -> dict[str, Any]:
        """The `{requested, selected, reason}` record stored with a run."""
        return {
            "category": self.category,
            "requested": self.requested,
            "selected": self.selected,
            "reason": self.reason,
        }


def _default_for(
    category: Category, *, n_unique: int | None, problem_type: ProblemType | None
) -> tuple[str, str]:
    if category == "encoder":
        if n_unique is None:
            raise ValueError("an encoder fallback needs the categorical cardinality (n_unique)")
        return default_encoder(n_unique)
    if category == "scaler":
        return default_scaler()
    if category == "model_family":
        if problem_type is None:
            raise ValueError("a model-family fallback needs the task type (problem_type)")
        return default_model(problem_type)
    if category == "tuner":
        return default_tuner()
    raise ValueError(
        f"category '{category}' has no fallback; unknown feature-engineering steps are skipped"
    )


def resolve_component(
    category: Category,
    requested: str | None,
    *,
    n_unique: int | None = None,
    problem_type: ProblemType | None = None,
) -> Resolution:
    """Return the component to use for ``requested``, falling back if needed."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown component category '{category}'")
    name = (requested or "").strip()
    if name and is_registered(category, name):
        return Resolution(category, requested, name, "", False)

    selected, reason = _default_for(
        category, n_unique=n_unique, problem_type=problem_type
    )
    prefix = (
        f"requested {category} '{name}' is not in the registry; "
        if name
        else f"no {category} was requested; "
    )
    return Resolution(category, requested, selected, prefix + reason, True)


def resolve_plan_components(
    plan: PlanSpec, *, n_unique: int, problem_type: ProblemType
) -> tuple[PlanSpec, list[dict[str, Any]]]:
    """Substitute unregistered components in ``plan``; return it with the fallbacks.

    A substituted step loses the parameters of the component it replaced
    (they never applied to the new one). The input plan is not modified.
    """
    fallbacks: list[dict[str, Any]] = []
    steps = []
    for step in plan.preprocessing:
        resolution = resolve_component(
            step.category, step.component, n_unique=n_unique, problem_type=problem_type
        )
        if resolution.is_fallback:
            fallbacks.append(resolution.to_fallback())
            steps.append(step.model_copy(update={"component": resolution.selected, "params": {}}))
        else:
            steps.append(step)

    model = resolve_component("model_family", plan.model_family, problem_type=problem_type)
    if model.is_fallback:
        fallbacks.append(model.to_fallback())
    tuner = resolve_component("tuner", plan.tuning.component, problem_type=problem_type)
    if tuner.is_fallback:
        fallbacks.append(tuner.to_fallback())

    resolved = plan.model_copy(
        update={
            "preprocessing": steps,
            "model_family": model.selected,
            "tuning": plan.tuning.model_copy(update={"component": tuner.selected}),
        }
    )
    return resolved, fallbacks


# --- Feature engineering -------------------------------------------------------


def feature_engineering_names() -> list[str]:
    return component_names("feature_engineering")


def is_feature_engineering(name: str | None) -> bool:
    return is_registered("feature_engineering", name)


def get_feature_engineering(name: str) -> ComponentSpec:
    return get_component("feature_engineering", name)


def validate_feature_engineering_params(
    name: str, params: Mapping[str, Any] | None = None
) -> list[str]:
    return validate_component_params("feature_engineering", name, params)


@dataclass(frozen=True)
class FeatureEngineeringResolution:
    """Steps that survive, steps skipped, their warnings and param errors.

    Unknown operations are skipped with a warning. A known operation with
    invalid parameters is reported in ``errors`` so verification can reject the
    plan instead of silently dropping a step the planner deliberately chose.
    """

    kept: list[FeatureEngineeringStep]
    skipped: list[dict[str, Any]]
    warnings: list[str]
    errors: list[str]


def resolve_feature_engineering(
    steps: list[FeatureEngineeringStep] | None = None,
) -> FeatureEngineeringResolution:
    kept: list[FeatureEngineeringStep] = []
    skipped: list[dict[str, Any]] = []
    warnings: list[str] = []
    errors: list[str] = []

    for step in steps or []:
        if not is_feature_engineering(step.name):
            reason = f"'{step.name}' is not a registered feature-engineering operation"
            skipped.append({"name": step.name, "reason": reason})
            warnings.append(f"skipped feature engineering '{step.name}': {reason}")
            continue
        problems = validate_feature_engineering_params(step.name, step.params)
        if problems:
            errors.extend(
                f"invalid feature-engineering parameters for '{step.name}': {problem}"
                for problem in problems
            )
            continue
        kept.append(step)

    return FeatureEngineeringResolution(
        kept=kept, skipped=skipped, warnings=warnings, errors=errors
    )
