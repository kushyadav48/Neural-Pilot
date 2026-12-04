"""The component registry, its deterministic fallbacks and the feature registry."""

import pytest

from neuralpilot import config
from neuralpilot.errors import UnsupportedComponentError
from neuralpilot.registry import (
    build_component,
    component_names,
    default_encoder,
    default_model,
    default_scaler,
    default_tuner,
    feature_engineering_names,
    get_component,
    is_feature_engineering,
    is_registered,
    resolve_component,
    resolve_feature_engineering,
    resolve_plan_components,
    validate_component_params,
    validate_feature_engineering_params,
)
from neuralpilot.schemas import (
    FeatureEngineeringStep,
    PlanSpec,
    PreprocessingStep,
    TuningStrategy,
)

ENCODERS = ["OneHotEncoder", "OrdinalEncoder"]
SCALERS = ["MinMaxScaler", "RobustScaler", "StandardScaler"]
MODELS = [
    "CatBoost",
    "DecisionTree",
    "GradientBoosting",
    "LinearModel",
    "RandomForest",
    "XGBoost",
]
TUNERS = ["NoTuning", "OptunaRandom", "OptunaTPE"]
FEATURES = ["PolynomialFeatures", "SelectKBest", "PCA"]

MODEL_CLASSES = {
    "CatBoost": ("CatBoostClassifier", "CatBoostRegressor"),
    "DecisionTree": ("DecisionTreeClassifier", "DecisionTreeRegressor"),
    "GradientBoosting": ("GradientBoostingClassifier", "GradientBoostingRegressor"),
    "LinearModel": ("LogisticRegression", "LinearRegression"),
    "RandomForest": ("RandomForestClassifier", "RandomForestRegressor"),
    "XGBoost": ("XGBClassifier", "XGBRegressor"),
}


def make_plan(
    *,
    encoder: str = "OneHotEncoder",
    scaler: str = "StandardScaler",
    model_family: str = "RandomForest",
    tuner: str = "OptunaRandom",
    encoder_params: dict | None = None,
) -> PlanSpec:
    return PlanSpec(
        preprocessing=[
            PreprocessingStep(
                category="encoder", component=encoder, params=encoder_params or {}
            ),
            PreprocessingStep(category="scaler", component=scaler),
        ],
        model_family=model_family,
        tuning=TuningStrategy(component=tuner, n_trials=10),
    )


# --- Registry contents ---------------------------------------------------------


def test_registry_holds_exactly_the_supported_components():
    assert component_names("encoder") == ENCODERS
    assert component_names("scaler") == SCALERS
    assert component_names("model_family") == MODELS
    assert component_names("tuner") == TUNERS
    assert feature_engineering_names() == FEATURES


def test_every_registry_entry_describes_itself_and_sits_in_its_category():
    for category in ("encoder", "scaler", "model_family", "tuner", "feature_engineering"):
        assert component_names(category) == list(component_names(category))
        for name in component_names(category):
            spec = get_component(category, name)
            assert spec.name == name
            assert spec.category == category
            assert spec.library
            assert spec.description


def test_only_tuners_are_not_buildable():
    for category in ("encoder", "scaler", "model_family", "feature_engineering"):
        assert all(get_component(category, name).buildable for name in component_names(category))
    assert not any(get_component("tuner", name).buildable for name in TUNERS)


def test_an_unknown_component_is_rejected_with_its_category():
    with pytest.raises(UnsupportedComponentError) as error:
        get_component("scaler", "MaxAbsScaler")
    assert error.value.component == "MaxAbsScaler"
    assert error.value.details["category"] == "scaler"


def test_an_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="category"):
        component_names("reducer")


# --- Every registered component builds -----------------------------------------


@pytest.mark.parametrize("name", ENCODERS)
def test_every_encoder_builds(name):
    encoder = build_component("encoder", name)
    assert type(encoder).__name__ == name
    assert hasattr(encoder, "fit_transform")


@pytest.mark.parametrize("name", SCALERS)
def test_every_scaler_builds(name):
    scaler = build_component("scaler", name)
    assert type(scaler).__name__ == name
    assert hasattr(scaler, "fit_transform")


@pytest.mark.parametrize("name", MODELS)
def test_every_model_builds_the_estimator_of_each_task(name):
    classifier_name, regressor_name = MODEL_CLASSES[name]
    classifier = build_component("model_family", name, problem_type="classification")
    regressor = build_component("model_family", name, problem_type="regression")
    assert type(classifier).__name__ == classifier_name
    assert type(regressor).__name__ == regressor_name


@pytest.mark.parametrize("name", MODELS)
def test_a_model_needs_a_task_type(name):
    with pytest.raises(ValueError, match="task type"):
        build_component("model_family", name)


@pytest.mark.parametrize("name", TUNERS)
def test_tuners_are_registered_but_have_no_estimator(name):
    assert is_registered("tuner", name)
    with pytest.raises(ValueError, match="no estimator"):
        build_component("tuner", name)


@pytest.mark.parametrize("name", FEATURES)
def test_every_feature_engineering_component_builds(name):
    component = build_component("feature_engineering", name)
    assert type(component).__name__ == name
    assert hasattr(component, "fit_transform")


def test_default_parameters_are_applied():
    scaler = build_component("scaler", "StandardScaler", params={"with_mean": False})
    assert scaler.with_mean is False
    one_hot = build_component("encoder", "OneHotEncoder", params={"handle_unknown": "error"})
    assert one_hot.handle_unknown == "error"


# --- Parameter validation ------------------------------------------------------


def test_valid_parameters_pass_validation():
    assert validate_component_params("scaler", "StandardScaler", {"with_std": False}) == []
    assert (
        validate_feature_engineering_params("PCA", {"n_components": 0.9, "whiten": True}) == []
    )


def test_a_parameter_the_component_does_not_have_is_rejected():
    problems = validate_component_params("scaler", "StandardScaler", {"squash": True})
    assert problems and "not a StandardScaler parameter" in problems[0]
    assert "with_mean" in problems[0]


def test_a_parameter_of_the_wrong_type_is_rejected():
    problems = validate_component_params("scaler", "MinMaxScaler", {"clip": "yes"})
    assert problems == ["'clip' must be a boolean"]


def test_a_parameter_outside_its_bounds_is_rejected():
    problems = validate_component_params(
        "feature_engineering",
        "PolynomialFeatures",
        {"degree": config.POLYNOMIAL_MAX_DEGREE + 1},
    )
    assert problems == [f"'degree' must be <= {config.POLYNOMIAL_MAX_DEGREE:g}"]


def test_a_parameter_outside_its_choices_is_rejected():
    problems = validate_component_params(
        "encoder", "OneHotEncoder", {"handle_unknown": "explode"}
    )
    assert problems == [
        "'handle_unknown' must be one of ['ignore', 'error', 'infrequent_if_exist']"
    ]


def test_null_is_only_accepted_where_the_component_allows_it():
    assert validate_component_params("model_family", "DecisionTree", {"max_depth": None}) == []
    assert validate_component_params("model_family", "DecisionTree", {"min_samples_leaf": None})


def test_an_unknown_component_fails_parameter_validation():
    assert validate_component_params("tuner", "BayesSearch", {}) == [
        "component 'BayesSearch' is not registered in category 'tuner'"
    ]


def test_building_with_invalid_parameters_is_refused():
    with pytest.raises(ValueError, match="invalid parameters"):
        build_component("feature_engineering", "SelectKBest", params={"k": 0})


# --- Fallback rules ------------------------------------------------------------


@pytest.mark.parametrize("cardinality", [0, 1, 2, 10])
def test_encoder_fallback_is_ordinal_up_to_the_threshold(cardinality):
    name, reason = default_encoder(cardinality)
    assert name == "OrdinalEncoder"
    assert "OrdinalEncoder" in reason


@pytest.mark.parametrize("cardinality", [11, 40, 500])
def test_encoder_fallback_is_one_hot_above_the_threshold(cardinality):
    name, reason = default_encoder(cardinality)
    assert name == "OneHotEncoder"
    assert str(cardinality) in reason


def test_the_encoder_threshold_comes_from_config():
    name, _ = default_encoder(config.ENCODER_ORDINAL_MAX_CARDINALITY)
    assert name == "OrdinalEncoder"
    name, _ = default_encoder(config.ENCODER_ORDINAL_MAX_CARDINALITY + 1)
    assert name == "OneHotEncoder"


def test_scaler_model_and_tuner_defaults():
    assert default_scaler() == ("StandardScaler", "StandardScaler is the default scaler")
    assert default_model("classification") == (
        "RandomForest",
        "RandomForest is the default model family (RandomForestClassifier for classification)",
    )
    assert default_model("regression") == (
        "RandomForest",
        "RandomForest is the default model family (RandomForestRegressor for regression)",
    )
    assert default_tuner() == ("OptunaRandom", "OptunaRandom is the default tuner")


def test_default_model_rejects_an_unknown_task():
    with pytest.raises(ValueError, match="problem type"):
        default_model("clustering")


def test_a_registered_component_is_used_as_requested():
    resolution = resolve_component("scaler", "RobustScaler")
    assert resolution.selected == "RobustScaler"
    assert resolution.is_fallback is False
    assert resolution.reason == ""


def test_an_unknown_component_falls_back_and_records_requested_selected_and_reason():
    resolution = resolve_component("scaler", "MaxAbsScaler")
    assert resolution.is_fallback is True
    assert resolution.selected == "StandardScaler"
    assert resolution.requested == "MaxAbsScaler"
    assert "MaxAbsScaler" in resolution.reason
    assert "StandardScaler" in resolution.reason
    assert resolution.to_fallback() == {
        "category": "scaler",
        "requested": "MaxAbsScaler",
        "selected": "StandardScaler",
        "reason": resolution.reason,
    }


def test_an_absent_component_falls_back_and_says_so():
    resolution = resolve_component("encoder", None, n_unique=3)
    assert resolution.is_fallback is True
    assert resolution.selected == "OrdinalEncoder"
    assert resolution.requested is None
    assert resolution.reason.startswith("no encoder was requested")


def test_an_unknown_model_falls_back_by_task():
    classification = resolve_component("model_family", "Ridge", problem_type="classification")
    regression = resolve_component("model_family", "Ridge", problem_type="regression")
    assert classification.selected == regression.selected == "RandomForest"
    assert "RandomForestClassifier" in classification.reason
    assert "RandomForestRegressor" in regression.reason


def test_resolution_needs_the_encoder_cardinality_and_the_task_type():
    with pytest.raises(ValueError, match="cardinality"):
        resolve_component("encoder", "TargetEncoder")
    with pytest.raises(ValueError, match="task type"):
        resolve_component("model_family", "Ridge")


def test_feature_engineering_has_no_fallback():
    # A registered step resolves; an unknown one has no default to fall back to.
    assert resolve_component("feature_engineering", "PCA").selected == "PCA"
    with pytest.raises(ValueError, match="no fallback"):
        resolve_component("feature_engineering", "TargetEncoder")


def test_an_unknown_category_has_no_resolution():
    with pytest.raises(ValueError, match="category"):
        resolve_component("reducer", "PCA")


# --- Whole-plan resolution -----------------------------------------------------


def test_plan_resolution_substitutes_every_unregistered_component():
    plan = PlanSpec(
        preprocessing=[
            PreprocessingStep(
                category="encoder", component="TargetEncoder", params={"smoothing": 6}
            ),
            PreprocessingStep(category="scaler", component="MaxAbsScaler"),
        ],
        model_family="Ridge",
        tuning=TuningStrategy(component="Optuna", n_trials=10),
    )

    resolved, fallbacks = resolve_plan_components(
        plan, n_unique=3, problem_type="classification"
    )

    assert [step.component for step in resolved.preprocessing] == [
        "OrdinalEncoder",
        "StandardScaler",
    ]
    # Parameters of the replaced component never apply to the new one.
    assert resolved.preprocessing[0].params == {}
    assert resolved.model_family == "RandomForest"
    assert resolved.tuning.component == "OptunaRandom"
    assert resolved.tuning.n_trials == 10

    assert [record["category"] for record in fallbacks] == [
        "encoder",
        "scaler",
        "model_family",
        "tuner",
    ]
    assert all(record["reason"] for record in fallbacks)
    # The planner's plan is never mutated.
    assert plan.preprocessing[0].component == "TargetEncoder"
    assert plan.model_family == "Ridge"


def test_a_fully_registered_plan_resolves_unchanged_and_without_fallbacks():
    plan = make_plan(encoder="OrdinalEncoder", model_family="XGBoost")
    resolved, fallbacks = resolve_plan_components(
        plan, n_unique=12, problem_type="regression"
    )
    assert fallbacks == []
    assert resolved.model_dump() == plan.model_dump()


def test_high_cardinality_selects_one_hot_only_for_a_fallback():
    plan = make_plan(encoder="TargetEncoder")
    resolved, fallbacks = resolve_plan_components(
        plan, n_unique=40, problem_type="classification"
    )
    assert resolved.preprocessing[0].component == "OneHotEncoder"
    assert fallbacks[0]["selected"] == "OneHotEncoder"
    assert "40" in fallbacks[0]["reason"]


# --- Feature-engineering registry ----------------------------------------------


def test_an_unknown_feature_engineering_step_is_skipped_with_a_warning():
    result = resolve_feature_engineering([FeatureEngineeringStep(name="TargetEncoder")])

    assert result.kept == []
    assert result.errors == []
    assert result.skipped[0]["name"] == "TargetEncoder"
    assert "not a registered feature-engineering operation" in result.skipped[0]["reason"]
    assert result.warnings == [
        "skipped feature engineering 'TargetEncoder': 'TargetEncoder' is not a "
        "registered feature-engineering operation"
    ]


def test_known_feature_engineering_steps_are_kept_in_order():
    steps = [
        FeatureEngineeringStep(name="PCA", params={"n_components": 0.9}),
        FeatureEngineeringStep(name="PolynomialFeatures", params={"degree": 2}),
    ]
    result = resolve_feature_engineering(steps)

    assert [step.name for step in result.kept] == ["PCA", "PolynomialFeatures"]
    assert result.skipped == [] and result.warnings == [] and result.errors == []


def test_invalid_feature_engineering_parameters_are_errors_not_warnings():
    result = resolve_feature_engineering(
        [FeatureEngineeringStep(name="SelectKBest", params={"k": 0})]
    )
    assert result.kept == []
    assert result.warnings == []
    assert result.errors == [
        "invalid feature-engineering parameters for 'SelectKBest': 'k' must be >= 1"
    ]


def test_no_feature_engineering_steps_is_a_no_op():
    result = resolve_feature_engineering()
    assert (result.kept, result.skipped, result.warnings, result.errors) == ([], [], [], [])


def test_feature_engineering_nameship():
    assert is_feature_engineering("PCA")
    assert not is_feature_engineering("StandardScaler")
    assert not is_feature_engineering(None)
