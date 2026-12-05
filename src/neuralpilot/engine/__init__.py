"""Execution engine: the deterministic half of the system (no LLM).

Modules, in pipeline order:

- ``loader.py``              CSV decoding, delimiter sniffing, numeric coercion.
- ``profiling.py``           column roles, missing/cardinality counts, meta-features.
- ``target_detection.py``    preliminary target ranking (not the final decision).
- ``data_quality.py``        missingness, duplicates, imbalance, identifiers, leakage.
- ``dataset_metadata.py``    the agent-facing metadata object built from the four.
- ``data_loading.py``        execution view: X/y, label encoding, leakage drops.
- ``splits.py``              stratified/random/group/time holdout + CV folds, seeded.
- ``preprocessing.py``       imputation, scaling, encoding, datetime transforms.
- ``feature_engineering.py`` PolynomialFeatures, SelectKBest, PCA with guardrails.
- ``model_factory.py``       sklearn/XGBoost/CatBoost construction, GPU detection.
- ``hpo.py``                 Optuna random/TPE search over registry ranges.
- ``training.py``            baseline/tuned fitting, GPU->CPU fallback.
- ``evaluation.py``          accuracy/F1/R²/RMSE/MAE, CV summaries, latency.
- ``explainability.py``      SHAP summaries on request, native-importance fallback.
- ``persistence.py``         atomic joblib bundles in ``runs/models/<run_id>.joblib``.
- ``diagnostics.py``         stage timings, components, device, errors, fallbacks.
- ``runner.py``              composes one attempt from data load to saved model.

``runner.run_plan`` is the public entry point: agents choose a plan, this package
executes it and returns the measured evidence.
"""
