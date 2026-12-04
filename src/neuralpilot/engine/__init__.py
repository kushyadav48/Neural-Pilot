"""Execution engine: the deterministic half of the system (no LLM).

Planned modules, in pipeline order:

- ``loader.py``              CSV decoding, delimiter sniffing, numeric coercion.
- ``profiling.py``           column roles, missing/cardinality counts, meta-features.
- ``target_detection.py``    preliminary target ranking (not the final decision).
- ``data_quality.py``        missingness, duplicates, imbalance, identifiers, leakage.
- ``dataset_metadata.py``    the agent-facing metadata object built from the four.
- ``splits.py``              holdout (stratified/random/group/time), CV splitter,
                             HPO subsampling.
- ``preprocessing.py``       encoder/scaler construction and parameter validation.
- ``feature_engineering.py`` PolynomialFeatures, SelectKBest, PCA.
- ``model_factory.py``       estimator construction, class weights, GPU device.
- ``hpo.py``                 Optuna search spaces and tuning loops.
- ``training.py``            final fit and peak-RSS measurement.
- ``evaluation.py``          metric resolution, CV scoring, latency, model size.
- ``explainability.py``      SHAP summaries and model-native importance.
- ``tracking.py``            Tracker protocol and the no-op tracker.
- ``mlflow_tracker.py``      MLflow parent/child runs; errors never fail a run.
- ``progress.py``            progress callback protocol.
- ``runner.py``              composes the attempt: prepare, run, holdout.

``neuralpilot.execution.run_pipeline`` will remain the one-call compatibility
wrapper over this package.
"""
