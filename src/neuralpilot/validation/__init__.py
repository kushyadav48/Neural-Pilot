"""Constraint validation and the final validation report.

Modules:

- ``constraints.py``  hard and soft constraint checks on measured attempts
                      (metric floor, latency, train time, model size,
                      interpretability, CV spread).
- ``report.py``       ``ValidationReport`` assembly, including the constraint
                      table and the Pareto front.

Every compared value is measured by the engine, never supplied by an LLM.
"""
