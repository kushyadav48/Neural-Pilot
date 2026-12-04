"""Constraint validation and the final validation report.

Planned modules:

- ``constraints.py``  hard and soft constraint checks on measured attempts
                      (metric floor, latency, train time, model size,
                      interpretability, CV spread).
- ``report.py``       ``ValidationReport`` assembly, including the constraint
                      table, the Pareto front and the closest infeasible attempt.

Every compared value is measured by the engine, never supplied by an LLM.
"""
