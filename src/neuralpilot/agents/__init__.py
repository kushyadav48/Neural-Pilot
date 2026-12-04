"""The LLM reasoning layer: exactly four named agents.

Planned modules, implemented in a later phase:

- ``requirement_agent.py``  Requirement Understanding Agent: target, task type,
  constraint weights; asks one clarifying question when target confidence is low.
- ``planning_agent.py``     Planning Agent: one structured ``PlanSpec`` from the
  requirement, dataset meta-features, similar past runs and documentation.
- ``reflection_agent.py``   Reflection Agent: the weakest block of the measured
  attempt and a suggested change.
- decision                  Taken over by deterministic routing in ``graph/decision.py``;
  the ``accept | refine | replan | stop`` contract and its guardrails are kept.

The public surface mirrors the reference package: ``generate_plan``,
``reflect``, ``needs_clarification`` and ``understand_requirement``.
"""
