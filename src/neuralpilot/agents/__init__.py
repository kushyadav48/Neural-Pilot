"""The LLM reasoning layer: exactly four named agents (§4, Phase 6).

- ``requirement_agent.py``  Requirement Understanding Agent: target column,
  task type, objective weights and their confidence. It asks one clarifying
  question when target confidence is below 0.7; low weight confidence uses the
  defaults without asking.
- ``planning_agent.py``     Planning Agent: one structured ``PlanSpec`` from the
  requirement, dataset meta-features, similar past runs, measured attempts and
  documentation passages. On a refinement it changes only the reflected block.
- ``reflection_agent.py``   Reflection Agent: the weakest block of the measured
  attempt and a checked suggestion for improving it.
- ``decision_agent.py``     Decision Agent: the ``accept | refine | replan |
  stop`` contract as a deterministic rule table with the iteration-cap and
  plateau guardrails, exactly as the reference retired its LLM call.

The transport those agents share is ``neuralpilot.llm_langchain``: a
LangChain chat model for Hugging Face Inference Providers or NVIDIA NIM,
structured output with a bounded JSON-repair fallback, transport retries and
optional LangSmith tracing. Each agent accepts a `StructuredCaller`, so the
suite runs deterministically with a fake caller and no API key.
"""
