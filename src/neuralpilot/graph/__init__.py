"""LangGraph orchestration: state, nodes, pure routers, checkpointer.

Implemented now:

- ``state.py``      ``NPState`` (serialisable primitives, dicts and Pydantic models).

Planned modules, implemented in a later phase:

- ``context.py``    ``RunContext``: the live objects a node needs, never checkpointed.
- ``resources.py``  datasets and prepared splits, looked up by fingerprint or run id.
- ``nodes.py``      one function per step (understand, clarify, prepare,
                    retrieve_knowledge, start_iteration, plan, resolve_plan,
                    execute, reflect, decide, finalize, persist, fail).
- ``routing.py``    routing as pure functions of state.
- ``decision.py``   deterministic decision rules and their guardrails.
- ``build.py``      node wiring, SQLite checkpointer, error-guarded nodes.

Graph checkpoints live in ``runs/graph.sqlite3`` with one thread per run id.
"""
