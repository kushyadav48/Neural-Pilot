"""Documentation knowledge layer (RAG over ``knowledge_sources/*.yaml``).

Planned modules:

- ``sources.py``       source documents and their metadata.
- ``chunks.py``        deterministic chunking.
- ``registry_cards.py`` one card per registry component.
- ``store.py``         Chroma-backed vector store under ``runs/knowledge``.
- ``ingest.py``        offline build: ``python -m neuralpilot.knowledge.ingest``.
- ``retrieve.py``      task- and registry-filtered passage retrieval.
- ``fetch.py``         bounded fetching of source documents.
- ``evaluate.py``      retrieval evaluation against ``tests/rag_eval``.

Until the index exists, the planner simply receives no passages.
"""
