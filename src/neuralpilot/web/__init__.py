"""FastAPI application and the vanilla-JS console.

Planned modules:

- ``app.py``      routes for the page, runtime config, runs, clarification,
                  retry, cancel and model download; versioned static assets.
- ``auth.py``     sign-up, sign-in, sign-out and session endpoints.
- ``history.py``  run-history helpers for the rail and the report.
- ``static/``     ``index.html``, ``css/app.css`` and the ES modules in ``js/``.

The UI is served by the same process as the API; no build step and no
frontend framework.
"""
