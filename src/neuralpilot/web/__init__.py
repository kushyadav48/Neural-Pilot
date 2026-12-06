"""FastAPI application and the vanilla-JS console.

Modules:

- ``app.py``      the page, the JSON API (datasets, runs, clarification,
                  progress, activity, report, model download, cancel, retry),
                  versioned static assets and the shared error shape.
- ``manager.py``  background execution per run, the read-only state inspector,
                  cancellation and the per-run web record behind the rail.
- ``datasets.py`` CSV uploads, validation and the dataset-information preview.
- ``views.py``    state → API payloads (status, progress, activity, metrics).

``static/`` holds ``index.html``, ``css/app.css``, the ES modules in ``js/`` and
the brand SVG. The UI is served by the same process as the API; there is no
build step and no frontend framework.
"""
