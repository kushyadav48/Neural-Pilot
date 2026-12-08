"""FastAPI application: the single-page console and its JSON API.

Routes mirror the workflow, so every action the console offers is a real
request:

- ``POST /api/datasets`` uploads and validates a CSV
- ``GET  /api/datasets/{id}`` returns its validated description
- ``POST /api/runs`` creates a run and starts it in a background thread
- ``GET  /api/runs`` lists runs for the rail
- ``GET  /api/runs/{id}`` returns status, progress, activity, metrics and history
- ``GET  /api/runs/{id}/progress`` and ``/activity`` are the live slices
- ``POST /api/runs/{id}/clarify`` answers the run's one question
- ``POST /api/runs/{id}/cancel`` / ``/retry`` control the run
- ``GET  /api/runs/{id}/report`` returns the measured final report
- ``GET  /api/runs/{id}/model`` downloads the saved pipeline

Assets are served under a content-hashed prefix so a browser never mixes an old
stylesheet or module with a new page. There is no build step and no frontend
framework.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, NoReturn

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .. import __version__, config
from ..errors import NeuralPilotError
from .datasets import MAX_UPLOAD_BYTES, DatasetNotFoundError, DatasetStore
from .manager import RUN_ID_PATTERN, RunManager, RunNotFoundError, RunStateError
from .views import (
    build_activity,
    duration_seconds,
    progress_of,
    status_payload,
)

__all__ = ["app", "create_app"]

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class RunCreate(BaseModel):
    """The new-run form's payload."""

    dataset_id: str = Field(min_length=32, max_length=32)
    goal: str = Field(min_length=3, max_length=4000)
    budget_s: float | None = None
    max_iterations: int | None = None


class ClarifyRequest(BaseModel):
    answer: str = Field(min_length=1, max_length=500)


class VersionedAssets(StaticFiles):
    """Serve ``/assets/<version>/<path>`` and 404 any other version prefix."""

    def __init__(self, directory: str | Path, version: str) -> None:
        super().__init__(directory=str(directory), html=False)
        self.version = version

    async def get_response(self, path: str, scope: Any) -> Any:  # type: ignore[override]
        # StaticFiles normalises the path with os.path first, so Windows turns
        # the separators into backslashes before this runs.
        normalized = str(path).replace("\\", "/").lstrip("/")
        prefix, _, rest = normalized.partition("/")
        if prefix != self.version or not rest:
            raise HTTPException(status_code=404, detail="asset not found")
        response = await super().get_response(rest, scope)
        response.headers["cache-control"] = "public, max-age=31536000, immutable"
        return response


def _asset_version(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.name == "index.html":
            continue
        digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
        try:
            digest.update(path.read_bytes())
        except OSError:
            continue
    return digest.hexdigest()[:12]


def create_app(
    *,
    manager: RunManager | None = None,
    data_dir: str | Path | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """Build the application; tests inject their own manager and directories."""
    static = Path(static_dir) if static_dir is not None else STATIC_DIR
    version = _asset_version(static)
    index_html = (static / "index.html").read_text(encoding="utf-8").replace(
        "__ASSET_VERSION__", version
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        yield
        application.state.manager.close()

    application = FastAPI(
        title="Neural Pilot",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    application.state.manager = manager or RunManager()
    application.state.datasets = DatasetStore(data_dir)
    application.state.static_dir = static
    application.state.index_html = index_html

    # --- Error shape ---------------------------------------------------------

    @application.exception_handler(NeuralPilotError)
    async def neuralpilot_error(_request: Request, exc: NeuralPilotError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"error": exc.to_dict()})

    @application.exception_handler(DatasetNotFoundError)
    async def dataset_not_found(_request: Request, exc: DatasetNotFoundError) -> JSONResponse:
        return _error(404, "dataset_not_found", str(exc))

    @application.exception_handler(RunNotFoundError)
    async def run_not_found(_request: Request, exc: RunNotFoundError) -> JSONResponse:
        return _error(404, "run_not_found", str(exc))

    @application.exception_handler(RunStateError)
    async def run_state_error(_request: Request, exc: RunStateError) -> JSONResponse:
        return _error(409, "run_state_error", str(exc))

    @application.exception_handler(LookupError)
    async def lookup_error(_request: Request, exc: LookupError) -> JSONResponse:
        return _error(404, "not_found", str(exc) or "the resource was not found")

    @application.exception_handler(StarletteHTTPException)
    async def http_error(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        if isinstance(detail, dict) and "message" in detail:
            return JSONResponse(status_code=exc.status_code, content={"error": detail})
        return _error(exc.status_code, "http_error", str(detail))

    @application.exception_handler(RequestValidationError)
    async def validation_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        message = "The request is invalid."
        if errors:
            location = ".".join(str(part) for part in errors[0].get("loc", []) if part != "body")
            message = f"{location}: {errors[0].get('msg', message)}".strip(": ")
        return _error(422, "invalid_request", message)

    @application.exception_handler(ValueError)
    async def value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, "invalid_request", str(exc) or "the request is invalid")

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error on %s", request.url.path)
        return _error(500, "internal_error", "the server hit an unexpected error")

    # --- Pages and assets ----------------------------------------------------

    @application.get("/", include_in_schema=False)
    def index() -> HTMLResponse:
        return HTMLResponse(
            application.state.index_html, headers={"cache-control": "no-store"}
        )

    application.mount("/assets", VersionedAssets(static, version), name="assets")

    @application.get("/logo.svg", include_in_schema=False)
    def logo() -> FileResponse:
        return FileResponse(application.state.static_dir / "logo.svg", media_type="image/svg+xml")

    @application.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(
            application.state.static_dir / "favicon.svg", media_type="image/svg+xml"
        )

    # --- Runtime configuration ----------------------------------------------

    @application.get("/api/config")
    def runtime_config() -> dict[str, Any]:
        return {
            "version": __version__,
            "model": config.active_llm_model(),
            "llm_source": config.LLM_SOURCE,
            "budget": {
                "min_s": config.RUN_BUDGET_MIN_S,
                "max_s": config.RUN_BUDGET_MAX_S,
                "default_s": config.RUN_BUDGET_S,
                "step_s": 15 * 60,
            },
            "iterations": {
                "min": config.MAX_ITERATIONS_MIN,
                "max": config.MAX_ITERATIONS_MAX,
                "default": config.MAX_ITERATIONS,
            },
            "limits": {
                "max_rows": config.MAX_ROWS,
                "max_cols": config.MAX_COLS,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
            },
            "shap": bool(config.SHAP_ENABLED),
        }

    # --- Datasets ------------------------------------------------------------

    @application.post("/api/datasets", status_code=201)
    async def upload_dataset(
        request: Request, file: UploadFile = File(...)  # noqa: B008 - FastAPI form
    ) -> dict[str, Any]:
        store: DatasetStore = request.app.state.datasets
        try:
            record = await run_in_threadpool(store.save, file.filename, file.file)
        finally:
            await file.close()
        return _public_dataset(record)

    @application.get("/api/datasets/{dataset_id}")
    def get_dataset(request: Request, dataset_id: str) -> dict[str, Any]:
        store: DatasetStore = request.app.state.datasets
        return _public_dataset(store.get(dataset_id))

    # --- Runs ----------------------------------------------------------------

    @application.get("/api/runs")
    def list_runs(request: Request) -> dict[str, Any]:
        runs = _manager(request).list_runs(limit=40)
        return {"runs": runs, "count": len(runs)}

    @application.post("/api/runs", status_code=201)
    def create_run(request: Request, payload: RunCreate) -> dict[str, Any]:
        goal = payload.goal.strip()
        if len(goal) < 3:
            _fail(400, "invalid_objective", "Describe the prediction objective first.")
        record = request.app.state.datasets.get(payload.dataset_id)
        budget_s = _budget(payload.budget_s)
        max_iterations = _iterations(payload.max_iterations)
        run_id = _manager(request).start(
            dataset_path=record["path"],
            dataset_name=str(record.get("name") or "dataset.csv"),
            goal=goal,
            budget_s=budget_s,
            max_iterations=max_iterations,
            dataset_id=payload.dataset_id,
        )
        return _status(request, run_id)

    @application.get("/api/runs/{run_id}")
    def get_run(request: Request, run_id: str) -> dict[str, Any]:
        return _status(request, run_id)

    @application.get("/api/runs/{run_id}/progress")
    def get_progress(request: Request, run_id: str) -> dict[str, Any]:
        payload = _status(request, run_id)
        return {
            "run_id": payload["run"]["id"],
            "status": payload["run"]["status"],
            "iteration": payload["run"]["iteration"],
            "max_iterations": payload["run"]["max_iterations"],
            "progress": payload["progress"],
            "error": payload["run"]["error"],
        }

    @application.get("/api/runs/{run_id}/activity")
    def get_activity(request: Request, run_id: str) -> dict[str, Any]:
        run, state = _run_state(request, run_id)
        activity = build_activity(state)
        return {
            "run_id": run.get("id"),
            "status": run.get("status"),
            "progress": progress_of(state),
            "activity": activity,
            "count": len(activity),
        }

    @application.post("/api/runs/{run_id}/clarify")
    def clarify(request: Request, run_id: str, payload: ClarifyRequest) -> dict[str, Any]:
        answer = payload.answer.strip()
        if not answer:
            _fail(400, "invalid_answer", "Type the column name to continue.")
        _manager(request).clarify(_valid_run_id(run_id), answer)
        return _status(request, run_id)

    @application.post("/api/runs/{run_id}/cancel")
    def cancel(request: Request, run_id: str) -> dict[str, Any]:
        _manager(request).cancel(_valid_run_id(run_id))
        return _status(request, run_id)

    @application.post("/api/runs/{run_id}/retry", status_code=201)
    def retry(request: Request, run_id: str) -> dict[str, Any]:
        new_id = _manager(request).retry(_valid_run_id(run_id))
        return _status(request, new_id)

    @application.get("/api/runs/{run_id}/report")
    def get_report(request: Request, run_id: str) -> dict[str, Any]:
        run, state = _run_state(request, run_id)
        report = state.get("final_report")
        if not report:
            _fail(
                409,
                "report_not_ready",
                "This run has not produced a final report yet.",
                details={"status": run.get("status")},
            )
        return {
            "run_id": run.get("id"),
            "report": report,
            "meta": {
                "created_at": run.get("created_at"),
                "finished_at": run.get("finished_at"),
                "duration_s": duration_seconds(
                    run.get("created_at"), run.get("finished_at")
                ),
            },
        }

    @application.get("/api/runs/{run_id}/model")
    def download_model(request: Request, run_id: str) -> FileResponse:
        _run, state = _run_state(request, run_id)
        report = state.get("final_report") or {}
        path = state.get("model_path") or report.get("model_path")
        if not path or not str(path).endswith(".joblib") or not Path(str(path)).is_file():
            _fail(
                404,
                "model_not_available",
                "The fitted model is not available for this run yet.",
            )
        return FileResponse(
            str(path),
            media_type="application/octet-stream",
            filename=f"{_valid_run_id(run_id)}.joblib",
            headers={"cache-control": "no-store"},
        )

    return application


# --- Route helpers -----------------------------------------------------------------


def _public_dataset(record: dict[str, Any]) -> dict[str, Any]:
    """The client-facing dataset record; the stored path stays server-side."""
    return {key: value for key, value in record.items() if key != "path"}


def _manager(request: Request) -> RunManager:
    return request.app.state.manager


def _status(request: Request, run_id: str) -> dict[str, Any]:
    run, state = _run_state(request, run_id)
    meta = _manager(request).meta(str(run.get("id"))) or {}
    return status_payload(
        state,
        created_at=run.get("created_at"),
        finished_at=run.get("finished_at"),
        record_status=meta.get("status"),
        record_error=meta.get("error"),
    )


def _run_state(request: Request, run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    key = _valid_run_id(run_id)
    manager = _manager(request)
    state = manager.state(key)
    if state is None:
        _fail(404, "run_not_found", f"No run is stored under '{key}'.")
    meta = manager.meta(key) or {}
    return (
        {
            "id": key,
            "created_at": meta.get("created_at"),
            "finished_at": meta.get("finished_at"),
            "status": state.get("status"),
        },
        state,
    )


def _valid_run_id(run_id: str) -> str:
    key = str(run_id or "")
    if not RUN_ID_PATTERN.match(key):
        _fail(400, "invalid_run_id", "That run id is not valid.")
    return key


def _budget(value: float | None) -> float:
    budget = float(value if value is not None else config.RUN_BUDGET_S)
    if not (config.RUN_BUDGET_MIN_S <= budget <= config.RUN_BUDGET_MAX_S):
        _fail(
            400,
            "invalid_budget",
            (
                "The time limit must be between "
                f"{int(config.RUN_BUDGET_MIN_S // 60)} and "
                f"{int(config.RUN_BUDGET_MAX_S // 60)} minutes."
            ),
        )
    return budget


def _iterations(value: int | None) -> int:
    iterations = int(value if value is not None else config.MAX_ITERATIONS)
    if not (config.MAX_ITERATIONS_MIN <= iterations <= config.MAX_ITERATIONS_MAX):
        _fail(
            400,
            "invalid_iterations",
            (
                "The iteration cap must be between "
                f"{config.MAX_ITERATIONS_MIN} and {config.MAX_ITERATIONS_MAX}."
            ),
        )
    return iterations


def _fail(
    status: int, code: str, message: str, *, details: dict[str, Any] | None = None
) -> NoReturn:
    payload: dict[str, Any] = {"code": code, "message": message}
    if details:
        payload["details"] = details
    raise HTTPException(status_code=status, detail=payload)


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status, content={"error": {"code": code, "message": message}}
    )


app = create_app()
