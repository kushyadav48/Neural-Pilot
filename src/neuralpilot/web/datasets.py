"""Dataset uploads, validation and previews for the web application.

The browser uploads a CSV; this module writes it to ``data/`` under an opaque
id, parses it through the engine's loader, and profiles it through the same
dataset-metadata builder the agents read. The result is the dataset-information
panel: row/column counts, per-column roles, quality warnings and the
preliminary target candidates.

Uploading is the only place the web layer touches the filesystem with
user-supplied content. Ids are generated here (never taken from the client) and
they are the only key a later request may use, so a run cannot be pointed at an
arbitrary path. The original filename is kept for display only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from .. import config
from ..engine.dataset_metadata import build_dataset_metadata
from ..engine.loader import load_csv
from ..errors import DatasetLoadError

__all__ = [
    "DATASET_ID_PATTERN",
    "DatasetNotFoundError",
    "DatasetStore",
    "MAX_UPLOAD_BYTES",
]

# 256 MiB is a transport guard, not the analytical limit: the loader still
# enforces MAX_ROWS / MAX_COLS and rejects rather than truncating.
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
DATASET_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
_CHUNK = 1024 * 1024


class DatasetNotFoundError(LookupError):
    """The dataset id is unknown, or its file is no longer on disk."""


class DatasetStore:
    """Uploaded CSVs and their profiling records under one directory."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory) if directory is not None else Path(config.DATA_DIR)

    # --- Upload ---------------------------------------------------------------

    def save(self, filename: str | None, stream: BinaryIO) -> dict[str, Any]:
        """Write, validate and profile one upload; return its record."""
        display_name = _display_name(filename)
        if not display_name.lower().endswith(".csv"):
            raise DatasetLoadError("only .csv files are accepted")

        self.directory.mkdir(parents=True, exist_ok=True)
        dataset_id = uuid.uuid4().hex
        # One folder per upload keeps the original filename, which the engine's
        # loader records as the dataset's name. Ids never come from the client.
        folder = self.directory / dataset_id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / _safe_file_name(display_name)
        size = 0
        try:
            with path.open("wb") as handle:
                while True:
                    chunk = stream.read(_CHUNK)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise DatasetLoadError(
                            "the uploaded file is larger than the 256 MB limit"
                        )
                    handle.write(chunk)
            if size == 0:
                raise DatasetLoadError("the uploaded file is empty")
            summary = self.inspect(path, name=display_name)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

        record = {
            "dataset_id": dataset_id,
            "name": display_name,
            "path": str(path.resolve()),
            "size_bytes": size,
            "uploaded_at": _utc_now(),
            **summary,
        }
        self._write_record(dataset_id, record)
        return record

    def inspect(self, path: Path, *, name: str) -> dict[str, Any]:
        """Load and profile a CSV for the dataset-information panel."""
        loaded = load_csv(path, name=name)
        metadata = build_dataset_metadata(loaded, objective="")
        quality = metadata.quality.model_dump(mode="json")
        columns = [
            {
                "name": column.name,
                "dtype": column.dtype,
                "kind": column.kind,
                "role": _role(column),
                "n_unique": column.n_unique,
                "missing_pct": column.missing_pct,
                "is_high_cardinality": column.high_cardinality,
            }
            for column in metadata.columns
        ]
        warnings = _unique([*loaded.warnings, *metadata.warnings])
        return {
            "summary": {
                "n_rows": metadata.n_rows,
                "n_cols": metadata.n_cols,
                "missing_pct": float(metadata.meta_features.missing_pct),
                "categorical_ratio": float(metadata.meta_features.categorical_ratio),
                "encoding": metadata.encoding,
                "delimiter": metadata.delimiter,
                "duplicate_rows": int(quality.get("n_duplicate_rows") or 0),
            },
            "columns": columns,
            "target_suggestions": [
                candidate.model_dump(mode="json")
                for candidate in metadata.target.candidates[:5]
            ],
            "quality": quality,
            "warnings": warnings,
            "notes": _unique([*metadata.assumptions, *warnings]),
        }

    # --- Lookup ---------------------------------------------------------------

    def get(self, dataset_id: str) -> dict[str, Any]:
        """The stored record for an uploaded dataset, or raise."""
        key = str(dataset_id or "")
        if not DATASET_ID_PATTERN.match(key):
            raise DatasetNotFoundError("the dataset id is not recognised")
        path = self.directory / f"{key}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetNotFoundError("the uploaded dataset was not found") from exc
        dataset_path = Path(str(record.get("path") or ""))
        if not dataset_path.is_file():
            raise DatasetNotFoundError("the uploaded dataset file is no longer on disk")
        return record

    # --- Records --------------------------------------------------------------

    def _write_record(self, dataset_id: str, record: dict[str, Any]) -> None:
        path = self.directory / f"{dataset_id}.json"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, path)


# --- Helpers -------------------------------------------------------------------


def _display_name(filename: str | None) -> str:
    """A display filename with no directory component and no control characters."""
    name = Path(str(filename or "dataset.csv").replace("\\", "/")).name.strip()
    name = "".join(character for character in name if character.isprintable())
    return name[:180] or "dataset.csv"


def _safe_file_name(name: str) -> str:
    """A filesystem-safe copy of the upload's name; keeps ``churn.csv`` intact."""
    safe = re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(" .")
    if not safe.lower().endswith(".csv"):
        safe = f"{safe or 'dataset'}.csv"
    return safe[:180]


def _role(column: Any) -> str:
    if column.is_identifier:
        return "identifier"
    if column.is_constant:
        return "constant"
    if column.is_free_text:
        return "free text"
    if column.is_datetime:
        return "datetime"
    if column.is_categorical:
        return "categorical"
    if column.is_numeric:
        return "numeric"
    return str(column.kind)


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in seen:
            seen.add(text)
            kept.append(text)
    return kept


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
