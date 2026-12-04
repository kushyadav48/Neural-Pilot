"""Safe CSV ingestion for uploaded datasets.

The loader is the only place raw bytes become a DataFrame, so every input
problem the later phases rely on is normalised here:

- encoding: UTF-8 (with or without BOM) first, then CP1252 and Latin-1. A
  fallback is recorded as a warning because it can silently change characters.
- delimiter: sniffed from a bounded sample, with a header-count fallback for
  semicolon or tab separated exports.
- malformed input: empty files, empty/duplicate headers, rows whose field count
  differs from the header, and parser failures raise ``DatasetLoadError``.
- limits: more than ``config.MAX_ROWS`` / ``config.MAX_COLS`` is rejected rather
  than truncated, so a run never silently studies a subset.
- missing values: empty cells plus pandas' NA tokens and ``config.NA_TOKENS``
  become NaN, including values quoted as ``"NA"``.
- numeric text: a column whose values are at least
  ``config.NUMERIC_COERCION_MIN_SHARE`` numeric is converted, handling
  thousands separators and decimal commas. Leading-zero codes are preserved.

The frame is built from the file, never from the caller's data, so the uploaded
dataset is left untouched. ``LoadedDataset`` also carries the fingerprint,
encoding, delimiter and the assumptions the parsing made, which is what the
dataset metadata object records for the agents.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pandas as pd

from .. import config
from ..errors import DatasetLoadError

__all__ = ["CSVSource", "LoadedDataset", "load_csv"]

CSVSource = str | Path | bytes | bytearray | IO[str] | IO[bytes]

_PARENTHESISED = re.compile(r"^\((.*)\)$")
_LEADING_ZERO = re.compile(r"^0\d+$")
_DECIMAL_COMMA = re.compile(r"^-?\d+,\d{1,2}$")
_THOUSANDS = re.compile(r"^-?\d{1,3}(,\d{3})+$")


@dataclass(frozen=True)
class LoadedDataset:
    """A parsed CSV plus the provenance and assumptions of parsing it."""

    frame: pd.DataFrame
    name: str
    encoding: str
    delimiter: str
    fingerprint: str
    warnings: list[str]
    assumptions: list[str]

    @property
    def n_rows(self) -> int:
        return int(self.frame.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.frame.shape[1])


def load_csv(
    source: CSVSource,
    *,
    name: str | None = None,
    max_rows: int | None = None,
    max_cols: int | None = None,
) -> LoadedDataset:
    """Parse ``source`` into a validated DataFrame.

    ``source`` may be a path, raw bytes, or an open binary/text stream. Limits
    default to ``config.MAX_ROWS`` / ``config.MAX_COLS``.
    """
    row_limit = config.MAX_ROWS if max_rows is None else int(max_rows)
    col_limit = config.MAX_COLS if max_cols is None else int(max_cols)
    if row_limit < 1 or col_limit < 1:
        raise DatasetLoadError("dataset limits must be positive")

    warnings: list[str] = []
    assumptions: list[str] = [
        "empty cells and NA-style tokens (including '?') are treated as missing",
    ]

    payload, default_name = _read_source(source)
    text, encoding = _decode(payload, warnings)
    if not text.strip():
        raise DatasetLoadError("the uploaded file is empty")

    delimiter = _detect_delimiter(text, warnings)
    header = _read_header(text, delimiter, col_limit)
    _scan_row_widths(text, delimiter, len(header))

    frame = _parse(text, delimiter, row_limit, len(header))
    frame.columns = header

    coerced = _coerce_numeric_columns(frame, warnings)
    if coerced:
        assumptions.append(
            "text columns that parse as numbers were converted to numeric: " + ", ".join(coerced)
        )

    empty_rows = int(frame.isna().all(axis=1).sum())
    if empty_rows:
        warnings.append(f"{empty_rows} row(s) are entirely empty and carry no values")
    if frame.shape[1] < config.MIN_DATASET_COLUMNS:
        warnings.append("dataset has fewer than two columns; a feature/target pair may be missing")
    if frame.shape[0] < 2:
        warnings.append("dataset has fewer than two rows")

    return LoadedDataset(
        frame=frame,
        name=name or default_name,
        encoding=encoding,
        delimiter=delimiter,
        fingerprint=_fingerprint(payload),
        warnings=warnings,
        assumptions=assumptions,
    )


# --- Reading and decoding -------------------------------------------------------


def _read_source(source: CSVSource) -> tuple[bytes | str, str]:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "uploaded dataset"
    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            return path.read_bytes(), path.name
        except OSError as exc:
            raise DatasetLoadError(
                f"could not read dataset file: {path.name}", details={"path": str(path)}
            ) from exc
    reader = getattr(source, "read", None)
    if reader is None:
        raise DatasetLoadError(f"unsupported dataset source: {type(source).__name__}")
    try:
        payload = reader()
    except OSError as exc:
        raise DatasetLoadError("could not read the uploaded dataset") from exc
    if isinstance(payload, str):
        return payload, "uploaded dataset"
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload), "uploaded dataset"
    raise DatasetLoadError(f"unsupported dataset payload: {type(payload).__name__}")


def _decode(payload: bytes | str, warnings: list[str]) -> tuple[str, str]:
    if isinstance(payload, str):
        return payload.lstrip("\ufeff"), "utf-8"
    for encoding in config.CSV_ENCODINGS:
        try:
            text = payload.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding not in ("utf-8", "utf-8-sig"):
            warnings.append(
                f"decoded with the fallback encoding {encoding!r}; accented values may differ"
            )
        return text.lstrip("\ufeff"), encoding
    # Latin-1 is in the candidate list and never fails, so this is unreachable.
    raise DatasetLoadError("could not decode the dataset with any supported encoding")


def _fingerprint(payload: bytes | str) -> str:
    raw = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# --- Structure validation ------------------------------------------------------


def _detect_delimiter(text: str, warnings: list[str]) -> str:
    sample = text[: config.CSV_SNIFF_BYTES]
    delimiter = ","
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters="".join(config.CSV_DELIMITERS)).delimiter
    except csv.Error:
        header = next((line for line in sample.splitlines() if line.strip()), "")
        counts = {candidate: header.count(candidate) for candidate in config.CSV_DELIMITERS}
        if any(counts.values()):
            delimiter = max(config.CSV_DELIMITERS, key=lambda candidate: counts[candidate])
    if delimiter not in config.CSV_DELIMITERS:
        delimiter = ","
    if delimiter != ",":
        warnings.append(f"non-comma delimiter {delimiter!r} detected")
    return delimiter


def _read_header(text: str, delimiter: str, max_cols: int) -> list[str]:
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        raw = next(reader)
    except StopIteration as exc:
        raise DatasetLoadError("the file has no header row") from exc

    names = [field.strip() for field in raw]
    if not names or all(not field for field in names):
        raise DatasetLoadError("the header row is empty")
    empty = [position for position, field in enumerate(names) if not field]
    if empty:
        raise DatasetLoadError(
            "the header contains empty column names", details={"columns": empty}
        )
    duplicates = sorted({field for field in names if names.count(field) > 1})
    if duplicates:
        raise DatasetLoadError(
            "the header contains duplicate column names", details={"columns": duplicates}
        )
    if len(names) > max_cols:
        raise DatasetLoadError(
            f"dataset has {len(names)} columns; the limit is {max_cols}",
            details={"columns": len(names), "max_cols": max_cols},
        )
    return names


def _scan_row_widths(text: str, delimiter: str, n_cols: int) -> None:
    """Reject rows whose field count differs from the header.

    The scan is bounded by ``config.CSV_MALFORMED_SCAN_ROWS`` so a very large
    upload is not read twice; pandas reports what remains.
    """
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    next(reader, None)
    checked = 0
    for line_no, row in enumerate(reader, start=2):
        if not row or (len(row) == 1 and not row[0].strip()):
            continue
        if len(row) != n_cols:
            raise DatasetLoadError(
                f"malformed CSV: row {line_no} has {len(row)} fields, expected {n_cols}",
                details={"line": line_no, "fields": len(row), "expected": n_cols},
            )
        checked += 1
        if checked >= config.CSV_MALFORMED_SCAN_ROWS:
            break


def _parse(text: str, delimiter: str, max_rows: int, n_cols: int) -> pd.DataFrame:
    try:
        # Everything is read as text and typed here, not by pandas' guesser, so
        # codes such as "007" survive and type inference is one reviewable
        # policy (`_coerce_numeric_columns`) rather than a parser side effect.
        frame = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            nrows=max_rows + 1,
            dtype="string",
            skipinitialspace=True,
            keep_default_na=True,
            na_values=list(config.NA_TOKENS),
        )
    except pd.errors.EmptyDataError as exc:
        raise DatasetLoadError("the file has no data rows") from exc
    except pd.errors.ParserError as exc:
        raise DatasetLoadError(f"malformed CSV: {exc}") from exc
    except (ValueError, UnicodeError) as exc:
        raise DatasetLoadError(f"could not parse the CSV: {exc}") from exc

    if frame.shape[1] != n_cols:
        raise DatasetLoadError(
            "malformed CSV: data rows do not match the header",
            details={"columns": int(frame.shape[1]), "expected": n_cols},
        )
    if len(frame) > max_rows:
        raise DatasetLoadError(
            f"dataset has more than {max_rows} rows; it is rejected rather than truncated",
            details={"max_rows": max_rows},
        )
    if frame.empty:
        raise DatasetLoadError("the file has a header but no data rows")
    return frame


# --- Numeric coercion ----------------------------------------------------------


def _coerce_numeric_columns(frame: pd.DataFrame, warnings: list[str]) -> list[str]:
    """Convert text columns that are almost entirely numeric.

    Thousands separators are removed; a column that uses decimal commas
    (``3,14`` with no dots) has its commas read as decimal points. Columns with
    leading-zero codes such as ``"007"`` are left alone so identifiers survive.
    """
    coerced: list[str] = []
    decimal_commas: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        present = series.dropna()
        if present.empty:
            continue
        raw = present.astype("string").str.strip()
        if raw.str.match(_LEADING_ZERO, na=False).any():
            continue
        decimal_comma = bool(
            raw.str.match(_DECIMAL_COMMA, na=False).any()
            and not raw.str.contains(".", regex=False, na=False).any()
            and not raw.str.match(_THOUSANDS, na=False).any()
        )
        cleaned = _clean_numeric_text(series, decimal_comma=decimal_comma)
        numeric = pd.to_numeric(cleaned, errors="coerce")
        present_numeric = numeric[series.notna()]
        if present_numeric.notna().mean() < config.NUMERIC_COERCION_MIN_SHARE:
            continue
        frame[column] = numeric
        coerced.append(column)
        if decimal_comma:
            decimal_commas.append(column)

    if decimal_commas:
        warnings.append(
            "decimal commas read as decimal points: " + ", ".join(decimal_commas)
        )
    return coerced


def _clean_numeric_text(series: pd.Series, *, decimal_comma: bool) -> pd.Series:
    text = series.astype("string").str.strip()
    negative = text.str.match(_PARENTHESISED, na=False)
    text = text.mask(negative, "-" + text.str.slice(1, -1))
    if decimal_comma:
        text = text.str.replace(",", ".", regex=False)
    else:
        text = text.str.replace(",", "", regex=False)
    return text.str.replace(" ", "", regex=False)
