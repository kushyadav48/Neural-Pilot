"""Read-only helpers that shape agent input from dataset metadata.

The agents receive column summaries and measured results, never raw rows.
`meta_dict` accepts either `DatasetMetaFeatures` or the dict the graph state
keeps; `json_block` renders one prompt block with sorted keys, so two equal
inputs always produce byte-identical prompts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

__all__ = ["column", "column_names", "json_block", "meta_dict", "truncate"]


def meta_dict(meta_features: Any) -> dict[str, Any]:
    """The dataset metadata as a plain dict, whichever shape it arrived in."""
    if hasattr(meta_features, "to_dict"):
        return dict(meta_features.to_dict())
    return dict(meta_features or {})


def column_names(data: Mapping[str, Any]) -> list[str]:
    """The dataset's column names, in dataset order."""
    return [str(item["name"]) for item in _columns(data)]


def column(data: Mapping[str, Any], name: str | None) -> dict[str, Any] | None:
    """The summary of one column, or None when the dataset has no such column."""
    if not name:
        return None
    for item in _columns(data):
        if str(item["name"]) == str(name):
            return dict(item)
    return None


def _columns(data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        item
        for item in data.get("columns") or []
        if isinstance(item, Mapping) and item.get("name")
    ]


def json_block(title: str, value: Any) -> str:
    """One prompt block: a title line followed by sorted, indented JSON."""
    return f"{title}\n{json.dumps(value, indent=2, sort_keys=True, default=str)}"


def truncate(text: Any, limit: int) -> str:
    """`text` cut to `limit` characters, with an ellipsis when it was cut."""
    value = str(text or "").strip()
    if limit <= 0:
        return ""
    return value if len(value) <= limit else value[: limit - 1] + "…"
