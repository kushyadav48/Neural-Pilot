"""Datasets a run needs, cached by path and never checkpointed.

The graph state stores the dataset's path and fingerprint only. Nodes ask this
store for the parsed frame; it loads the CSV through `engine.loader` on first
use and reuses it for every iteration. A resumed run in a new process reloads
the file, and the fingerprint check refuses a file that changed since
`create_run` so a checkpoint can never describe one dataset and measure another.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..engine.loader import LoadedDataset, load_csv
from ..errors import DatasetLoadError

__all__ = ["ResourceStore"]


class ResourceStore:
    """Process-local cache of parsed datasets, keyed by resolved path."""

    def __init__(self) -> None:
        self._datasets: dict[str, LoadedDataset] = {}

    def dataset(
        self, path: str | Path, *, fingerprint: str | None = None
    ) -> LoadedDataset:
        """The parsed dataset at ``path``, loaded once per process.

        ``fingerprint`` is the digest the checkpoint recorded; when it is given
        and differs from the file's, the run cannot continue.
        """
        resolved = str(Path(path).resolve())
        loaded = self._datasets.get(resolved)
        if loaded is None:
            loaded = load_csv(resolved)
            self._datasets[resolved] = loaded
        if fingerprint is not None and loaded.fingerprint != str(fingerprint):
            raise DatasetLoadError(
                "the dataset file changed after the run was created",
                details={"path": resolved},
            )
        return loaded

    def frame(self, path: str | Path, *, fingerprint: str | None = None) -> pd.DataFrame:
        return self.dataset(path, fingerprint=fingerprint).frame

    def forget(self, path: str | Path) -> None:
        self._datasets.pop(str(Path(path).resolve()), None)

    def __len__(self) -> int:
        return len(self._datasets)
