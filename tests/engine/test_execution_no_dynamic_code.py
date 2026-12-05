"""The execution engine must never run generated code: no eval/exec/compile."""

from __future__ import annotations

import inspect
import re

from neuralpilot.engine import (
    data_loading,
    diagnostics,
    evaluation,
    explainability,
    feature_engineering,
    hpo,
    model_factory,
    persistence,
    preprocessing,
    runner,
    splits,
    training,
)

MODULES = (
    data_loading,
    splits,
    preprocessing,
    feature_engineering,
    model_factory,
    hpo,
    training,
    evaluation,
    explainability,
    persistence,
    diagnostics,
    runner,
)

# A dynamic-code call, but not an attribute call such as ``re.compile``.
_DYNAMIC_CALL = re.compile(r"(?<![.\w])(eval|exec|compile)\s*\(")


def test_engine_source_never_calls_eval_exec_or_compile():
    source = "".join(inspect.getsource(module) for module in MODULES)

    assert not _DYNAMIC_CALL.findall(source)
    assert "__import__(" not in source
