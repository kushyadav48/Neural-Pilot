"""Logging infrastructure: level resolution, text output and structured output."""

import json
import logging

import pytest

from neuralpilot import (
    LOG_FORMAT,
    JsonFormatter,
    __version__,
    configure_logging,
    resolve_log_level,
    structured_logging_enabled,
)


def test_version_is_exposed():
    assert __version__ == "0.1.0"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("DEBUG", logging.DEBUG),
        ("debug", logging.DEBUG),
        (" INFO ", logging.INFO),
        ("WARNING", logging.WARNING),
        ("nonsense", logging.INFO),
        (None, logging.INFO),
    ],
)
def test_resolve_log_level(name, expected, monkeypatch):
    monkeypatch.delenv("NEURALPILOT_LOG_LEVEL", raising=False)
    assert resolve_log_level(name) == expected


def test_resolve_log_level_reads_the_environment(monkeypatch):
    monkeypatch.setenv("NEURALPILOT_LOG_LEVEL", "debug")
    assert resolve_log_level(None) == logging.DEBUG

    monkeypatch.setenv("NEURALPILOT_LOG_LEVEL", "not-a-level")
    assert resolve_log_level(None) == logging.INFO


def test_configure_logging_sets_the_project_format():
    root = logging.getLogger()
    handlers_before = root.handlers[:]
    level_before = root.level
    try:
        assert configure_logging("DEBUG", force=True) == logging.DEBUG
        assert root.level == logging.DEBUG
        assert root.handlers, "basicConfig must install a handler"
        assert root.handlers[0].formatter is not None
        assert root.handlers[0].formatter._fmt == LOG_FORMAT
        assert "%(name)s" in LOG_FORMAT and "%(levelname)s" in LOG_FORMAT
    finally:
        for handler in root.handlers[:]:
            if handler not in handlers_before:
                root.removeHandler(handler)
        for handler in handlers_before:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(level_before)


def test_structured_logging_is_off_by_default(monkeypatch):
    monkeypatch.delenv("NEURALPILOT_LOG_JSON", raising=False)
    assert structured_logging_enabled() is False
    assert structured_logging_enabled(True) is True


@pytest.mark.parametrize("value", ["on", "1", "true", " ON "])
def test_the_environment_can_switch_on_json_logs(value, monkeypatch):
    monkeypatch.setenv("NEURALPILOT_LOG_JSON", value)
    assert structured_logging_enabled() is True


@pytest.mark.parametrize("value", ["off", "0", "false", ""])
def test_other_values_keep_the_text_format(value, monkeypatch):
    monkeypatch.setenv("NEURALPILOT_LOG_JSON", value)
    assert structured_logging_enabled() is False


def _record(**extra) -> logging.LogRecord:
    record = logging.LogRecord(
        name="neuralpilot.test",
        level=logging.WARNING,
        pathname=__file__,
        lineno=42,
        msg="iteration %s finished",
        args=(3,),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_emits_one_object_with_stable_keys():
    record = _record(run_id="run-1", iteration=3, node="execute")
    payload = json.loads(JsonFormatter().format(record))
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "neuralpilot.test"
    assert payload["message"] == "iteration 3 finished"
    assert payload["run_id"] == "run-1"
    assert payload["iteration"] == 3
    assert payload["node"] == "execute"
    assert payload["timestamp"].endswith("Z") or "+00:00" in payload["timestamp"]


def test_json_formatter_omits_absent_context_and_formats_tracebacks():
    plain = json.loads(JsonFormatter().format(_record()))
    assert set(plain) == {"timestamp", "level", "logger", "message"}

    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        record = logging.LogRecord(
            "neuralpilot.test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info()
        )
    payload = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in payload["exception"]


def test_configure_logging_can_emit_json(monkeypatch):
    root = logging.getLogger()
    handlers_before = root.handlers[:]
    level_before = root.level
    try:
        assert configure_logging("DEBUG", force=True, json_output=True) == logging.DEBUG
        formatter = root.handlers[0].formatter
        assert isinstance(formatter, JsonFormatter)
    finally:
        for handler in root.handlers[:]:
            if handler not in handlers_before:
                root.removeHandler(handler)
        for handler in handlers_before:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(level_before)


def test_the_environment_is_honoured_by_configure_logging(monkeypatch):
    monkeypatch.setenv("NEURALPILOT_LOG_JSON", "on")
    root = logging.getLogger()
    handlers_before = root.handlers[:]
    level_before = root.level
    try:
        configure_logging(force=True)
        assert isinstance(root.handlers[0].formatter, JsonFormatter)
        configure_logging(force=True, json_output=False)
        assert root.handlers[0].formatter._fmt == LOG_FORMAT
    finally:
        for handler in root.handlers[:]:
            if handler not in handlers_before:
                root.removeHandler(handler)
        for handler in handlers_before:
            if handler not in root.handlers:
                root.addHandler(handler)
        root.setLevel(level_before)

