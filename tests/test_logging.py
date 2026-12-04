"""Logging infrastructure: level resolution and root configuration."""

import logging

import pytest

from neuralpilot import LOG_FORMAT, __version__, configure_logging, resolve_log_level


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

