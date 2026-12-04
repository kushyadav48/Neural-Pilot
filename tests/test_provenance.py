"""Reproducibility metadata: code version and the libraries that decide results."""

from neuralpilot import provenance


def test_every_tracked_library_is_reported():
    versions = provenance.lib_versions()
    assert set(versions) == set(provenance._TRACKED_PACKAGES)
    assert all(isinstance(value, str) and value for value in versions.values())


def test_library_versions_are_read_once():
    first = provenance.lib_versions()
    assert provenance.lib_versions() is first
    assert provenance.lib_versions.cache_info().maxsize == 1


def test_code_version_is_a_string_even_without_git():
    version = provenance.code_version()
    assert isinstance(version, str) and version.strip()
    # A checkout reports a SHA, optionally marked dirty; no git reports "unknown".
    assert version == "unknown" or len(version.replace("-dirty", "")) >= 7
