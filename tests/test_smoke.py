"""Smoke test for package version."""

import diffplace


def test_version() -> None:
    assert diffplace.__version__ == "0.1.0"
