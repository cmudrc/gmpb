"""Tests for the curated public API."""

from __future__ import annotations

import gmpb as package
from gmpb.metrics import end_of_env_error, offline_error


def test_public_exports_match_the_curated_api() -> None:
    """Keep the top-level exports explicit and stable."""
    assert package.__all__ == ["GMPB", "GMPBConfig"]
    assert callable(offline_error)
    assert callable(end_of_env_error)
