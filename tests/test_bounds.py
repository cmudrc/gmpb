"""Tests for the reflection helpers."""

from __future__ import annotations

import numpy as np
import pytest

from gmpb.bounds import reflect_array, reflect_scalar


def test_reflect_scalar_matches_single_violation_equations() -> None:
    """One-step reflections should match the paper's piecewise rule."""
    assert reflect_scalar(-2.0, 0.0, 10.0) == 2.0
    assert reflect_scalar(13.0, 0.0, 10.0) == 7.0


def test_reflect_scalar_handles_multiple_violations() -> None:
    """Repeated reflection should keep iterating until the value is legal."""
    assert reflect_scalar(35.0, 0.0, 10.0) == 5.0
    assert reflect_scalar(-47.0, -5.0, 5.0) == -3.0


def test_reflect_array_returns_in_bounds() -> None:
    """Vector reflections should keep every element inside its interval."""
    values = np.array([-9.0, 0.0, 42.0])
    lower = np.array([-1.0, -2.0, 10.0])
    upper = np.array([1.0, 2.0, 20.0])

    reflected = reflect_array(values, lower, upper)

    assert np.all(reflected >= lower)
    assert np.all(reflected <= upper)
    assert np.allclose(reflected, np.array([-1.0, 0.0, 18.0]))


def test_reflect_scalar_rejects_invalid_bounds() -> None:
    """Invalid scalar intervals should raise a clear error."""
    with pytest.raises(ValueError):
        reflect_scalar(1.0, 2.0, 2.0)
