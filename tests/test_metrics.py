"""Tests for the GMPB performance metrics."""

from __future__ import annotations

import numpy as np

from gmpb.metrics import end_of_env_error, offline_error, reshape_evaluation_history


def test_offline_error_accepts_matrix_and_flat_histories() -> None:
    """The offline error helper should support both accepted input layouts."""
    optimum = np.array([10.0, 9.0])
    history = np.array([[8.0, 8.5, 9.0], [7.0, 7.5, 8.0]])
    flat = history.ravel()
    expected = np.mean(np.array([2.0, 1.5, 1.0, 2.0, 1.5, 1.0]))

    assert np.isclose(offline_error(optimum, history), expected)
    assert np.isclose(offline_error(optimum, flat), expected)
    assert np.allclose(reshape_evaluation_history(flat, 2, 3), history)


def test_end_of_env_error_matches_the_mean_terminal_gap() -> None:
    """The end-of-environment error should average per-environment gaps."""
    optimum = np.array([10.0, 12.0, 11.0])
    terminal = np.array([9.5, 11.0, 10.0])

    assert np.isclose(end_of_env_error(optimum, terminal), 5.0 / 6.0)
