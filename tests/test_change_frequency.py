"""Tests for automatic GMPB stepping behavior."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig


def test_scalar_evaluations_step_after_the_last_eval_in_an_environment() -> None:
    """The boundary evaluation should use the old environment, then step."""
    config = GMPBConfig(d=2, m=3, change_frequency=3)
    automatic = GMPB(config, seed=17)
    manual = GMPB(GMPBConfig(d=2, m=3, change_frequency=3, auto_step=False), seed=17)
    point = np.array([0.5, -1.0])

    expected = manual.evaluate(point)

    automatic.evaluate(point)
    automatic.evaluate(point)
    boundary_value = automatic.evaluate(point)

    assert np.isclose(boundary_value, expected)
    assert automatic.current_environment_index() == 1
    assert automatic.evaluations_in_environment() == 0


def test_batch_evaluation_splits_across_environment_boundaries() -> None:
    """Batches that cross a boundary should be evaluated in per-environment chunks."""
    config = GMPBConfig(d=2, m=4, change_frequency=3)
    automatic = GMPB(config, seed=29)
    manual = GMPB(GMPBConfig(d=2, m=4, change_frequency=3, auto_step=False), seed=29)
    points = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [4.0, 0.0],
            [5.0, 0.0],
            [6.0, 0.0],
            [7.0, 0.0],
        ]
    )

    expected_chunks: list[np.ndarray] = []
    start = 0
    consumed = 0
    while start < points.shape[0]:
        remaining = config.change_frequency - consumed
        chunk_size = min(remaining, points.shape[0] - start)
        stop = start + chunk_size
        expected_chunks.append(manual.evaluate_batch(points[start:stop]))
        consumed += chunk_size
        start = stop
        if consumed == config.change_frequency:
            manual.step_environment()
            consumed = 0

    values = automatic.evaluate_batch(points)
    expected = np.concatenate(expected_chunks)

    assert np.allclose(values, expected)
    assert automatic.current_environment_index() == 2
    assert automatic.evaluations_in_environment() == 2
