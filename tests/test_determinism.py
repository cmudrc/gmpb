"""Tests for deterministic GMPB behavior under fixed seeds."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig


def _state_signature(problem: GMPB) -> tuple[int, tuple[tuple[float, ...], ...]]:
    """Capture the numeric benchmark state for equality checks.

    Args:
        problem: Benchmark instance to snapshot.

    Returns:
        A compact tuple representation.
    """
    state = problem.get_state()
    flattened_components: list[tuple[float, ...]] = []
    for component in state.components:
        flattened_components.append(
            (
                *component.c.tolist(),
                component.h,
                *component.w.tolist(),
                component.theta,
                component.tau,
                *component.eta.tolist(),
                *component.R.ravel().tolist(),
            )
        )
    return state.t, tuple(flattened_components)


def test_equal_seeds_match_initialization_and_trajectory() -> None:
    """The same seed should produce identical states and objective values."""
    config = GMPBConfig(d=3, m=4, change_frequency=4)
    first = GMPB(config, seed=123)
    second = GMPB(config, seed=123)
    probe = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, -1.0, 0.5],
            [-3.0, 2.0, 1.0],
        ]
    )

    assert _state_signature(first) == _state_signature(second)
    assert np.allclose(first.evaluate_batch(probe), second.evaluate_batch(probe))

    for _ in range(5):
        point = probe[0]
        assert first.evaluate(point) == second.evaluate(point)
        assert _state_signature(first) == _state_signature(second)


def test_reset_reuses_the_stored_seed() -> None:
    """Resetting without an override should reproduce the original state."""
    config = GMPBConfig(d=2, m=3, change_frequency=2, auto_step=False)
    problem = GMPB(config, seed=99)
    initial_signature = _state_signature(problem)

    problem.step_environment()
    problem.reset()

    assert _state_signature(problem) == initial_signature


def test_get_state_copy_protects_internal_arrays() -> None:
    """The default state snapshot should be defensive."""
    problem = GMPB(GMPBConfig(d=2, m=2, change_frequency=3, auto_step=False), seed=1)

    copied = problem.get_state(copy=True)
    copied.components[0].c[:] = 999.0

    live = problem.get_state(copy=False)
    assert not np.allclose(copied.components[0].c, live.components[0].c)
    assert live.t == 0
