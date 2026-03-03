"""Tests for the private GMPB testing helpers."""

from __future__ import annotations

import numpy as np
import pytest

from gmpb import GMPB, GMPBConfig
from gmpb._testing import load_environment_snapshot


def test_load_environment_snapshot_replaces_the_internal_state() -> None:
    """A loaded snapshot should fully replace the benchmark's current state."""
    problem = GMPB(GMPBConfig(d=2, m=2, change_frequency=4, auto_step=False), seed=11)

    centers = np.array([[1.0, 2.0], [3.0, 4.0]])
    heights = np.array([10.0, 20.0])
    widths = np.array([[1.5, 2.5], [3.5, 4.5]])
    theta = np.array([0.1, 0.2])
    tau = np.array([0.3, 0.4])
    eta = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    rotations = np.array(
        [
            [[1.0, 0.0], [0.0, 1.0]],
            [[0.0, -1.0], [1.0, 0.0]],
        ]
    )

    load_environment_snapshot(
        problem,
        centers=centers,
        heights=heights,
        widths=widths,
        theta=theta,
        tau=tau,
        eta=eta,
        rotations=rotations,
        environment_index=3,
        evaluations_in_environment=2,
    )

    state = problem.get_state(copy=False)
    assert state.t == 3
    assert problem.evaluations_in_environment() == 2
    assert np.allclose(state.components[0].c, centers[0])
    assert np.isclose(state.components[1].h, heights[1])
    assert np.allclose(state.components[1].w, widths[1])
    assert np.isclose(state.components[0].theta, theta[0])
    assert np.isclose(state.components[1].tau, tau[1])
    assert np.allclose(state.components[0].eta, eta[0])
    assert np.allclose(state.components[1].R, rotations[1])


def test_load_environment_snapshot_rejects_invalid_shapes_and_counters() -> None:
    """Invalid snapshots should raise clear validation errors."""
    problem = GMPB(GMPBConfig(d=2, m=2, change_frequency=4, auto_step=False), seed=11)

    valid = {
        "centers": np.zeros((2, 2)),
        "heights": np.zeros(2),
        "widths": np.ones((2, 2)),
        "theta": np.zeros(2),
        "tau": np.zeros(2),
        "eta": np.zeros((2, 4)),
        "rotations": np.broadcast_to(np.eye(2), (2, 2, 2)),
    }
    invalid_centers = dict(valid)
    invalid_centers["centers"] = np.zeros((1, 2))

    with pytest.raises(ValueError):
        load_environment_snapshot(
            problem,
            **invalid_centers,
        )

    with pytest.raises(ValueError):
        load_environment_snapshot(
            problem,
            **valid,
            environment_index=-1,
        )

    with pytest.raises(ValueError):
        load_environment_snapshot(
            problem,
            **valid,
            evaluations_in_environment=4,
        )
