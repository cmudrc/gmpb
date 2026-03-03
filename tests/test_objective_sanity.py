"""Sanity checks for the GMPB objective and irregularity transform."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig
from gmpb.irregularity import irregularity_transform


def test_irregularity_transform_is_identity_when_disabled() -> None:
    """Setting tau=0 and eta=0 should recover the original input."""
    values = np.array([-3.5, -0.25, 0.0, 0.5, 2.25])

    transformed = irregularity_transform(values, tau=0.0, eta=np.zeros(4))

    assert np.allclose(transformed, values)
    assert transformed[2] == 0.0


def test_objective_matches_manual_formula_when_irregularity_is_disabled() -> None:
    """The objective should reduce to the rotated conical form when tau=eta=0."""
    problem = GMPB(
        GMPBConfig(d=2, m=2, change_frequency=10, auto_step=False, use_rotation=False),
        seed=0,
    )
    problem._centers = np.array([[0.0, 0.0], [1.0, -1.0]])
    problem._heights = np.array([50.0, 40.0])
    problem._widths = np.array([[2.0, 3.0], [1.5, 4.0]])
    problem._theta = np.array([0.0, 0.0])
    problem._tau = np.array([0.0, 0.0])
    problem._eta = np.zeros((2, 4))
    problem._rotations = np.array([np.eye(2), np.eye(2)])

    point = np.array([1.0, 2.0])
    component_values = []
    for index in range(2):
        displacement = point - problem._centers[index]
        quadratic = np.sum(problem._widths[index] * displacement * displacement)
        component_values.append(problem._heights[index] - np.sqrt(quadratic))

    assert np.isclose(problem.evaluate(point), max(component_values))
