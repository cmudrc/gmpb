"""Tests for the GMPB rotation helpers."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig
from gmpb.rotation import apply_givens_left, plane_pairs


def test_plane_pairs_cover_all_unique_coordinate_planes() -> None:
    """The helper should enumerate all p < q index pairs."""
    assert plane_pairs(1) == ()
    assert plane_pairs(4) == ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def test_apply_givens_left_rotates_rows_in_place() -> None:
    """A ninety-degree left rotation should swap rows with signs."""
    matrix = np.eye(2)

    apply_givens_left(matrix, 0, 1, np.pi / 2.0)

    assert np.allclose(matrix[0], np.array([0.0, -1.0]), atol=1e-12)
    assert np.allclose(matrix[1], np.array([1.0, 0.0]), atol=1e-12)


def test_rotation_matrices_remain_orthonormal_over_updates() -> None:
    """The benchmark should preserve orthonormality as environments change."""
    problem = GMPB(GMPBConfig(d=5, m=3, change_frequency=2), seed=321)

    for component in problem.get_state().components:
        assert np.allclose(component.R.T @ component.R, np.eye(5), atol=1e-8)

    for _ in range(8):
        problem.step_environment()

    for component in problem.get_state().components:
        assert np.allclose(component.R.T @ component.R, np.eye(5), atol=1e-7)
