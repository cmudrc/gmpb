"""Rotation helpers used by the GMPB benchmark."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def plane_pairs(d: int) -> tuple[tuple[int, int], ...]:
    """Return all unique coordinate planes for a ``d``-dimensional space.

    Args:
        d: Problem dimensionality.

    Returns:
        The lexicographically ordered ``(p, q)`` pairs with ``p < q``.
    """
    return tuple((p, q) for p in range(d - 1) for q in range(p + 1, d))


def random_orthonormal_matrix(d: int, rng: np.random.Generator) -> FloatArray:
    """Generate an orthonormal matrix using QR factorization.

    Args:
        d: Problem dimensionality.
        rng: Random number generator.

    Returns:
        A ``(d, d)`` orthonormal matrix.
    """
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return np.array(basis, dtype=float, copy=True)


def apply_givens_left(matrix: FloatArray, p: int, q: int, angle: float) -> None:
    """Apply one left-multiplied Givens rotation to ``matrix`` in place.

    Args:
        matrix: Matrix whose rows are rotated in place.
        p: First row index.
        q: Second row index.
        angle: Rotation angle in radians.
    """
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    row_p = matrix[p].copy()
    row_q = matrix[q].copy()
    matrix[p] = (cosine * row_p) - (sine * row_q)
    matrix[q] = (sine * row_p) + (cosine * row_q)


def update_rotation(
    matrix: npt.ArrayLike,
    angle: float,
    rng: np.random.Generator,
    pairs: Iterable[tuple[int, int]] | None = None,
) -> FloatArray:
    """Return the next GMPB rotation matrix for one component.

    Args:
        matrix: Current orthonormal matrix.
        angle: Rotation angle used for all Givens updates this step.
        rng: Random number generator.
        pairs: Optional explicit plane-pair ordering source.

    Returns:
        The updated rotation matrix.
    """
    updated = np.array(matrix, dtype=float, copy=True)
    pair_list = tuple(pairs) if pairs is not None else plane_pairs(updated.shape[0])
    if not pair_list:
        return updated

    for pair_index in rng.permutation(len(pair_list)):
        p, q = pair_list[int(pair_index)]
        apply_givens_left(updated, p, q, angle)
    return updated
