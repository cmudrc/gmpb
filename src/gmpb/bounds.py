"""Reflection helpers used by the GMPB dynamics."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def reflect_scalar(value: float, lower: float, upper: float) -> float:
    """Reflect one scalar into an inclusive interval.

    The reflection rule matches the GMPB paper and repeats until the value
    lies inside the interval.

    Args:
        value: Candidate scalar value.
        lower: Inclusive lower bound.
        upper: Inclusive upper bound.

    Returns:
        The reflected scalar value.

    Raises:
        ValueError: Raised when ``lower >= upper``.
    """
    if lower >= upper:
        raise ValueError("lower must be strictly less than upper.")

    reflected = float(value)
    while reflected < lower or reflected > upper:
        reflected = (2.0 * lower) - reflected if reflected < lower else (2.0 * upper) - reflected
    return reflected


def reflect_array(
    values: npt.ArrayLike,
    lower: float | npt.ArrayLike,
    upper: float | npt.ArrayLike,
) -> FloatArray:
    """Reflect an array elementwise into inclusive bounds.

    Args:
        values: Candidate values.
        lower: Inclusive lower bound(s), broadcastable to ``values``.
        upper: Inclusive upper bound(s), broadcastable to ``values``.

    Returns:
        A reflected ``float64`` array with the same shape as ``values``.

    Raises:
        ValueError: Raised when bounds are invalid or not broadcastable.
    """
    reflected = np.array(values, dtype=float, copy=True)
    lower_array = np.broadcast_to(np.asarray(lower, dtype=float), reflected.shape)
    upper_array = np.broadcast_to(np.asarray(upper, dtype=float), reflected.shape)
    if np.any(lower_array >= upper_array):
        raise ValueError("Every lower bound must be strictly less than the upper bound.")

    while True:
        below = reflected < lower_array
        above = reflected > upper_array
        if not np.any(below) and not np.any(above):
            break
        reflected[below] = (2.0 * lower_array[below]) - reflected[below]
        reflected[above] = (2.0 * upper_array[above]) - reflected[above]
    return reflected
