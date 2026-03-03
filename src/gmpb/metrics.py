"""Performance metrics commonly reported for GMPB experiments."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

__all__ = ["end_of_env_error", "offline_error", "reshape_evaluation_history"]


def reshape_evaluation_history(
    values: npt.ArrayLike,
    environments: int,
    change_frequency: int,
) -> FloatArray:
    """Reshape a flat evaluation history into ``(T, change_frequency)``.

    Args:
        values: Flat evaluation history.
        environments: Number of environments ``T``.
        change_frequency: Evaluations per environment.

    Returns:
        A reshaped ``float64`` matrix.

    Raises:
        ValueError: Raised when the history length does not match ``T * theta``.
    """
    history = np.asarray(values, dtype=float)
    expected_size = environments * change_frequency
    if history.ndim != 1 or history.size != expected_size:
        raise ValueError("values must be flat with length environments * change_frequency.")
    return history.reshape(environments, change_frequency)


def _coerce_best_so_far(f_star: FloatArray, best_so_far: npt.ArrayLike) -> FloatArray:
    """Normalize best-so-far histories into a two-dimensional matrix.

    Args:
        f_star: Vector of optimal values, one per environment.
        best_so_far: Either a ``(T, theta)`` matrix or a flat vector of length
            ``T * theta``.

    Returns:
        A ``(T, theta)`` matrix.

    Raises:
        ValueError: Raised when the input shape is incompatible.
    """
    history = np.asarray(best_so_far, dtype=float)
    if history.ndim == 2:
        if history.shape[0] != f_star.size:
            raise ValueError("best_so_far must have one row per environment.")
        return history
    if history.ndim == 1:
        if history.size % f_star.size != 0:
            raise ValueError("Flat best_so_far must be divisible by len(f_star).")
        return history.reshape(f_star.size, history.size // f_star.size)
    raise ValueError("best_so_far must be one- or two-dimensional.")


def offline_error(f_star: npt.ArrayLike, best_so_far: npt.ArrayLike) -> float:
    """Compute the GMPB offline error.

    Args:
        f_star: Optimal objective value for each environment.
        best_so_far: Best-so-far objective values over all evaluations.

    Returns:
        The average offline error across all evaluations.
    """
    optimum = np.asarray(f_star, dtype=float)
    if optimum.ndim != 1:
        raise ValueError("f_star must be one-dimensional.")
    history = _coerce_best_so_far(optimum, best_so_far)
    return float(np.mean(optimum[:, None] - history))


def end_of_env_error(f_star: npt.ArrayLike, best_end: npt.ArrayLike) -> float:
    """Compute the average best-before-change error across environments.

    Args:
        f_star: Optimal objective value for each environment.
        best_end: Best objective value at the end of each environment.

    Returns:
        The average end-of-environment error.
    """
    optimum = np.asarray(f_star, dtype=float)
    terminal = np.asarray(best_end, dtype=float)
    if optimum.ndim != 1 or terminal.ndim != 1:
        raise ValueError("f_star and best_end must both be one-dimensional.")
    if optimum.shape != terminal.shape:
        raise ValueError("f_star and best_end must have the same shape.")
    return float(np.mean(optimum - terminal))
