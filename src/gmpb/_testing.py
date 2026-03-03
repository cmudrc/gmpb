"""Private helpers used by test-only GMPB compatibility checks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .problem import GMPB

FloatArray = npt.NDArray[np.float64]


def _as_array(name: str, value: npt.ArrayLike, shape: tuple[int, ...]) -> FloatArray:
    """Validate one array shape and normalize it to ``float64``.

    Args:
        name: Parameter name for error messages.
        value: Candidate array-like value.
        shape: Required exact shape.

    Returns:
        A copied ``float64`` array with the requested shape.

    Raises:
        ValueError: Raised when the shape is invalid.
    """
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}.")
    return np.array(array, dtype=float, copy=True)


def load_environment_snapshot(
    problem: GMPB,
    *,
    centers: npt.ArrayLike,
    heights: npt.ArrayLike,
    widths: npt.ArrayLike,
    theta: npt.ArrayLike,
    tau: npt.ArrayLike,
    eta: npt.ArrayLike,
    rotations: npt.ArrayLike,
    environment_index: int = 0,
    evaluations_in_environment: int = 0,
) -> None:
    """Load a complete benchmark state snapshot into a ``GMPB`` instance.

    This helper is private and exists only to support test-only compatibility
    checks against externally generated oracle data.

    Args:
        problem: The benchmark instance to update.
        centers: Component centers with shape ``(m, d)``.
        heights: Component heights with shape ``(m,)``.
        widths: Component width vectors with shape ``(m, d)``.
        theta: Component angles with shape ``(m,)``.
        tau: Component irregularity ``tau`` values with shape ``(m,)``.
        eta: Component irregularity coefficients with shape ``(m, 4)``.
        rotations: Component rotation matrices with shape ``(m, d, d)``.
        environment_index: Environment index to assign.
        evaluations_in_environment: Consumed evaluations in the current
            environment.

    Raises:
        ValueError: Raised when any snapshot array or counter is invalid.
    """
    if environment_index < 0:
        raise ValueError("environment_index must be non-negative.")
    if not 0 <= evaluations_in_environment < problem.config.change_frequency:
        raise ValueError(
            "evaluations_in_environment must be in [0, change_frequency).",
        )

    m = problem.config.m
    d = problem.config.d

    problem._centers = _as_array("centers", centers, (m, d))
    problem._heights = _as_array("heights", heights, (m,))
    problem._widths = _as_array("widths", widths, (m, d))
    problem._theta = _as_array("theta", theta, (m,))
    problem._tau = _as_array("tau", tau, (m,))
    problem._eta = _as_array("eta", eta, (m, 4))
    problem._rotations = _as_array("rotations", rotations, (m, d, d))
    problem._environment_index = int(environment_index)
    problem._evaluations_in_environment = int(evaluations_in_environment)
