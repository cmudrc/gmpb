"""Irregularity transform used by the GMPB objective."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def irregularity_transform(
    values: npt.ArrayLike,
    tau: float,
    eta: npt.ArrayLike,
    eps_log: float = 1e-12,
) -> FloatArray:
    """Apply the elementwise GMPB irregularity transform.

    This matches the piecewise definition from the GMPB paper, with the
    logarithm input clamped below by ``eps_log`` for numerical robustness.
    Exact zeros remain exact zeros.

    Args:
        values: Input array of any shape.
        tau: The irregularity ``tau`` parameter for the component.
        eta: Four irregularity coefficients.
        eps_log: Positive lower clamp for logarithm inputs.

    Returns:
        The transformed array with the same shape as ``values``.

    Raises:
        ValueError: Raised when ``eps_log`` is not positive or ``eta`` does not
            contain exactly four coefficients.
    """
    if eps_log <= 0:
        raise ValueError("eps_log must be positive.")

    eta_array = np.asarray(eta, dtype=float)
    if eta_array.shape != (4,):
        raise ValueError("eta must contain exactly four coefficients.")

    source = np.asarray(values, dtype=float)
    result = np.zeros_like(source)
    positive = source > 0.0
    negative = source < 0.0

    if not np.any(positive) and not np.any(negative):
        return result

    log_abs = np.zeros_like(source)
    nonzero = positive | negative
    log_abs[nonzero] = np.log(np.maximum(np.abs(source[nonzero]), eps_log))

    eta_1, eta_2, eta_3, eta_4 = (float(component) for component in eta_array)
    wave_positive = np.sin(eta_1 * log_abs) + np.sin(eta_2 * log_abs)
    wave_negative = np.sin(eta_3 * log_abs) + np.sin(eta_4 * log_abs)

    positive_magnitude = np.exp(log_abs + (tau * wave_positive))
    negative_magnitude = np.exp(log_abs + (tau * wave_negative))

    result[positive] = positive_magnitude[positive]
    result[negative] = -negative_magnitude[negative]
    return result
