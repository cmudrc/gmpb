"""Configuration objects for the GMPB benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _validate_range(name: str, bounds: tuple[float, float]) -> None:
    """Validate that a numeric range is well formed.

    Args:
        name: Human-readable field name for error messages.
        bounds: The inclusive lower and upper endpoints.

    Raises:
        ValueError: Raised when the bounds do not satisfy ``min < max``.
    """
    lower, upper = bounds
    if lower >= upper:
        raise ValueError(f"{name} must satisfy min < max.")


def _broadcast_bound(name: str, value: float | npt.ArrayLike, d: int) -> FloatArray:
    """Broadcast one bound specification to the full dimensionality.

    Args:
        name: Human-readable field name for error messages.
        value: A scalar or broadcastable array-like bound specification.
        d: The problem dimensionality.

    Returns:
        A writable ``float64`` array with shape ``(d,)``.

    Raises:
        ValueError: Raised when the value cannot be broadcast to ``(d,)``.
    """
    try:
        broadcast = np.broadcast_to(np.asarray(value, dtype=float), (d,))
    except ValueError as exc:
        raise ValueError(f"{name} must be broadcastable to shape ({d},).") from exc
    return np.array(broadcast, dtype=float, copy=True)


@dataclass(frozen=True, slots=True)
class GMPBConfig:
    """Define the benchmark parameters for one GMPB instance.

    Args:
        d: Number of decision variables.
        m: Number of components.
        T: Nominal number of environments used by reporting code.
        change_frequency: Fitness evaluations consumed per environment.
        lb: Lower search bounds, scalar or broadcastable vector.
        ub: Upper search bounds, scalar or broadcastable vector.
        h_range: Inclusive height range.
        w_range: Inclusive width range.
        theta_range: Inclusive angle range.
        tau_range: Inclusive irregularity ``tau`` range.
        eta_range: Inclusive irregularity ``eta`` range.
        s_tilde: Shift severity.
        h_tilde: Height severity.
        w_tilde: Width severity.
        theta_tilde: Angle severity.
        tau_tilde: ``tau`` severity.
        eta_tilde: ``eta`` severity.
        eps_log: Positive lower clamp used for logarithms in the irregularity
            transform.
        use_rotation: Whether to maintain dynamic rotations.
        auto_step: Whether evaluations consume counters and step automatically.
    """

    d: int
    m: int
    T: int = 100
    change_frequency: int = 1000
    lb: float | npt.ArrayLike = -100.0
    ub: float | npt.ArrayLike = 100.0
    h_range: tuple[float, float] = (30.0, 70.0)
    w_range: tuple[float, float] = (1.0, 12.0)
    theta_range: tuple[float, float] = (-pi, pi)
    tau_range: tuple[float, float] = (0.1, 1.0)
    eta_range: tuple[float, float] = (0.0, 100.0)
    s_tilde: float = 1.0
    h_tilde: float = 7.0
    w_tilde: float = 1.0
    theta_tilde: float = pi / 9
    tau_tilde: float = 0.2
    eta_tilde: float = 10.0
    eps_log: float = 1e-12
    use_rotation: bool = True
    auto_step: bool = True

    def __post_init__(self) -> None:
        """Validate the configuration and normalize broadcast bounds."""
        if self.d < 1:
            raise ValueError("d must be at least 1.")
        if self.m < 1:
            raise ValueError("m must be at least 1.")
        if self.T < 1:
            raise ValueError("T must be at least 1.")
        if self.change_frequency < 1:
            raise ValueError("change_frequency must be at least 1.")
        if self.eps_log <= 0:
            raise ValueError("eps_log must be positive.")

        for name, bounds in (
            ("h_range", self.h_range),
            ("w_range", self.w_range),
            ("theta_range", self.theta_range),
            ("tau_range", self.tau_range),
            ("eta_range", self.eta_range),
        ):
            _validate_range(name, bounds)

        lower = _broadcast_bound("lb", self.lb, self.d)
        upper = _broadcast_bound("ub", self.ub, self.d)
        if np.any(lower >= upper):
            raise ValueError("lb must be strictly less than ub in every dimension.")

        lower.setflags(write=False)
        upper.setflags(write=False)
        object.__setattr__(self, "lb", lower)
        object.__setattr__(self, "ub", upper)
