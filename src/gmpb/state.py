"""Dataclasses that describe GMPB component and environment state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(slots=True)
class ComponentState:
    """Represent one GMPB component at one environment.

    Args:
        c: Component center with shape ``(d,)``.
        h: Component height.
        w: Diagonal width vector with shape ``(d,)``.
        theta: Rotation angle parameter.
        tau: Irregularity ``tau`` parameter.
        eta: Irregularity ``eta`` vector with shape ``(4,)``.
        R: Orthonormal rotation matrix with shape ``(d, d)``.
    """

    c: FloatArray
    h: float
    w: FloatArray
    theta: float
    tau: float
    eta: FloatArray
    R: FloatArray


@dataclass(slots=True)
class EnvironmentState:
    """Represent the full GMPB environment at one point in time.

    Args:
        t: The current environment index.
        components: The component states for that environment.
    """

    t: int
    components: list[ComponentState]
