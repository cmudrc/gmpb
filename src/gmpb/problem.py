"""Core GMPB problem implementation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import numpy.typing as npt

from .bounds import reflect_array
from .config import GMPBConfig
from .irregularity import irregularity_transform
from .rotation import random_orthonormal_matrix, update_rotation
from .state import ComponentState, EnvironmentState

FloatArray = npt.NDArray[np.float64]


class GMPB:
    """Represent one dynamic GMPB benchmark instance.

    The implementation follows the fully non-separable GMPB definition from the
    paper. Environment updates continue indefinitely; ``config.T`` is treated as
    a reporting horizon, not a hard stop.
    """

    def __init__(self, config: GMPBConfig, seed: int | None = None) -> None:
        """Initialize the benchmark and its random number generator.

        Args:
            config: Benchmark configuration.
            seed: Optional random seed. ``None`` uses fresh entropy.
        """
        self.config = config
        self._seed_value = seed
        self._rng = np.random.default_rng(seed)
        self._environment_index = 0
        self._evaluations_in_environment = 0
        self._centers = np.empty((0, 0), dtype=float)
        self._heights = np.empty(0, dtype=float)
        self._widths = np.empty((0, 0), dtype=float)
        self._theta = np.empty(0, dtype=float)
        self._tau = np.empty(0, dtype=float)
        self._eta = np.empty((0, 0), dtype=float)
        self._rotations = np.empty((0, 0, 0), dtype=float)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        """Reinitialize the full benchmark state.

        Args:
            seed: Optional seed override. When omitted, the last configured seed
                is reused. If that seed is ``None``, fresh entropy is used.
        """
        if seed is not None:
            self._seed_value = seed
        self._rng = np.random.default_rng(self._seed_value)
        self._initialize_state()

    def seed(self, seed: int) -> None:
        """Reset only the random number generator.

        Args:
            seed: New random seed.
        """
        self._seed_value = seed
        self._rng = np.random.default_rng(seed)

    def set_auto_step(self, flag: bool) -> None:
        """Enable or disable automatic environment stepping.

        Args:
            flag: Desired automatic stepping mode.
        """
        self.config = replace(self.config, auto_step=flag)

    def current_environment_index(self) -> int:
        """Return the current environment index."""
        return self._environment_index

    def evaluations_in_environment(self) -> int:
        """Return the number of consumed evaluations in the current environment."""
        return self._evaluations_in_environment

    def global_bounds(self) -> tuple[FloatArray, FloatArray]:
        """Return copies of the broadcast global search bounds."""
        lower = np.array(self.config.lb, dtype=float, copy=True)
        upper = np.array(self.config.ub, dtype=float, copy=True)
        return lower, upper

    def get_state(self, copy: bool = True) -> EnvironmentState:
        """Return the current environment state.

        Args:
            copy: Whether to deep-copy arrays before returning them.

        Returns:
            A snapshot of the current environment.
        """
        components = [
            ComponentState(
                c=self._copy_array(self._centers[index], copy),
                h=float(self._heights[index]),
                w=self._copy_array(self._widths[index], copy),
                theta=float(self._theta[index]),
                tau=float(self._tau[index]),
                eta=self._copy_array(self._eta[index], copy),
                R=self._copy_array(self._rotations[index], copy),
            )
            for index in range(self.config.m)
        ]
        return EnvironmentState(t=self._environment_index, components=components)

    def evaluate(self, x: npt.ArrayLike) -> float:
        """Evaluate one point in the current environment.

        Args:
            x: Point with shape ``(d,)``.

        Returns:
            The GMPB objective value.
        """
        point = self._coerce_point(x)
        value = self._evaluate_current_point(point)
        if self.config.auto_step:
            self._consume_evaluations(1)
        return value

    def evaluate_batch(self, X: npt.ArrayLike) -> FloatArray:
        """Evaluate a batch of points, splitting across environment changes.

        Args:
            X: Matrix with shape ``(n, d)``.

        Returns:
            A vector of objective values with shape ``(n,)``.
        """
        points = self._coerce_batch(X)
        if points.shape[0] == 0:
            return np.empty(0, dtype=float)
        if not self.config.auto_step:
            return self._evaluate_current_batch(points)

        values = np.empty(points.shape[0], dtype=float)
        start = 0
        while start < points.shape[0]:
            remaining = self.config.change_frequency - self._evaluations_in_environment
            chunk_size = min(remaining, points.shape[0] - start)
            stop = start + chunk_size
            values[start:stop] = self._evaluate_current_batch(points[start:stop])
            self._consume_evaluations(chunk_size)
            start = stop
        return values

    def step_environment(self) -> None:
        """Advance the benchmark to the next environment.

        This applies one stochastic update to every component, reflects all
        updated parameters into their legal ranges, refreshes the rotation
        matrices when enabled, increments the environment index, and resets the
        per-environment evaluation counter.
        """
        shift_directions = self._sample_unit_vectors(self.config.m)
        self._centers = reflect_array(
            self._centers + (self.config.s_tilde * shift_directions),
            self.config.lb,
            self.config.ub,
        )
        self._heights = reflect_array(
            self._heights + (self.config.h_tilde * self._rng.normal(size=self.config.m)),
            self.config.h_range[0],
            self.config.h_range[1],
        )
        self._widths = reflect_array(
            self._widths
            + (self.config.w_tilde * self._rng.normal(size=(self.config.m, self.config.d))),
            self.config.w_range[0],
            self.config.w_range[1],
        )
        self._tau = reflect_array(
            self._tau + (self.config.tau_tilde * self._rng.normal(size=self.config.m)),
            self.config.tau_range[0],
            self.config.tau_range[1],
        )
        self._eta = reflect_array(
            self._eta + (self.config.eta_tilde * self._rng.normal(size=(self.config.m, 4))),
            self.config.eta_range[0],
            self.config.eta_range[1],
        )

        if self.config.use_rotation:
            self._theta = reflect_array(
                self._theta + (self.config.theta_tilde * self._rng.normal(size=self.config.m)),
                self.config.theta_range[0],
                self.config.theta_range[1],
            )
            for index in range(self.config.m):
                self._rotations[index] = update_rotation(
                    self._rotations[index],
                    angle=float(self._theta[index]),
                    rng=self._rng,
                )

        self._environment_index += 1
        self._evaluations_in_environment = 0

    def _initialize_state(self) -> None:
        """Initialize all component parameters for environment zero."""
        span = np.asarray(self.config.ub, dtype=float) - np.asarray(self.config.lb, dtype=float)
        self._centers = np.asarray(self.config.lb, dtype=float) + (
            span * self._rng.random((self.config.m, self.config.d))
        )
        self._heights = self._rng.uniform(
            self.config.h_range[0],
            self.config.h_range[1],
            size=self.config.m,
        )
        self._widths = self._rng.uniform(
            self.config.w_range[0],
            self.config.w_range[1],
            size=(self.config.m, self.config.d),
        )
        self._theta = self._rng.uniform(
            self.config.theta_range[0],
            self.config.theta_range[1],
            size=self.config.m,
        )
        self._tau = self._rng.uniform(
            self.config.tau_range[0],
            self.config.tau_range[1],
            size=self.config.m,
        )
        self._eta = self._rng.uniform(
            self.config.eta_range[0],
            self.config.eta_range[1],
            size=(self.config.m, 4),
        )
        if self.config.use_rotation:
            self._rotations = np.stack(
                [random_orthonormal_matrix(self.config.d, self._rng) for _ in range(self.config.m)],
                axis=0,
            )
        else:
            self._rotations = np.broadcast_to(
                np.eye(self.config.d, dtype=float),
                (self.config.m, self.config.d, self.config.d),
            ).copy()

        self._environment_index = 0
        self._evaluations_in_environment = 0

    def _sample_unit_vectors(self, count: int) -> FloatArray:
        """Sample unit vectors with independent Gaussian directions.

        Args:
            count: Number of unit vectors to generate.

        Returns:
            A ``(count, d)`` matrix of unit vectors.
        """
        vectors = self._rng.normal(size=(count, self.config.d))
        norms = np.linalg.norm(vectors, axis=1)
        zero_norms = norms == 0.0
        while np.any(zero_norms):
            vectors[zero_norms] = self._rng.normal(size=(int(np.sum(zero_norms)), self.config.d))
            norms[zero_norms] = np.linalg.norm(vectors[zero_norms], axis=1)
            zero_norms = norms == 0.0
        return np.asarray(vectors / norms[:, None], dtype=float)

    def _coerce_point(self, x: npt.ArrayLike) -> FloatArray:
        """Validate and coerce one point.

        Args:
            x: Candidate point.

        Returns:
            A ``float64`` vector with shape ``(d,)``.

        Raises:
            ValueError: Raised when the point shape is invalid.
        """
        point = np.asarray(x, dtype=float)
        if point.shape != (self.config.d,):
            raise ValueError(f"x must have shape ({self.config.d},).")
        return point

    def _coerce_batch(self, X: npt.ArrayLike) -> FloatArray:
        """Validate and coerce a batch of points.

        Args:
            X: Candidate point matrix.

        Returns:
            A ``float64`` matrix with shape ``(n, d)``.

        Raises:
            ValueError: Raised when the batch shape is invalid.
        """
        batch = np.asarray(X, dtype=float)
        if batch.ndim != 2 or batch.shape[1] != self.config.d:
            raise ValueError(f"X must have shape (n, {self.config.d}).")
        return batch

    def _evaluate_current_point(self, point: FloatArray) -> float:
        """Evaluate one point in the current environment without stepping.

        Args:
            point: Validated point with shape ``(d,)``.

        Returns:
            The objective value for the current environment.
        """
        best_value = -np.inf
        for index in range(self.config.m):
            displacement = point - self._centers[index]
            rotated = self._rotations[index] @ displacement
            transformed = irregularity_transform(
                rotated,
                tau=float(self._tau[index]),
                eta=self._eta[index],
                eps_log=self.config.eps_log,
            )
            quadratic_form = np.sum(self._widths[index] * transformed * transformed)
            component_value = self._heights[index] - float(np.sqrt(quadratic_form))
            best_value = max(best_value, component_value)
        return float(best_value)

    def _evaluate_current_batch(self, points: FloatArray) -> FloatArray:
        """Evaluate a batch in the current environment without stepping.

        Args:
            points: Validated point matrix with shape ``(n, d)``.

        Returns:
            A vector of objective values.
        """
        best_values = np.full(points.shape[0], -np.inf, dtype=float)
        for index in range(self.config.m):
            displacement = points - self._centers[index]
            rotated = displacement @ self._rotations[index].T
            transformed = irregularity_transform(
                rotated,
                tau=float(self._tau[index]),
                eta=self._eta[index],
                eps_log=self.config.eps_log,
            )
            quadratic_form = np.sum(self._widths[index] * transformed * transformed, axis=1)
            component_values = self._heights[index] - np.sqrt(quadratic_form)
            best_values = np.maximum(best_values, component_values)
        return best_values

    def _consume_evaluations(self, count: int) -> None:
        """Consume evaluations and step if the environment budget is exhausted.

        Args:
            count: Number of evaluations just consumed.
        """
        self._evaluations_in_environment += count
        if self._evaluations_in_environment >= self.config.change_frequency:
            self.step_environment()

    def _copy_array(self, value: FloatArray, copy: bool) -> FloatArray:
        """Return either a deep copy or a live array view.

        Args:
            value: The stored array.
            copy: Whether to deep-copy the array.

        Returns:
            The copied array or the original view.
        """
        if copy:
            return np.array(value, dtype=float, copy=True)
        return value
