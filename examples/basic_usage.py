"""Minimal example that exercises the GMPB public API."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig


def main() -> None:
    """Run a small deterministic GMPB example."""
    config = GMPBConfig(d=3, m=4, change_frequency=5, auto_step=False)
    problem = GMPB(config, seed=7)

    point = np.array([0.0, 1.0, -1.0])
    batch = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, -1.0, 0.5],
            [-2.0, 1.0, 1.5],
        ]
    )

    print("Environment:", problem.current_environment_index())
    print("Scalar:", round(problem.evaluate(point), 6))
    print("Batch:", np.round(problem.evaluate_batch(batch), 6))
    problem.step_environment()
    print("Environment after manual step:", problem.current_environment_index())


if __name__ == "__main__":
    main()
