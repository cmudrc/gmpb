"""Optional 2-D contour plot example for the GMPB benchmark."""

from __future__ import annotations

import numpy as np

from gmpb import GMPB, GMPBConfig


def main() -> None:
    """Render a simple 2-D contour plot for one environment."""
    import matplotlib.pyplot as plt

    config = GMPBConfig(d=2, m=6, change_frequency=50, auto_step=False)
    problem = GMPB(config, seed=5)

    axis = np.linspace(-50.0, 50.0, 180)
    grid_x, grid_y = np.meshgrid(axis, axis)
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    values = problem.evaluate_batch(points).reshape(grid_x.shape)

    figure, axes = plt.subplots(figsize=(7, 5))
    contour = axes.contourf(grid_x, grid_y, values, levels=30, cmap="viridis")
    axes.set_title("GMPB 2-D Environment")
    axes.set_xlabel("x0")
    axes.set_ylabel("x1")
    figure.colorbar(contour, ax=axes, label="f(x)")
    plt.show()


if __name__ == "__main__":
    main()
