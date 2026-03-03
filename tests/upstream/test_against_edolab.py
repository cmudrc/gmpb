"""Compatibility tests against EDOLAB's Octave GMPB implementation."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from gmpb import GMPB, GMPBConfig
from gmpb._testing import load_environment_snapshot

pytestmark = pytest.mark.upstream

ARTIFACTS_ROOT = Path("artifacts/edolab_compat")
CASE_IDS = ("case_small_boundary", "case_mid_boundary", "case_highdim_boundary")
GMPB_UPSTREAM_COMPAT_REQUIRED = "GMPB_UPSTREAM_COMPAT_REQUIRED"
UPSTREAM_SKIP_REASON = (
    "EDOLAB compatibility artifacts not present; run make test-upstream-compat first."
)
UPSTREAM_RTOL = 1e-9
UPSTREAM_ATOL = 1e-9
EDOLAB_ETA_RANGE = (0.0, 50.0)


@dataclass(frozen=True, slots=True)
class CaseMetadata:
    """Hold the scalar metadata exported for one upstream compatibility case."""

    case_id: str
    d: int
    m: int
    change_frequency: int
    total_evals: int
    num_environments: int
    lb: float
    ub: float


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Hold one exported GMPB environment snapshot."""

    centers: np.ndarray
    heights: np.ndarray
    widths: np.ndarray
    theta: np.ndarray
    tau: np.ndarray
    eta: np.ndarray
    rotations: np.ndarray


@dataclass(frozen=True, slots=True)
class CaseData:
    """Hold the full exported data for one upstream compatibility case."""

    metadata: CaseMetadata
    probes: np.ndarray
    expected_values: np.ndarray
    env_index_by_eval: np.ndarray
    snapshots: dict[int, Snapshot]


class SnapshotDrivenGMPB(GMPB):
    """A ``GMPB`` variant that advances through exported snapshots."""

    def __init__(self, config: GMPBConfig, snapshots: dict[int, Snapshot]) -> None:
        """Initialize the benchmark with a fixed snapshot sequence.

        Args:
            config: Benchmark configuration.
            snapshots: Exported snapshots keyed by zero-based environment index.
        """
        self._snapshots = dict(snapshots)
        self._max_snapshot_index = max(self._snapshots)
        super().__init__(config, seed=0)

    def apply_snapshot(
        self,
        environment_index: int,
        evaluations_in_environment: int = 0,
    ) -> None:
        """Load one exported snapshot into the benchmark.

        Args:
            environment_index: Zero-based environment index to apply.
            evaluations_in_environment: Consumed evaluations in that
                environment.
        """
        snapshot = self._snapshots[environment_index]
        load_environment_snapshot(
            self,
            centers=snapshot.centers,
            heights=snapshot.heights,
            widths=snapshot.widths,
            theta=snapshot.theta,
            tau=snapshot.tau,
            eta=snapshot.eta,
            rotations=snapshot.rotations,
            environment_index=environment_index,
            evaluations_in_environment=evaluations_in_environment,
        )

    def step_environment(self) -> None:
        """Advance to the next exported snapshot instead of sampling a new one."""
        next_environment = self.current_environment_index() + 1
        if next_environment in self._snapshots:
            self.apply_snapshot(next_environment)
            return
        if next_environment == self._max_snapshot_index + 1:
            self._environment_index = next_environment
            self._evaluations_in_environment = 0
            return
        raise AssertionError(
            f"No exported snapshot is available for environment {next_environment}."
        )


def _require_artifacts(case_dir: Path) -> None:
    """Require artifact availability or skip/fail with the configured policy.

    Args:
        case_dir: Case directory expected under ``artifacts/edolab_compat``.
    """
    if case_dir.exists():
        return
    if os.environ.get("CI") or os.environ.get(GMPB_UPSTREAM_COMPAT_REQUIRED):
        pytest.fail(UPSTREAM_SKIP_REASON)
    pytest.skip(UPSTREAM_SKIP_REASON)


def _parse_metadata(path: Path) -> CaseMetadata:
    """Parse ``metadata.txt`` for one case.

    Args:
        path: Path to the metadata file.

    Returns:
        Parsed case metadata.
    """
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, raw_value = line.split("=", maxsplit=1)
        values[key] = raw_value
    return CaseMetadata(
        case_id=values["case_id"],
        d=int(values["d"]),
        m=int(values["m"]),
        change_frequency=int(values["change_frequency"]),
        total_evals=int(values["total_evals"]),
        num_environments=int(values["num_environments"]),
        lb=float(values["lb"]),
        ub=float(values["ub"]),
    )


def _load_vector(path: Path) -> np.ndarray:
    """Load one numeric vector from a CSV file.

    Args:
        path: Path to the vector CSV file.

    Returns:
        A one-dimensional ``float64`` array.
    """
    return np.asarray(np.loadtxt(path, delimiter=","), dtype=float).reshape(-1)


def _load_matrix(path: Path) -> np.ndarray:
    """Load one numeric matrix from a CSV file.

    Args:
        path: Path to the matrix CSV file.

    Returns:
        A two-dimensional ``float64`` array.
    """
    return np.asarray(np.loadtxt(path, delimiter=",", ndmin=2), dtype=float)


def _load_snapshot(case_dir: Path, environment_index: int, d: int) -> Snapshot:
    """Load one exported environment snapshot.

    Args:
        case_dir: Case directory under the artifact root.
        environment_index: Zero-based environment index.
        d: Problem dimensionality.

    Returns:
        The parsed snapshot.
    """
    prefix = case_dir / f"state_t{environment_index}"
    rotations = _load_matrix(prefix.with_name(f"{prefix.name}_rotations.csv"))
    return Snapshot(
        centers=_load_matrix(prefix.with_name(f"{prefix.name}_centers.csv")),
        heights=_load_vector(prefix.with_name(f"{prefix.name}_heights.csv")),
        widths=_load_matrix(prefix.with_name(f"{prefix.name}_widths.csv")),
        theta=_load_vector(prefix.with_name(f"{prefix.name}_theta.csv")),
        tau=_load_vector(prefix.with_name(f"{prefix.name}_tau.csv")),
        eta=_load_matrix(prefix.with_name(f"{prefix.name}_eta.csv")),
        rotations=rotations.reshape(rotations.shape[0], d, d),
    )


def _load_case(case_dir: Path) -> CaseData:
    """Load all exported data for one case.

    Args:
        case_dir: Case directory under the artifact root.

    Returns:
        The loaded case data.
    """
    metadata = _parse_metadata(case_dir / "metadata.txt")
    snapshots = {
        env_index: _load_snapshot(case_dir, env_index, metadata.d)
        for env_index in range(metadata.num_environments)
    }
    return CaseData(
        metadata=metadata,
        probes=_load_matrix(case_dir / "probes.csv"),
        expected_values=_load_vector(case_dir / "expected_values.csv"),
        env_index_by_eval=_load_vector(case_dir / "env_index_by_eval.csv").astype(int),
        snapshots=snapshots,
    )


def _build_config(metadata: CaseMetadata, *, auto_step: bool) -> GMPBConfig:
    """Build a local ``GMPBConfig`` that matches one exported case.

    Args:
        metadata: Exported scalar case metadata.
        auto_step: Desired automatic stepping mode.

    Returns:
        The benchmark configuration.
    """
    return GMPBConfig(
        d=metadata.d,
        m=metadata.m,
        T=metadata.num_environments,
        change_frequency=metadata.change_frequency,
        lb=metadata.lb,
        ub=metadata.ub,
        eta_range=EDOLAB_ETA_RANGE,
        auto_step=auto_step,
    )


def _chunk_slices(env_index_by_eval: np.ndarray) -> list[tuple[int, slice]]:
    """Convert per-evaluation environment indices into contiguous chunks.

    Args:
        env_index_by_eval: Zero-based environment index for every evaluation.

    Returns:
        ``(environment_index, slice)`` pairs for contiguous runs.
    """
    chunks: list[tuple[int, slice]] = []
    start = 0
    while start < env_index_by_eval.size:
        environment_index = int(env_index_by_eval[start])
        stop = start + 1
        while stop < env_index_by_eval.size and int(env_index_by_eval[stop]) == environment_index:
            stop += 1
        chunks.append((environment_index, slice(start, stop)))
        start = stop
    return chunks


@pytest.mark.parametrize("case_id", CASE_IDS)
def test_against_edolab(case_id: str) -> None:
    """Compare Python GMPB evaluation semantics against EDOLAB exports.

    Args:
        case_id: The case directory name under ``artifacts/edolab_compat``.
    """
    case_dir = ARTIFACTS_ROOT / case_id
    _require_artifacts(case_dir)
    case = _load_case(case_dir)

    manual = GMPB(_build_config(case.metadata, auto_step=False), seed=0)
    for environment_index, chunk in _chunk_slices(case.env_index_by_eval):
        snapshot = case.snapshots[environment_index]
        load_environment_snapshot(
            manual,
            centers=snapshot.centers,
            heights=snapshot.heights,
            widths=snapshot.widths,
            theta=snapshot.theta,
            tau=snapshot.tau,
            eta=snapshot.eta,
            rotations=snapshot.rotations,
            environment_index=environment_index,
        )
        np.testing.assert_allclose(
            manual.evaluate_batch(case.probes[chunk]),
            case.expected_values[chunk],
            rtol=UPSTREAM_RTOL,
            atol=UPSTREAM_ATOL,
        )

    auto = SnapshotDrivenGMPB(
        replace(_build_config(case.metadata, auto_step=False), auto_step=True),
        case.snapshots,
    )
    auto.apply_snapshot(0)
    np.testing.assert_allclose(
        auto.evaluate_batch(case.probes),
        case.expected_values,
        rtol=UPSTREAM_RTOL,
        atol=UPSTREAM_ATOL,
    )

    expected_final_environment = int(np.max(case.env_index_by_eval))
    if case.metadata.total_evals % case.metadata.change_frequency == 0:
        expected_final_environment += 1
    assert auto.current_environment_index() == expected_final_environment
