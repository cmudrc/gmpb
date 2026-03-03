# Upstream Compatibility

This directory contains the test-only EDOLAB compatibility harness for `gmpb`.

## Boundary

EDOLAB is GPL-licensed and is used here only as an external oracle. It must
not be vendored, imported by `src/gmpb`, or distributed with this package's
artifacts.

The compatibility check does not attempt to reproduce EDOLAB's RNG stream.
Instead, EDOLAB exports concrete environment snapshots and expected objective
values, and the Python tests compare against those exported states.

## Artifact Layout

The Octave script writes artifacts to `artifacts/edolab_compat/<case_id>/`.

Each case directory contains:

- `metadata.txt`
- `probes.csv`
- `expected_values.csv`
- `env_index_by_eval.csv`
- `state_t<t>_centers.csv`
- `state_t<t>_heights.csv`
- `state_t<t>_widths.csv`
- `state_t<t>_theta.csv`
- `state_t<t>_tau.csv`
- `state_t<t>_eta.csv`
- `state_t<t>_rotations.csv`

The rotation files store one row per component, flattened in row-major order.

## Updating The Pin

`EDOLAB_SHA.txt` stores the exact EDOLAB commit used by the workflow and local
checks. To refresh it:

1. Decide on the new EDOLAB commit.
2. Update `tests/upstream/EDOLAB_SHA.txt`.
3. Re-run `make test-upstream-compat`.
4. Verify the GitHub Actions workflow still passes.

## Local Run

Clone EDOLAB into the ignored `_edolab/` directory, check out the pinned SHA,
and run:

```bash
make test-upstream-compat
```

If Octave reports that `pdist2` is missing, install or enable the Octave
`statistics` package first. The GitHub Actions workflow installs
`octave-statistics` explicitly.
