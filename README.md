# stglm

## Development

Run Rust tests:

```bash
cargo test --workspace
```

Run the benchmark smoke suite before changing scalar-path logic or chunk sizing:

```bash
cargo bench -p stglm-core --bench class_lss
```

Build the Matlab MEX wrapper:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); build_mex"
```

On Windows (PowerShell):

```powershell
matlab -batch "cd('<repo-root>'); addpath('matlab'); build_mex"
```

### Runtime Knobs

Important runtime controls:

- `STGLM_REDUCED_CTY_MODE`
  - selects how reduced-apply builds `C'Y`
  - supported values: `auto`, `dense`, `segmented`
  - default is `auto`
  - `auto` selects the dense baseline for dense/contiguous `C` layouts and the segmented path for sparse/segmented `C` layouts
  - useful when comparing the sparse/segmented `C` path against the dense baseline, or when forcing one strategy for benchmarking/debugging
- `num_threads`
  - permutation batch option on prepared handles
  - controls the outer Rust thread pool for `fit_many(...)` and `fit_many(..., 'output', 'npy')`
  - exposed in Matlab/Python/FFI batch APIs
  - setting 1 runs on the calling thread. BLAS thread settings still apply.
- `block_size`
  - permutation batch option on prepared handles
  - controls how many permutations are grouped into one scheduling block
  - affects both load balancing and I/O behavior, so benchmark it rather than assuming smaller is better
- MATLAB BLAS thread pinning during benchmarks
  - `build_mex` links the MEX build against MATLAB's own BLAS/LAPACK, not OpenBLAS
  - for Matlab benchmarking, pin BLAS threads with `maxNumCompThreads(1)` when you want to measure outer permutation threading cleanly

Example environment override:

```bash
STGLM_REDUCED_CTY_MODE=dense cargo test -p stglm-core --tests
```

From Matlab:

```matlab
setenv('STGLM_REDUCED_CTY_MODE', 'dense');
addpath('matlab');
build_mex;
```

## Python

The Python package is built with `maturin` from the Rust crate in
`crates/stglm-py`. Today the install story is source-based: installing from a
checkout or directly from GitHub compiles the native extension locally, so the
user needs a working Rust toolchain.

### Using uv from a checkout

Create a virtual environment and install the package in editable mode:

```bash
uv venv
uv pip install -e .
```

Run the Python tests:

```bash
uv run pytest python/tests
```

If you prefer to build via `maturin` directly:

```bash
uv tool run maturin develop
```

### Installing directly from GitHub

Users can install straight from the repo with `uv` or `pip`:

```bash
uv pip install "git+https://github.com/<owner>/stglm.git"
```

```bash
pip install "git+https://github.com/<owner>/stglm.git"
```

That works with the current packaging, but it still builds from source, so the
machine doing the install needs:

- Python 3.10+
- a Rust toolchain (`cargo`/`rustc`)
- a normal native build environment for the platform

### Making installs easy for other users

If you want installs to be easy for users who do not have Rust set up, publish
binary wheels. The usual path is:

1. build wheels in GitHub Actions with `maturin build`
2. publish them to PyPI on tagged releases
3. keep source installs as the fallback for unsupported platforms

Once wheels exist on PyPI, the user experience becomes the usual:

```bash
uv pip install stglm
```

or:

```bash
pip install stglm
```

Without wheels, installs from GitHub are fine for technical users, but they are
not the low-friction path for a typical Python user.

Run the Matlab smoke test:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); addpath('matlab/tests'); runtests('matlab/tests/test_stglm_fit.m')"
```

Run the real-data smoke helper from Matlab after building the MEX wrapper:

```matlab
addpath('matlab');
data = load('my_dataset.mat');  % expects X, C, labels, Y, optional opts/reference_betas
result = stglm_smoke_real_data(data);
```

Matlab benchmark modes in [`matlab/compare_matlab_vs_rust_apply.m`](matlab/compare_matlab_vs_rust_apply.m):

- `scientific_end_to_end`
  - full observed-fit and permutation comparison across Matlab and Rust paths
  - use this when deciding what to run scientifically
- `kernel_microbenchmark`
  - prepares one real session and runs the controlled Rust permutation thread sweep only
  - use this when tuning `num_threads`, `block_size`, `output`, and MATLAB BLAS thread pinning

Generate a deterministic simulated dataset and run the Matlab smoke path:

```matlab
addpath('matlab');
data = stglm_simulated_data(struct('trial_count', 4, 'basis_count', 2, 'voxel_count', 3));
result = stglm_smoke_real_data(data);
```

Matlab layout:

- pass `C` as `T x B x N` for multi-basis inputs
- pass `C` as `T x N` for scalar `B == 1` inputs

## Python Wrapper Plan

The Python wrapper exposes NumPy-friendly shapes while preserving the Rust
core's preferred memory layout.

Python design split:

- `X` holds nuisance and shared regressors with shape `(t, p)`
- `C` holds only trial-specific regressors

Examples that belong in `X`:

- intercepts
- drift terms
- motion regressors
- physiological confounds

Examples that belong in `C`:

- one HRF regressor per trial
- one HRF-plus-derivative block per trial
- one FIR block per trial

Build `C` from event onsets with `stglm.trial_regressors` (Matlab:
`stglm_trial_regressors`) and an FIR, B-spline or template basis. The same `C`
serves the single-trial fit and the condition GLM. See
[the Python reference](docs/python_api.md#building-regressors-from-event-onsets)
or [the Matlab reference](docs/matlab_api.md#building-regressors-from-event-onsets).

Planned Python layout:

- input `C` for multi-basis fits: `(n, b, t)`
- input `C` for scalar fits: `(n, t)`
- output `betas`: `(v, b, n)`
- labels: integer-coded class IDs with shape `(n,)`, normalized to `int32`

These choices are intentional:

- input `C` uses a memory-optimal NumPy layout where each `(trial, basis)` timecourse is contiguous
- output `betas` uses a memory-optimal NumPy layout where trials are contiguous and voxels are the slowest axis
- the Python native boundary will use `PyO3` and call `stglm-core` directly

Planned Python return type:

- `stglm.fit(...)` returns a `FitResult` with `.betas`, `.diagnostics`, and `.dims`

Public Python API:

```python
import stglm

result = stglm.fit(
    X,
    C,
    labels,
    Y,
    rank_tol=1e-10,
    voxel_chunk_size=256,
    check_finite=True,
    copy="if_needed",
)
```

Python array shapes:

- `X`: `(t, p)` with time on axis `0`
- `Y`: `(t, v)` with time on axis `0`
- `labels`: `(n,)` integer class IDs, normalized to `int32`
- scalar `C`: `(n, t)`
- multi-basis `C`: `(n, b, t)`
- output `result.betas`: `(v, b, n)`

Python normalization rules:

- `X` and `Y` normalize to `float64` Fortran-contiguous arrays
- `C` normalizes to `float64` C-contiguous arrays
- `labels` normalize to contiguous `int32`
- `copy="if_needed"` copies only when dtype or layout normalization is required
- `copy="always"` always materializes normalized owned buffers
- `copy="never"` rejects inputs that are not already in the required dtype and layout

When inputs already satisfy the required dtype/layout, Rust borrows the normalized
NumPy buffers directly for both one-shot fits and prepared permutation handles.
Prepared permutation handles retain references to the normalized arrays, so treat
those arrays as read-only for the lifetime of the prepared object.

Dimension names:

- `t`: time points
- `p`: nuisance/shared regressors in `X`
- `n`: trials
- `b`: basis functions per trial
- `v`: voxels
- `k`: class count for one label vector, derived as `max(labels) + 1`

Prepared permutation API:

```python
import stglm

perm = stglm.prepare_permutation_fit(X, C, Y)
observed = perm.fit(labels)
null = perm.fit_many(labelings)
```

Prepared permutation shapes:

- `labels`: `(n,)`
- `labelings`: `(m, n)`
- `observed.betas`: `(v, b, n)`
- `null.betas`: `(m, v, b, n)`

During preparation, STGLM projects the nuisance regressors out of the trial
design and caches its Gram matrix and cross-product with the response. Both
in-memory and NPY batches form class sums from these products. This adds
`(n*b)^2 + n*b*v` doubles to the original cache. When the trial design has
more columns than frames, or the smaller solve risks losing rank, batches
use the original joint QR solver. Single fits keep using joint QR.

Prepared permutation diagnostics:

- `perm.fit(labels)` returns the usual `FitResult`
- `perm.fit_many(labelings)` returns `PermutationBatchResult`
- batch diagnostics are per permutation, with fields:
  - `invalid_trial_count`
  - `rank`
  - `rcond_estimate` (on the cached path, the ratio of smallest to largest
    pivot length with nuisance columns factored first. Joint QR can choose
    a different pivot order and give a different estimate.)
  - `class_count`
  - `error`

Important batch nuance:

- `k` can vary across relabelings, so batch results do not expose one shared `ProblemDims`
- use each permutation diagnostic's `class_count` instead

## Matlab Permutations

Prepared permutation API:

```matlab
perm = stglm_prepare_permutation_fit(X, C, Y, struct());
[betas_obs, diag_obs] = perm.fit(labels);
[betas_null, diag_null] = perm.fit_many(labelings);
delete(perm);
```

Matlab prepared permutation shapes:

- `labels`: `N`-element `int32` vector
- `labelings`: `N x M` `int32`, one relabeling per column
- `betas_obs`: `(N, B, V)`
- `betas_null`: `(N, B, V, M)`

Matlab batch diagnostics:

- `diag_null` is a `1 x M` struct array
- each element includes `invalid_trial_count`, `rank`, `rcond_estimate`, `class_count`, and `status`

Scalar example:

```python
import numpy as np
import stglm

t = 8
X = np.ones((t, 1), dtype=np.float64, order="F")
C = np.array(
    [
        [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0],
    ],
    dtype=np.float64,
    order="C",
)
labels = np.array([0, 1, 0, 1], dtype=np.int32)
Y = np.asfortranarray(
    np.column_stack(
        [
            0.2 + 0.1 * np.arange(t, dtype=np.float64),
            1.0 + 0.2 * np.arange(t, dtype=np.float64),
        ]
    )
)

result = stglm.fit(X, C, labels, Y)
print(result.betas.shape)  # (2, 1, 4)
```

Multi-basis example:

```python
import numpy as np
import stglm

t = 10
X = np.ones((t, 1), dtype=np.float64, order="F")
C = np.zeros((4, 2, t), dtype=np.float64, order="C")
C[0, 0, 0:2] = [1.0, 0.1]
C[0, 1, 1:3] = [0.5, 0.1]
C[1, 0, 2:4] = [1.0, 0.1]
C[1, 1, 3:5] = [0.5, 0.1]
C[2, 0, 4:6] = [1.0, 0.1]
C[2, 1, 5:7] = [0.5, 0.1]
C[3, 0, 6:8] = [1.0, 0.1]
C[3, 1, 7:9] = [0.5, 0.1]
labels = np.array([0, 1, 0, 1], dtype=np.int32)
Y = np.asfortranarray(
    np.column_stack(
        [
            0.2 + 0.1 * np.arange(t, dtype=np.float64),
            1.0 + 0.2 * np.arange(t, dtype=np.float64),
        ]
    )
)

result = stglm.fit(X, C, labels, Y)
print(result.betas.shape)  # (2, 2, 4)
```
