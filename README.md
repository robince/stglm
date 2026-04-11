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

The Python wrapper is planned to expose NumPy-friendly shapes while preserving the Rust core's preferred memory layout.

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

## Python

Build an editable install:

```bash
pip install -e .
```

Or with maturin directly:

```bash
maturin develop
```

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
