# stglm — Python API Reference

## Install

```bash
uv venv
uv pip install -e .
# or: uv tool run maturin develop
```

Direct GitHub installs also work, but they build the Rust extension locally:

```bash
uv pip install "git+https://github.com/<owner>/stglm.git"
```

## Dimensions

| Name | Meaning |
|------|---------|
| `t` | time points |
| `p` | nuisance regressors in X |
| `n` | trials |
| `b` | basis functions per trial |
| `k` | classes (derived as `max(labels) + 1`) |
| `v` | voxels |
| `m` | permutations |

## Single Fit

```python
import stglm

result = stglm.fit(X, C, labels, Y,
                   rank_tol=1e-10,
                   voxel_chunk_size=256,
                   check_finite=True,
                   copy="if_needed")
```

### Inputs

| Arg | Shape | Dtype | Layout | Description |
|-----|-------|-------|--------|-------------|
| `X` | `(t, p)` | float64 | Fortran | Nuisance/shared regressors (intercept, drift, motion) |
| `C` | `(n, t)` or `(n, b, t)` | float64 | C-contiguous | Trial basis blocks. 2-D for scalar B=1, 3-D for multi-basis |
| `labels` | `(n,)` | int32 | contiguous | 0-based class label per trial, values in `0..K-1` |
| `Y` | `(t, v)` | float64 | Fortran | Voxel time series |

### Options

| Kwarg | Type | Default | Description |
|-------|------|---------|-------------|
| `rank_tol` | float | `1e-10` | Tolerance for numerical rank detection in pivoted QR. Also the smallest fraction of a trial regressor's squared norm that must remain after projecting out the base design; trials below it are invalid (NaN) |
| `voxel_chunk_size` | int | `256` | Voxels processed per chunk (bounds peak memory) |
| `check_finite` | bool | `True` | Verify all inputs contain finite values |
| `copy` | str | `"if_needed"` | Copy policy: `"if_needed"`, `"always"`, or `"never"` |

### Copy Policies

- `"if_needed"` — copies only when dtype or layout normalization is required
- `"always"` — always materializes fresh buffers
- `"never"` — rejects inputs not already in the required dtype and layout (zero-copy)

### Return

`FitResult` dataclass with fields:

| Field | Type | Description |
|-------|------|-------------|
| `betas` | `ndarray (v, b, n)` float64 | Per-trial basis coefficient estimates |
| `diagnostics` | `FitDiagnostics` | Fit quality information |
| `dims` | `ProblemDims` | Resolved problem dimensions |

`FitDiagnostics` fields: `invalid_trial_count`, `rank`, `rcond_estimate`

`ProblemDims` fields: `t`, `p`, `n`, `b`, `k`, `v`

### Scalar Example (B=1)

```python
import numpy as np
import stglm

t = 8
X = np.ones((t, 1), dtype=np.float64, order="F")
C = np.array([
    [1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0],
], dtype=np.float64, order="C")
labels = np.array([0, 1, 0, 1], dtype=np.int32)
Y = np.asfortranarray(np.column_stack([
    0.2 + 0.1 * np.arange(t, dtype=np.float64),
    1.0 + 0.2 * np.arange(t, dtype=np.float64),
]))

result = stglm.fit(X, C, labels, Y)
print(result.betas.shape)  # (2, 1, 4) = (v, b, n)
```

### Multi-Basis Example (B=2)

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
Y = np.asfortranarray(np.column_stack([
    0.2 + 0.1 * np.arange(t, dtype=np.float64),
    1.0 + 0.2 * np.arange(t, dtype=np.float64),
]))

result = stglm.fit(X, C, labels, Y)
print(result.betas.shape)  # (2, 2, 4) = (v, b, n)
```

## Permutation Testing

### Prepare

```python
perm = stglm.prepare_permutation_fit(X, C, Y,
                                      rank_tol=1e-10,
                                      voxel_chunk_size=256,
                                      check_finite=True,
                                      copy="if_needed")
```

Takes the same inputs as `fit` except `labels` (provided later per permutation).
When `copy="if_needed"` or `copy="never"` can reuse the normalized arrays, the prepared
object borrows those NumPy buffers instead of copying them. Do not mutate `X`, `C`,
or `Y` for the lifetime of the prepared object.

### Single Permutation Fit

```python
result = perm.fit(labels)
# result.betas: (v, b, n)
```

Returns a `FitResult`, same as `stglm.fit`.

### Batch Permutation Fit (In-Memory)

```python
labelings = np.random.permutation(
    np.tile(labels, (1000, 1))  # or your own permutation scheme
).astype(np.int32)

batch = perm.fit_many(labelings,
                      output="memory",
                      num_threads=None,
                      block_size=None)
```

| Kwarg | Type | Default | Description |
|-------|------|---------|-------------|
| `output` | str | `"memory"` | `"memory"` or `"npy"` |
| `num_threads` | int or None | None | Rayon thread count (None = auto) |
| `block_size` | int or None | None | Permutations per parallel block (None = auto) |

Returns `PermutationBatchResult`:

| Field | Type | Description |
|-------|------|-------------|
| `betas` | `ndarray (m, v, b, n)` float64 | All permutation betas |
| `diagnostics` | `list[PermutationFitDiagnostics]` | Per-permutation diagnostics |

`PermutationFitDiagnostics` fields: `invalid_trial_count`, `rank`, `rcond_estimate`, `class_count`, `status`, `error`

### Batch Permutation Fit (NPY on Disk)

```python
npy_result = perm.fit_many(labelings,
                           output="npy",
                           path="permutation_betas.npy",
                           num_threads=None,
                           block_size=None)
```

Returns `PermutationNpyResult`:

| Field | Type | Description |
|-------|------|-------------|
| `path` | str | Path to betas `.npy` file |
| `diagnostics_path` | str | Path to diagnostics sidecar `.npy` file |
| `shape` | `(m, v, b, n)` | Array shape |
| `dtype` | str | `"<f8"` |
| `fortran_order` | bool | Always `False` (C-order) |

### Reading NPY Results

```python
# Memory-map the betas (no full load)
betas = stglm.open_permutation_npy("permutation_betas.npy", mmap_mode="r")
# betas.shape: (m, v, b, n), dtype float64, C-contiguous

# Load diagnostics
diags = stglm.load_permutation_diagnostics("permutation_betas.status.npy")
# list[PermutationFitDiagnostics], length m
```

## Errors

| Exception | When |
|-----------|------|
| `stglm.StglmInputError` | Shape mismatch, invalid labels, non-finite values, bad options |
| `stglm.StglmSolverError` | Internal solver failure |
| `stglm.StglmError` | Base class for both |

## Important Notes

- `k` (class count) is derived from labels as `max(labels) + 1`, not passed explicitly
- `k` can vary across permutations, so batch results have per-permutation `class_count` in diagnostics
- Invalid trials (ill-conditioned block solve) produce NaN betas
- X and Y must share the same time axis (`t`); all censoring must be applied before calling
- C's time axis is the last axis: `C[trial, basis, time]` or `C[trial, time]`
