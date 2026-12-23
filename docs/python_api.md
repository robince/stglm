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

## Building Regressors from Event Onsets

The same design step feeds both `fit` and `fit_condition_glm`. Choose a basis
for the response shape, then build `C` from the event onsets:

```python
basis = stglm.bspline_basis(window=(0, 20), n_basis=10, zero_start=True)
C = stglm.trial_regressors(onsets, frame_times, basis)

# One response per condition
blocks = stglm.sum_condition_blocks(C, labels)
result = stglm.fit_condition_glm(X, blocks.S, Y)
curves = stglm.hrf_curve(basis, result.betas, lags)      # (v, len(lags), k)

# One set of betas per trial
trials = stglm.fit(X, C, labels, Y)                      # betas (v, b, n)
```

All times are in seconds, and lags are times since event onset.

| Function | Returns |
|----------|---------|
| `fir_basis(window, bin_width)` | FIR basis: one coefficient per time bin. Makes no assumption about shape |
| `bspline_basis(window, n_basis, zero_start=False, zero_end=False)` | Cubic B-splines with even knots: a smooth curve with few coefficients. The curve is free at both ends unless told to be zero there |
| `template_basis(lags, values)` | Known shapes, such as an estimated or canonical HRF, `(len(lags),)` or `(len(lags), b)` |
| `trial_regressors(onsets, frame_times, basis, onset_runs=None, frame_runs=None)` | `C` with shape `(n, b, t)` |
| `hrf_curve(basis, betas, lags)` | Response curves, with the `b` axis of `betas` replaced by lags |
| `evaluate_basis(basis, lags)` | The basis functions themselves, `(len(lags), b)`, for plotting or checking |

- **Onsets between frames.** Each regressor is the basis evaluated at
  `frame_time - onset`, so onsets are never rounded to a frame. FIR bin `i`
  covers `start + i*bin_width <= lag < start + (i+1)*bin_width`.
- **Several runs.** For concatenated runs, pass `onset_runs` and `frame_runs`.
  Responses then stop at the end of their run, and times may restart at zero in
  each run. Run intercepts and drift terms still belong in `X`.
- **Event durations are not used.** The basis describes the response to the
  whole event, so the window should cover the event and its recovery. To fit
  events of several durations with one fixed HRF, convolve it with each
  duration and use one template per duration.
- **One event in a class.** `fit` returns NaN for a trial that is the only one
  with its label. Use `fit_condition_glm` for a condition with a single event.
- **Template scale.** Values are used as given, so their scale sets the units of
  the betas.
- **Memory.** `C` is dense. For a condition fit on a long recording, build one
  condition at a time and keep only the sums:
  `S = np.stack([stglm.trial_regressors(onsets[labels == g], frame_times, basis).sum(axis=0) for g in np.unique(labels)])`.

To estimate the response shape first and then get one amplitude per trial, turn
the curve into a template:

```python
lags = np.arange(0, 20.01, 0.1)
pooled = stglm.sum_condition_blocks(C, np.zeros(len(onsets), dtype=int))
fit = stglm.fit_condition_glm(X, pooled.S, Y)
hrf = stglm.hrf_curve(basis, fit.betas, lags)[voxel, :, 0]
C1 = stglm.trial_regressors(onsets, frame_times, stglm.template_basis(lags, hrf))
amplitudes = stglm.fit(X, C1, labels, Y).betas[:, 0, :]  # (v, n)
```

Estimating the shape and the amplitudes from the same data is circular for some
uses. See [condition-glm-proposal.md](condition-glm-proposal.md) for when to
learn the shape on other runs.

## Condition GLM

`fit_condition_glm` fits one response per condition and the nuisance terms
jointly by ordinary least squares:

    Y = X gamma + sum_k S_k alpha_k + error

It needs no trial blocks or labels. Build the condition blocks from event onsets
with `trial_regressors` and `sum_condition_blocks`, or pass your own. See
[condition-glm-proposal.md](condition-glm-proposal.md) for the scientific
background and the validation guidance.

```python
result = stglm.fit_condition_glm(X, S, Y,
                                 rank_tol=1e-10,
                                 voxel_chunk_size=1024,
                                 check_finite=True,
                                 copy="if_needed")
```

### Inputs

| Arg | Shape | Description |
|-----|-------|-------------|
| `X` | `(t, p)` | Nuisance regressors (intercept, drift, motion) |
| `S` | `(k, b, t)` | Condition blocks. Always 3-D: use `(1, b, t)` for a pooled fit and `(k, 1, t)` for scalar conditions |
| `Y` | `(t, v)` | Voxel time series |

Unlike `C` in `fit`, a 2-D `S` is rejected. The number of basis functions is
never guessed from the number of dimensions.

Copy policies are the same as for `fit`. `voxel_chunk_size` only limits the
memory used to compute residuals. `check_finite=False` skips the check of `Y`
only, and a voxel with non-finite data then gets NaN results.

### Return

`ConditionGlmResult` with fields:

| Field | Shape | Description |
|-------|-------|-------------|
| `betas` | `(v, b, k)` | Condition coefficients |
| `gamma` | `(v, p)` | Nuisance coefficients |
| `rss` | `(v,)` | Residual sum of squares per voxel |
| `diagnostics` | `ConditionGlmDiagnostics` | See below |
| `dims` | `ConditionGlmDims` | `t`, `p`, `b`, `k`, `v` |

`ConditionGlmDiagnostics` fields:

| Field | Description |
|-------|-------------|
| `rank` | Numerical rank of the column-scaled design |
| `column_count` | `p + k * b` |
| `rcond` | Reciprocal condition number of the column-scaled design |
| `row_count` | `t` |
| `rows_minus_rank` | `t - rank`. Not an inferential degrees of freedom: filtering and temporal correlation reduce the effective value |

### Numerical behaviour

Each design column is scaled to unit norm before factorizing, and
coefficients are returned in the original units. The rank decision therefore
does not depend on the units of each column. Rank-deficient designs, including
all-zero columns, raise `StglmInputError` with a message that names every
column involved, counted from 0, for example `S condition 1 basis 0`.

The fit is written in NumPy, and the MATLAB function follows the same steps.
Both are tested against `tests/fixtures/condition_glm.json`, which also checks
that the betas from `fit` equal the condition estimate plus the trial
correction.

### Summing trial blocks

```python
blocks = stglm.sum_condition_blocks(C, labels)
result = stglm.fit_condition_glm(X, blocks.S, Y)
```

`C` is `(n, b, t)` or `(n, t)`. Labels can be any integers, so combined labels
such as `run * K + condition` give one curve per run and condition in a single
joint fit. Absent labels are omitted, and `blocks.condition_ids` gives the
sorted label value of each condition in `blocks.S`. The fit does not know about
runs: put run-specific intercepts and drift terms in `X`.

### Example

```python
import numpy as np
import stglm

t = 200
frame_times = np.arange(t) * 1.0
onsets = np.arange(5, 190, 10)
labels = np.arange(onsets.size) % 2
X = np.column_stack([np.ones(t), np.linspace(-1, 1, t)])
Y = np.random.default_rng(0).normal(size=(t, 3))

basis = stglm.fir_basis(window=(0, 5), bin_width=1)
C = stglm.trial_regressors(onsets, frame_times, basis)
S = stglm.sum_condition_blocks(C, labels).S
result = stglm.fit_condition_glm(X, S, Y)
print(result.betas.shape)  # (3, 5, 2) = (v, b, k)
```

## Errors

| Exception | When |
|-----------|------|
| `stglm.StglmInputError` | Shape mismatch, invalid labels, non-finite values, bad options, rank-deficient condition design |
| `stglm.StglmSolverError` | Internal solver failure |
| `stglm.StglmError` | Base class for both |

## Important Notes

- `k` (class count) is derived from labels as `max(labels) + 1`, not passed explicitly
- `k` can vary across permutations, so batch results have per-permutation `class_count` in diagnostics
- Invalid trials (ill-conditioned block solve) produce NaN betas
- X and Y must share the same time axis (`t`); all censoring must be applied before calling
- C's time axis is the last axis: `C[trial, basis, time]` or `C[trial, time]`
