# stglm — Matlab API Reference

## Build

```matlab
addpath('matlab');
build_mex;
```

Or from a shell:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); build_mex"
```

## Dimensions

| Name | Meaning |
|------|---------|
| `T` | time points |
| `p` | nuisance regressors in X |
| `N` | trials |
| `B` | basis functions per trial |
| `K` | classes (derived as `max(labels) + 1`) |
| `V` | voxels |
| `M` | permutations |

## Single Fit

```matlab
betas = stglm_fit(X, C, labels, Y);
betas = stglm_fit(X, C, labels, Y, opts);
[betas, diag] = stglm_fit(X, C, labels, Y, opts);
```

### Inputs

| Arg | Shape | Type | Description |
|-----|-------|------|-------------|
| `X` | `(T, p)` | double | Nuisance/shared regressors (intercept, drift, motion) |
| `C` | `(T, N)` or `(T, B, N)` | double | Trial basis blocks. 2-D for scalar B=1, 3-D for multi-basis |
| `labels` | `(N,)` | int32 | 0-based class label per trial, values in `0..K-1` |
| `Y` | `(T, V)` | double | Voxel time series |
| `opts` | struct | (optional) | Options struct |

**Note on C layout:** Matlab uses `(T, B, N)` — time first, then basis, then trial. This differs from the Python layout `(n, b, t)`.

### Options

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `rank_tol` | double | `1e-10` | Tolerance for numerical rank detection. Also the smallest fraction of a trial regressor's squared norm that must remain after projecting out the base design; trials below it are invalid (NaN) |
| `voxel_chunk_size` | int | `256` | Voxels processed per chunk |

### Outputs

| Output | Shape | Description |
|--------|-------|-------------|
| `betas` | `(N, B, V)` | Per-trial basis coefficient estimates |
| `diag` | struct | Diagnostics: `invalid_trial_count`, `rank`, `rcond_estimate` |

### Example

```matlab
t = 8; n = 4; v = 2;
X = ones(t, 1);
C = zeros(t, n);
C(1:2, 1) = [1.0; 0.1];
C(2:3, 2) = [1.0; 0.1];
C(3:4, 3) = [1.0; 0.1];
C(4:5, 4) = [1.0; 0.1];
labels = int32([0; 1; 0; 1]);
Y = [0.2 + 0.1*(0:t-1)', 1.0 + 0.2*(0:t-1)'];

[betas, diag] = stglm_fit(X, C, labels, Y);
size(betas)  % [4 1 2] = (N, B, V)
```

### Simulated Data Helper

```matlab
data = stglm_simulated_data(struct('trial_count', 4, 'basis_count', 2, 'voxel_count', 3));
result = stglm_smoke_real_data(data);
```

## Building Regressors from Event Onsets

The same design step feeds both `stglm_fit` and `stglm_fit_condition_glm`.
Choose a basis for the response shape, then build `C` from the event onsets.
None of these functions need MEX files.

```matlab
basis = stglm_bspline_basis([0, 20], 10, struct('zero_start', true));
C = stglm_trial_regressors(onsets, frame_times, basis);

% One response per condition
S = stglm_sum_condition_blocks(C, labels);
betas = stglm_fit_condition_glm(X, S, Y, basis.n_basis);
curves = stglm_hrf_curve(basis, betas, lags);                % (K, numel(lags), V)

% One set of betas per trial
trial_betas = stglm_fit(X, C, int32(labels), Y, struct());   % (N, B, V)
```

All times are in seconds, and lags are times since event onset.

| Function | Returns |
|----------|---------|
| `stglm_fir_basis(window, bin_width)` | FIR basis: one coefficient per time bin. Makes no assumption about shape |
| `stglm_bspline_basis(window, n_basis, opts)` | Cubic B-splines with even knots: a smooth curve with few coefficients. The curve is free at both ends unless `opts.zero_start` or `opts.zero_end` is true |
| `stglm_template_basis(lags, values)` | Known shapes, such as an estimated or canonical HRF, one per column |
| `stglm_trial_regressors(onsets, frame_times, basis, opts)` | `C` with shape `(T, B, N)` |
| `stglm_hrf_curve(basis, betas, lags)` | Response curves, with the `B` dimension of `betas` replaced by lags |
| `stglm_evaluate_basis(basis, lags)` | The basis functions themselves, `(numel(lags), B)`, for plotting or checking |

- **Onsets between frames.** Each regressor is the basis evaluated at
  `frame_time - onset`, so onsets are never rounded to a frame. FIR bin `i`
  covers `start + (i-1)*bin_width <= lag < start + i*bin_width`.
- **Several runs.** For concatenated runs, pass `opts.onset_runs` and
  `opts.frame_runs`. Responses then stop at the end of their run, and times may
  restart at zero in each run. Run intercepts and drift terms still belong in `X`.
- **Event durations are not used.** The basis describes the response to the
  whole event, so the window should cover the event and its recovery. To fit
  events of several durations with one fixed HRF, convolve it with each
  duration and use one template per duration.
- **One event in a class.** `stglm_fit` returns NaN for a trial that is the only one
  with its label. Use `stglm_fit_condition_glm` for a condition with a single event.
- **Template scale.** Values are used as given, so their scale sets the units of
  the betas.

To estimate the response shape first and then get one amplitude per trial, turn
the curve into a template:

```matlab
lags = 0:0.1:20;
pooled = stglm_sum_condition_blocks(C, zeros(numel(onsets), 1));
hrf = stglm_hrf_curve(basis, stglm_fit_condition_glm(X, pooled, Y, basis.n_basis), lags);
C1 = stglm_trial_regressors(onsets, frame_times, stglm_template_basis(lags, hrf(1, :, voxel)));
amplitudes = stglm_fit(X, C1, int32(labels), Y, struct());   % (N, 1, V)
```

Estimating the shape and the amplitudes from the same data is circular for some
uses. See [condition-glm-proposal.md](condition-glm-proposal.md) for when to
learn the shape on other runs.

## Condition GLM

`stglm_fit_condition_glm` fits one response per condition and the nuisance
terms jointly by ordinary least squares, `Y = X*gamma + sum_k S(:,:,k)*alpha_k`.
It needs no trial blocks, labels or MEX files. See
[condition-glm-proposal.md](condition-glm-proposal.md) for the scientific
background and the validation guidance.

```matlab
betas = stglm_fit_condition_glm(X, S, Y, B);
[betas, info] = stglm_fit_condition_glm(X, S, Y, B, opts);
```

### Inputs

| Arg | Shape | Description |
|-----|-------|-------------|
| `X` | `(T, P)` | Nuisance regressors (intercept, drift, motion) |
| `S` | `(T, B, K)`, or `(T, B)` when `K = 1` | Condition blocks. Use `(T, 1, K)` for scalar conditions |
| `Y` | `(T, V)` | Voxel time series |
| `B` | scalar | Basis functions per condition. Required |
| `opts` | struct | Optional: `rank_tol` (default `1e-10`), `voxel_chunk_size` (voxels per chunk when computing residuals, default `1024`) |

`B` is required because MATLAB drops a trailing singleton dimension, so a
pooled `T x B x 1` array arrives as `T x B`. That is indistinguishable from
`K` scalar conditions by shape alone. `size(S, 2)` must equal `B`. This differs
from `C` in `stglm_fit`, where a 2-D array means one basis function per trial.

### Outputs

| Output | Shape | Description |
|--------|-------|-------------|
| `betas` | `(K, B, V)` | Condition coefficients |
| `info.gamma` | `(P, V)` | Nuisance coefficients |
| `info.rss` | `(V, 1)` | Residual sum of squares per voxel |
| `info.rank` | double | Numerical rank of the column-scaled design |
| `info.column_count` | double | `P + K*B` |
| `info.rcond` | double | Reciprocal condition number of the column-scaled design |
| `info.row_count` | double | `T` |
| `info.rows_minus_rank` | double | `T - rank`. Not an inferential degrees of freedom |

Each design column is scaled to unit norm before factorizing, so the rank
decision does not depend on column units. Rank-deficient designs raise
`stglm_fit_condition_glm:rankDeficient` with a message naming every
column involved, counted from 1, for example `S condition 2 basis 1`.

### Summing trial blocks

```matlab
[S, condition_ids] = stglm_sum_condition_blocks(C, labels);
betas = stglm_fit_condition_glm(X, S, Y, size(S, 2));
```

`C` is `(T, B, N)` or `(T, N)`. Labels can be any integer values, so combined
labels such as `run*K + condition` give one curve per run and condition in a
single joint fit. Absent labels are omitted, and `condition_ids` gives the
sorted label value of each condition in `S`. Put run-specific intercepts and
drift terms in `X`.

### Example

```matlab
T = 200;
frame_times = 0:T-1;
onsets = 5:10:189;
labels = mod(0:numel(onsets)-1, 2);
X = [ones(T, 1), linspace(-1, 1, T)'];
Y = randn(T, 3);

basis = stglm_fir_basis([0, 5], 1);
C = stglm_trial_regressors(onsets, frame_times, basis);
S = stglm_sum_condition_blocks(C, labels);
[betas, info] = stglm_fit_condition_glm(X, S, Y, basis.n_basis);
size(betas)  % [2 5 3] = (K, B, V)
```

## Permutation Testing

### Prepare

```matlab
perm = stglm_prepare_permutation_fit(X, C, Y);
perm = stglm_prepare_permutation_fit(X, C, Y, opts);
```

Takes the same inputs as `stglm_fit` except `labels`. Returns a `StglmPreparedPermutationFit` handle object.
The handle retains references to the input arrays so Rust can borrow Matlab-owned
memory without copying it. Treat `X`, `C`, and `Y` as read-only for the lifetime
of the prepared handle.

### Single Permutation Fit

```matlab
[betas, diag] = perm.fit(labels);
% betas: (N, B, V)
```

### Batch Permutation Fit

```matlab
[betas_null, diag_null] = perm.fit_many(labelings);
[betas_null, diag_null] = perm.fit_many(labelings, opts);
```

| Arg | Shape | Type | Description |
|-----|-------|------|-------------|
| `labelings` | `(N, M)` | int32 | One relabeling per column |
| `opts` | struct | (optional) | Batch options |

Batch options:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_threads` | int | auto | Thread count |
| `block_size` | int | auto | Permutations per parallel block |
| `output` | char | `'memory'` | `'memory'` returns `(N, B, V, M)` betas to Matlab, `'npy'` writes betas/diagnostics to disk |
| `path` | char | required for `'npy'` | Output `.npy` path when `opts.output = 'npy'` |

| Output | Shape | Description |
|--------|-------|-------------|
| `betas_null` | `(N, B, V, M)` | All permutation betas |
| `diag_null` | `1 x M` struct array | Per-permutation diagnostics |

Each `diag_null(i)` has fields: `invalid_trial_count`, `rank`, `rcond_estimate`, `class_count`, `status`

Runtime notes:

- `num_threads` controls the outer Rust permutation worker pool, not Matlab's BLAS threads.
- `block_size` changes the scheduler granularity for permutation batches and can materially affect throughput.
- `output='memory'` is convenient but can allocate a very large `(N, B, V, M)` Matlab array.
- `output='npy'` is the better choice for large permutation sweeps and thread microbenchmarks.

### Cleanup

```matlab
delete(perm);  % releases native handle
```

The handle is released automatically when `perm` goes out of scope, but explicit `delete` is recommended for large problems.

### Full Permutation Workflow

```matlab
addpath('matlab');

% Set up problem
X = ones(T, 1);
C = build_trial_basis_blocks(...);  % (T, B, N) or (T, N)
labels = int32(condition_labels);    % 0-based
Y = fmri_data;                       % (T, V)

% Observed fit
[betas_obs, diag_obs] = stglm_fit(X, C, labels, Y);

% Prepare for permutations
perm = stglm_prepare_permutation_fit(X, C, Y);

% Generate permutations (N x M, one column per permutation)
M = 5000;
labelings = int32(zeros(numel(labels), M));
for i = 1:M
    labelings(:, i) = labels(randperm(numel(labels)));
end

% Run batch
[betas_null, diag_null] = perm.fit_many(labelings);

% Cleanup
delete(perm);

% betas_obs:  (N, B, V)
% betas_null: (N, B, V, M)
```

## NPY Memory-Mapping Utilities

For large permutation runs that write to `.npy` on disk:

```matlab
% Memory-map a .npy file
[data, info] = stglm_npy_mmap('permutation_betas.npy');
% data shape: Matlab reversal of C-order (n, b, v, m)
% info.raw_shape: original shape [m, v, b, n]
% info.matlab_shape: reversed shape [n, b, v, m]

% Load diagnostics sidecar
diag = stglm_load_permutation_diagnostics('permutation_betas.status.npy');
% diag: 1 x M struct array with status, invalid_trial_count, rank, rcond_estimate, class_count
```

Only C-order (`fortran_order=False`) float64 `.npy` files are supported.

## Runtime Knobs

### `STGLM_REDUCED_CTY_MODE`

Reduced-apply paths can build `C'Y` in three modes:

- `auto`
- `dense`
- `segmented`

The default is `auto`. Use this environment variable when you want an explicit dense-vs-segmented comparison:

```matlab
setenv('STGLM_REDUCED_CTY_MODE', 'dense');
addpath('matlab');
build_mex;
```

### Matlab BLAS Thread Pinning

`build_mex` links against MATLAB's BLAS/LAPACK, so permutation thread sweeps can be confounded by MATLAB BLAS threading unless you pin it.

For controlled permutation benchmarks:

```matlab
old_threads = maxNumCompThreads;
cleanup = onCleanup(@() maxNumCompThreads(old_threads));
maxNumCompThreads(1);
```

## Benchmark Modes

[`matlab/compare_matlab_vs_rust_apply.m`](matlab/compare_matlab_vs_rust_apply.m) supports two top-level modes via `benchmark_mode`:

- `scientific_end_to_end`
  - runs the observed-fit and permutation comparisons across MATLAB and Rust/MEX paths
  - use this for workflow-facing performance and beta-agreement checks
- `kernel_microbenchmark`
  - skips the scientific comparison phases and runs the controlled Rust permutation thread sweep
  - use this for tuning `num_threads`, `block_size`, `output`, and BLAS thread pinning

## Important Notes

- Labels are **0-based** (values `0..K-1`), matching the Python convention
- `K` (class count) is derived automatically from labels
- Invalid trials (ill-conditioned block solve) produce NaN betas
- X, C, and Y must share the same time axis `T`; apply censoring before calling
- C uses `(T, B, N)` in Matlab vs `(n, b, t)` in Python — time axis differs
- Output betas are `(N, B, V)` in Matlab vs `(v, b, n)` in Python
- Condition GLM: `S` is `(T, B, K)` in Matlab vs `(k, b, t)` in Python, and betas are `(K, B, V)` vs `(v, b, k)`
