# Reduced Apply Status: 2026-04-12

## Goal

Improve `stglm` performance on real fUS data, especially for prepared permutation fits, while keeping a path open for:

- one-shot observed fits
- MATLAB and Python frontends
- reuse across related HRF basis spaces

The main question became:

- is the bottleneck in factorization/setup, or in the apply step against `Y`?

The current answer is:

- the dominant win comes from changing the apply algebra
- factorization choice matters much less until after that

---

## Data / Shapes Driving The Work

Real fUS example:

- `T = 10800` timepoints
- `p = 5` nuisance regressors
- `N = 469` modeled trials
- `K = 8` classes
- `V = 18304` voxels
- current benchmark case is `B = 1`

Important dimensions:

- `X`: `T x p`
- `C`: `T x N` for `B=1`, conceptually `T x N x B` in general
- `Y`: `T x V`
- `A = [X | S]`, where `S` is class-summed `C`
- `q = p + K*B`, so for the real scalar case `q = 13`

The key scaling contrast is:

- dense / estimator-style apply scales with `T`
- reduced apply scales with `q`

For the real case, replacing `T = 10800` with `q = 13` is the major algorithmic opportunity.

---

## Algorithmic Options Considered

### 1. Current dense apply

Conceptually:

- build workspace from `X`, `C`, `labels`
- compute class term from `U * Y`
- compute correction term from `V' * Y`

This is exact, but still carries a large time-by-voxel multiply.

### 2. Estimator / 3dLSS-style apply

Conceptually:

- build explicit estimator rows `W`
- compute `betas = W * Y`

This is closer to AFNI `3dLSS` thinking and can beat naive dense apply, but it still scales with `T`.

Outcome from MATLAB prototypes:

- modest improvement over dense apply
- not the main win

### 3. Reduced apply

Key identity:

`V = C - A * XC`

therefore:

`V'Y = C'Y - XC' * (A'Y)`

where:

- `XC` solves `A * XC ≈ C`
- `A'Y = [X'Y; S'Y]`
- `S'Y` is obtained by class-summing rows of `C'Y`

This is exact.

Implications:

- cache `X'Y` and `C'Y` once
- per permutation, rebuild only small label-dependent pieces
- avoid large `V' * Y` in time-space

This was the first formulation that produced order-of-magnitude wins in MATLAB.

### 4. Full vs projected formulation

Projected path:

- residualize out `X` first
- solve only in the orthogonal complement

Outcome:

- numerically equivalent
- not the main source of speedup
- extra cache/prep complexity

Current conclusion:

- prefer the full formulation first

### 5. Pivoted QR vs unpivoted QR vs Cholesky

We tested / discussed:

- pivoted QR
- unpivoted QR
- normal equations + Cholesky
- projected/full combinations in MATLAB

Outcome from MATLAB solve-formulation comparisons:

- before reduced apply, all solver variants landed in roughly the same total runtime range
- that is because the apply step dominated

So the main conclusion was:

- factorization choice was not the first-order issue

However, after reduced apply, setup/factorization matters more again, so Cholesky remains a serious candidate for the next optimization step.

---

## MATLAB Work

### `compare_current_vs_stglm.m`

Location:

- `/Users/robince/Documents/git/PPC_directional_tuning/robince/compare_current_vs_stglm.m`

Purpose:

- original end-to-end comparison on a real session

Compares:

- current MATLAB baseline:
  - build `N` per-trial pseudoinverse rows
  - one `(N x T) * (T x V)` GEMM
- Rust/MEX `stglm_fit(...)` for observed
- Rust/MEX prepared permutation path via `stglm_prepare_permutation_fit(...).fit(labels)`

This is still the main real-session benchmark script.

### `compare_real_solve_formulations.m`

Location:

- `/Users/robince/code/stglm/matlab/compare_real_solve_formulations.m`

Purpose:

- compare solve-side formulations on real `X/C/Y/labels`

Includes:

- pivoted QR
- QR
- Cholesky
- projected/full variants
- sparse class-sum builders

Main conclusion:

- solver choice and sparse class-sum construction did not materially change total runtime before reduced apply

### `compare_real_apply_reformulations.m`

Location:

- `/Users/robince/code/stglm/matlab/compare_real_apply_reformulations.m`

Purpose:

- isolate apply-side algebraic reformulations on real data

Includes:

- dense apply
- reduced apply
- estimator / 3dLSS-like apply
- projected/full variants

Main conclusion:

- reduced apply is the real win
- estimator helps somewhat
- projected is secondary

This script is still the clearest evidence for the reduced-apply idea.

### `compare_matlab_vs_rust_apply.m`

Location:

- `/Users/robince/code/stglm/matlab/compare_matlab_vs_rust_apply.m`

Purpose:

- real-session comparison between:
  - current MATLAB baseline
  - Rust/MEX `stglm`
  - MATLAB prepared hybrid path
  - MATLAB prepared fully reduced path

Important note:

- this script was later corrected to use a `pinv(A)`-derived MATLAB setup because the earlier normal-equation / Cholesky path gave fast but numerically wrong results on the real dataset
- it now includes:
  - MATLAB hybrid:
    - class term via `U * Y`
    - correction via reduced `C'Y - XC' * (A'Y)`
  - MATLAB fully reduced:
    - class term from cached `A'Y`
    - correction via reduced `C'Y - XC' * (A'Y)`

This should now be the latest comparison script to run when checking Rust vs MATLAB apply behavior on the real session.

Important timing caveat:

- in the current script, Phase 4 observed timings for MATLAB include `build S + setup + apply`
- but Phase 7 permutation timings for MATLAB currently time only the `apply_*` call
- `build_class_sums(...)` and `setup_full_pinv(...)` are currently outside the timed region in Phase 7
- so the printed MATLAB permutation `per-perm` and `total` numbers are not yet apples-to-apples with Rust prepared timings

Latest real-session output after fixing the MATLAB chunk-loop bug:

- observed:
  - current baseline: `13.73 ± 0.47 s`
  - Rust dense one-shot: `2.45 ± 0.15 s`
  - Rust reduced one-shot: `1.29 ± 0.02 s`
  - MATLAB hybrid observed fit-only: `0.50 ± 0.04 s`
  - MATLAB reduced observed fit-only: `0.27 ± 0.03 s`
  - MATLAB prepared + reduced observed: `1.77 s`
- observed beta agreement:
  - Rust dense: exact up to `~1e-11 RMSE`
  - Rust reduced: exact up to `~1e-10 RMSE`
  - MATLAB hybrid: exact up to `~1e-11 RMSE`
  - MATLAB reduced: exact up to `~1e-9 RMSE`
- permutations:
  - current baseline: `14.99 ± 1.39 s`
  - Rust prepared reduced: `0.20 ± 0.03 s` per perm, `1.29 s` prepare
  - MATLAB hybrid/reduced permutation rows currently understate total cost because they exclude setup/build in timing

Interpretation:

- Rust reduced one-shot should be compared against MATLAB `prepared + reduced`, not against MATLAB `reduced fit-only`
- on that apples-to-apples observed comparison, Rust one-shot reduced (`1.29 s`) is faster than MATLAB prepared + reduced (`1.77 s`)
- the raw MATLAB `0.27 s` observed reduced number is the post-cache fit-only time, so it is not directly comparable to a one-shot Rust call that computes its caches internally
- the current MATLAB permutation `0.05 s` reduced number is also not directly comparable to Rust `0.20 s`, because the MATLAB timing excludes per-permutation `S` build and setup

---

## Rust Status

### Earlier optimizations already landed

Before reduced apply:

- zero-copy matrix views / chunk views
- in-place residualization for `v_flat`
- scratch reuse for prepared fits
- `B=1` scalar fast path for trial corrections
- skip `NaN` fill when all trials valid

These improved the old path, especially observed fits, but did not explain the big permutation opportunity.

### Current prepared permutation path

Current status in Rust:

- prepared permutation path is now **fully reduced**
- `PreparedPermutationProblem` now caches:
  - `X'Y`
  - `C'Y`
- setup workspace now retains:
  - `XC`
  - active-class mapping
  - small `(A'A)^(-1)`-equivalent state derived from the pseudoinverse rows
- prepared apply now:
  - builds `A'Y = [X'Y; S'Y]`
  - derives class coefficients from cached small solve state
  - computes correction via `C'Y - XC' * (A'Y)`
  - does not require `U * Y`

This means the prepared Rust path should now be much closer to the fully reduced MATLAB path than before.

### Current one-shot direct fit path

One-shot direct fit still defaults to the old dense apply path.

However, there is now an opt-in reduced-apply flag:

- `FitOptions.use_reduced_apply`

and in MATLAB:

- `stglm_fit(X, C, labels, Y, struct('use_reduced_apply', true))`

This was added because real-data results suggested the reduced path may also be beneficial for one-shot observed fits, depending on the cache cost tradeoff and actual implementation constants.

### Rust/MEX plumbing status

Implemented:

- core `FitOptions.use_reduced_apply`
- FFI `StglmOptions.use_reduced_apply`
- MATLAB option parsing in:
  - `matlab/src/stglm_fit_mex.cpp`
  - `matlab/src/stglm_perm_mex.cpp`
- MEX targets rebuilt successfully

### Validation status

Currently passing:

- `cargo test -p stglm-core -p stglm-ffi`

Added regression coverage:

- reduced-apply one-shot matches default one-shot for scalar fixtures
- reduced-apply one-shot matches default one-shot for block fixtures
- prepared permutation tests remain green

---

## Current Interpretation

### What we now believe strongly

1. The big algorithmic win is reduced apply.
2. Projection is not the key idea.
3. Sparse class-sum building is real but not the main bottleneck.
4. Factorization choice matters less before reduced apply, and more after reduced apply.
5. Rust is justified mainly as a shared backend for MATLAB and Python, not just as a “faster language”.

### What is still uncertain

1. How close the Rust prepared fully reduced path is now to the MATLAB fully reduced path on the real session.
2. Whether one-shot reduced apply is consistently better than the default one-shot path on real data.
3. Whether a Cholesky setup path becomes worthwhile now that the prepared apply is much cheaper.

---

## Why The Current Compare Script Did Not Compare Dense vs Fast Single-Fit Rust

At the time the earlier comparison script was written:

- the reduced-apply work had only been implemented in the prepared permutation path
- one-shot `stglm_fit(...)` still used the old direct path

So the script naturally compared:

- current baseline
- one-shot Rust default
- prepared Rust permutation

Only later was the single-fit reduced-apply option added.

So the current script lag is procedural, not conceptual:

- the one-shot reduced option exists now
- the benchmark script still needs to add an explicit observed-fit comparison between:
  - `stglm_fit(..., struct())`
  - `stglm_fit(..., struct('use_reduced_apply', true))`

That should be one of the next benchmark updates.

---

## Cholesky vs QR: Current View

There was no evidence that QR was fundamentally better than Cholesky for these problem sizes before reduced apply.

Earlier MATLAB solve-formulation tests suggested:

- Cholesky was often competitive
- sometimes slightly faster
- but total fit times were mostly dominated by apply, so it was hard to draw strong conclusions

Important caveat:

- the earlier very fast MATLAB reduced results that disagreed strongly with Rust were traced to the normal-equation / Cholesky reference path, not to reduced apply itself
- on `processes_session.mat`, a direct MATLAB reduced implementation using `pinv(A)` matches Rust to numerical precision chunk-by-chunk
- the normal-equation path had `rcond(A' * A) ≈ 4.9e-08`, which is the squared conditioning of the original problem and is a plausible explanation for the catastrophic beta mismatch
- so the apparent Cholesky speedup was not a valid correctness-preserving target

Current recommendation:

1. First rerun the latest `pinv(A)`-based MATLAB vs Rust comparison.
2. If Rust fully reduced matches MATLAB algebraically but is still materially slower, revisit setup cost.
3. Only after that should Cholesky be reconsidered, and then only as a guarded fast path with a robust fallback and explicit numerical checks.

So Cholesky is no longer a trusted reference path. It remains a possible optimization idea, but only after the fully reduced QR/pinv-aligned path is validated end to end.

---

## Next Steps

### Immediate

1. Run the latest `compare_matlab_vs_rust_apply.m`.
   Goals:
   - verify MATLAB hybrid matches Rust prepared path numerically
   - verify MATLAB reduced matches Rust prepared fully reduced path numerically
   - compare timing gaps directly

2. Run `compare_current_vs_stglm.m` again with the rebuilt MEX.
   Goal:
   - see the effect of the fully reduced prepared Rust path on the main real-session benchmark

3. Add a one-shot observed-fit benchmark line for:
   - `stglm_fit(..., struct())`
   - `stglm_fit(..., struct('use_reduced_apply', true))`

### Near-term

4. If one-shot reduced apply is consistently faster on the real data:
   - consider making it the default for one-shot fits, or
   - add a heuristic/auto mode

5. If prepared fully reduced Rust still trails MATLAB QR reduced materially:
   - profile setup vs apply explicitly
   - determine whether the remaining gap is:
     - setup/factorization
     - chunk scheduling
     - BLAS/threading behavior

### After that

6. Revisit Cholesky setup:
   - add a normal-equation / Cholesky fast path
   - keep QR fallback for robustness

7. Basis-reuse work:
   - define a master basis representation
   - cache `C_master'Y`
   - support canonical / temporal / dispersion subsets from that cache

This is still the cleanest route for efficient HRF-basis comparisons.
