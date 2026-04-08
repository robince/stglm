# Rust Structured LSS GLM Design

## Summary

Build a Rust-based numerical core for efficient structured single-trial LSS GLM fitting, following the class-aware multi-basis formulation in [class_aware_lss_spec_v2.md](/Users/robince/code/stglm/plans/class_aware_lss_spec_v2.md). The first shipped milestone targets a stateless Matlab MEX interface over a Rust core and C ABI, with future extension points for permutation workflows, Python bindings, and regularization.

The design is centered on multi-basis per-trial coefficient estimation from day one. Scalar single-beta estimation remains important and should receive a specialized fast path when it offers a clear performance advantage, but the public semantics are always "one coefficient vector per trial" with basis dimension `B >= 1`.

## Goals

- Implement the class-aware structured LSS estimator defined in [class_aware_lss_spec_v2.md](/Users/robince/code/stglm/plans/class_aware_lss_spec_v2.md).
- Support multiple voxels in a single fit call.
- Make multi-basis per-trial estimation a first-class feature.
- Ship a Matlab-compatible v1 through a thin MEX wrapper over a stable Rust C ABI.
- Optimize for dense fMRI and fUS-style workloads with moderate-to-large `T`, `N` up to about `1000`, small `B` in common cases, and large voxel count `V`.
- Keep the internal architecture compatible with a future permutation-specific API.
- Leave a clean extension point for future ridge regularization without exposing it in v1.

## Non-Goals For V1

- No public workspace-handle API in Matlab.
- No Python wrapper in the first shipped milestone.
- No public ridge regularization API.
- No attempt to make the first release numerically identical to AFNI 3dLSS in every edge case.
- No overloading of the standard fit path with permutation-batch behavior.

## Context

The repository currently contains the target mathematical specification in [class_aware_lss_spec_v2.md](/Users/robince/code/stglm/plans/class_aware_lss_spec_v2.md) and AFNI's scalar 3dLSS reference implementation in [3dLSS.c](/Users/robince/code/stglm/plans/3dLSS.c). The AFNI implementation is useful as prior art for bordering-style estimator construction and general numerical intent, but the new implementation should be designed from first principles around the multi-basis class-aware formulation and the target Rust/MEX architecture.

## Architecture

The system is split into three layers.

### 1. `stglm-core`

This Rust crate owns the numerical method. It is responsible for:

- validating normalized solver inputs
- building class-sum basis blocks
- constructing the base matrix `A = [X S]`
- factorizing `A`
- solving against all trial basis columns in batch
- computing projected trial blocks
- computing per-trial small systems and estimator metadata
- applying the estimator to multi-voxel `Y` in chunks

This layer is not Matlab-specific and should not contain MEX, `mxArray`, or wrapper concerns.

### 2. `stglm-ffi`

This layer exposes a stable C ABI over the Rust core. It accepts plain pointers, dimensions, and option structs, and returns status, diagnostics, and output buffers. The ABI is designed for Matlab first, but intentionally generic enough to support a later Python wrapper.

### 3. `stglm-mex`

This is a thin C or C++ MEX layer that:

- validates Matlab inputs
- checks shapes and dtypes
- normalizes options
- marshals raw pointers into the C ABI
- allocates Matlab outputs
- converts solver errors into Matlab errors

No numerical logic should live here.

## Core Design

Although the public v1 API is stateless, the Rust implementation should still be structured around explicit setup and apply phases internally. This keeps the code aligned with the math specification and makes future permutation support straightforward.

### `DesignInput`

Represents validated problem inputs:

- `X : (T, p)`
- `C` in a normalized trial-major basis-block layout
- `labels : (N,)`
- dimensions and solver options

Its job is to turn wrapper-provided buffers into a canonical solver representation.

### `SetupWorkspace`

Represents all expensive state for one label assignment. It contains:

- dimensions and options
- normalized labels
- class counts
- class sums `S`
- flattened class sums `Sflat`
- base matrix `A`
- decomposition state for `A`
- rank and conditioning diagnostics
- selected class-estimator rows or equivalent solver products
- projected trial blocks
- per-trial small matrices
- trial validity flags
- scratch buffers for batched solves and chunked apply

This is an internal type in v1, not a Matlab-visible handle.

### `ApplyEngine`

Consumes a `SetupWorkspace` plus voxel data `Y : (T, V)` and produces output coefficient blocks. It should be written around chunked dense linear algebra over many voxels.

### `Diagnostics`

Returned from the fit call and designed to survive future backend growth. It should include:

- decomposition method used
- rank estimate and condition summary for `A`
- invalid-trial count
- optional per-trial validity flags
- timing or kernel-level counters if useful later

## Data Model

The public solver semantics are block-structured.

- Each trial `i` has a basis block `C_i : (T, B)`.
- Each class sum `S_h : (T, B)` is also a block.
- The output for each trial is a coefficient vector `tau_i : (B,)` per voxel.

The solver is therefore designed around structured single-trial coefficient vectors rather than scalar betas.

The MEX-facing output should preserve this meaning. The recommended Matlab-visible shape is:

- `betas : (N, B, V)`

The Rust core may use flattened storage such as `(N * B, V)` internally if that improves dense BLAS-compatible execution.

For the trial basis input, the canonical internal and ABI layout should optimize compute rather than mirror any platform default blindly. The canonical flattened order is:

- `(trial i, basis b) -> column i * B + b`

This corresponds naturally to:

- Matlab wrapper input shape `C : (T, B, N)`
- Python wrapper input shape chosen to preserve the same trial-major basis-block memory order, or an explicit flattened `Cflat : (T, N * B)`

## Multi-Basis And Scalar Fast Path

Multi-basis estimation is a first-class v1 requirement. The implementation must natively support:

- `B = 1` scalar single-trial estimates
- `B = 2` canonical HRF + temporal derivative
- `B = 3` HRF + temporal + dispersion derivative
- larger `B` values such as FIR blocks

However, scalar `B = 1` usage is expected to be common enough that the core should special-case it when there is a clear performance benefit.

The resulting policy is:

- one unified public API for all `B`
- internal dispatch on `B`
- specialized scalar execution path for `B = 1` where it reduces overhead or memory traffic
- general block path for `B > 1`

Correctness tests must verify that the scalar fast path agrees with the general formulation when both apply.

## Linear Algebra Backend

The first implementation should use a pivoted QR-based backend rather than mirroring AFNI's current SVD-first decomposition strategy.

Reasons:

- pivoted QR is a strong first-principles choice for dense least-squares problems with possible column dependence
- it should be materially faster than SVD in typical well-behaved workloads
- it retains useful rank-awareness
- it matches the desired solve-oriented implementation style

The rest of the solver should depend only on a narrow decomposition interface that can later support an SVD backend.

The backend contract should support:

- solving least-squares against one or many right-hand sides
- projecting columns out of the span of `A`
- returning rank and conditioning diagnostics

This keeps the surrounding algorithm independent of the chosen factorization and leaves room for:

- future SVD backend for robustness and AFNI comparison
- future backend selection policy
- future regularized solves

## External API

### Rust C ABI

V1 should expose a small, stateless ABI surface.

Primary function:

- one standard fit entry point for the class-aware structured LSS solver

Planned later:

- one separate permutation-oriented entry point

The ABI should use:

- column-major `double` buffers
- plain C-compatible dimension structs
- plain C-compatible option structs
- explicit output buffers
- explicit status and diagnostics outputs

Conceptual shape:

```c
stglm_status stglm_fit_class_lss(
    const double* X,
    const double* C,
    const int32_t* labels,
    const double* Y,
    stglm_dims dims,
    stglm_options opts,
    double* out_betas,
    stglm_diag* diag
);
```

ABI layout conventions should be explicit:

- `X` is `T x p` in standard Matlab/Fortran column-major layout
- `Y` is `T x V` in standard Matlab/Fortran column-major layout
- `C` is logically one column per `(trial, basis)` block, flattened so that each trial-basis block is one contiguous `T`-length column in the order `(trial i, basis b) -> column i * B + b`
- `out_betas` is logically `N x B x V`, flattened in Matlab column-major order so the fastest-varying index is trial, then basis, then voxel

The Rust core may internally reorder these layouts if that improves performance, but the C ABI must define one canonical external convention.

### Matlab MEX API

The first Matlab surface should be simple and stateless.

Recommended functions:

- `betas = stglm_fit(X, C, labels, Y, opts)`
- `[betas, diag] = stglm_fit(X, C, labels, Y, opts)`

Later:

- separate permutation-specific function rather than overloading the main fit path

The MEX wrapper should own Matlab-specific concerns such as:

- array-shape validation
- type checking
- label conversion
- options parsing
- output allocation
- conversion of Rust errors into `mexErrMsgIdAndTxt` style failures

Matlab should use an input layout for `C` that preserves the solver's canonical memory order without copy-heavy reshaping. The preferred wrapper contract is:

- `C : (T, B, N)`

not Matlab's more tempting but layout-mismatched `C : (T, N, B)`.

## Permutation Extension Path

Permutation support is explicitly deferred to a second public function rather than included in the first fit API.

Reasoning:

- the first shipped path should focus on efficient single-label fitting across many trials and voxels
- permutation batching has different control flow and output/storage tradeoffs
- keeping it separate avoids contaminating the simple v1 fit interface

Internally, permutation support should reuse the same setup/apply architecture by rebuilding only label-dependent workspace state and reusing the fixed problem description and numerical kernels.

## Numerical Error Policy

Input validation errors are hard failures. These include:

- shape mismatches
- invalid label ranges
- inconsistent dimensions
- non-finite values
- unsupported dtypes or layouts at the wrapper boundary

Numerical behavior should distinguish between:

- hard solver failures
- soft global diagnostics
- per-trial invalidity

### Hard Failures

Abort the call when:

- the decomposition cannot be computed
- required workspace allocations fail
- inputs cannot be normalized into a valid problem

### Soft Diagnostics

Return results but record warnings or diagnostics when:

- `A` is near rank-deficient
- conditioning is poor
- the backend had to use degraded numerical tolerance logic

### Per-Trial Invalidity

If the appended trial block system is ill-conditioned for a specific trial, v1 should default to:

- mark that trial invalid
- return `NaN` for that trial's coefficient vector
- record the validity flag in diagnostics

This strict default is compatible with later policies such as pseudoinverse or ridge-style fallback without locking them into the first release.

## Regularization Strategy

V1 should not expose public regularization controls. The code should nonetheless be shaped so that future ridge support can be added without breaking the external API or rewriting core abstractions.

Practical implications:

- solver options should already have a backend-policy shape that can expand later
- diagnostics should have room for reporting solver mode
- decomposition and small-system solve code should avoid assumptions that only exact OLS will ever exist

## Performance Strategy

The target workload is:

- moderate-to-large `T`
- `N` up to about `1000`
- small `B` in common cases
- large voxel count `V`

The dominant performance concerns are:

- batching trial-column solves
- avoiding per-trial heap work
- using BLAS/LAPACK-backed dense multiplies
- efficient chunked application over many voxels
- careful memory layout of `C`, projected trial blocks, and outputs

The design therefore assumes:

- external BLAS/LAPACK is acceptable for v1
- `f64` is the primary numeric path
- internal memory layout should be chosen for GEMM-friendly access patterns rather than wrapper convenience

## Build And Packaging Direction

For the first release:

- Rust core compiled as a library
- C ABI exported from Rust
- MEX compiled as a thin C or C++ bridge against that library

This is preferred over directly embedding Rust-specific wrapper logic into Matlab because it reduces coupling and makes the eventual Python wrapper easier to add.

## Testing Strategy

Testing should be layered.

### Core Numerical Tests

- direct OLS equivalence on small synthetic problems
- multi-basis correctness for `B > 1`
- scalar reduction check when `B = 1`
- class-collapse check when `K = 1`
- chunked vs non-chunked voxel equivalence
- degenerate appended trial block behavior
- difficult nuisance-design and conditioning scenarios

### Path Consistency Tests

- scalar fast path agrees with the general block path where applicable
- diagnostics are stable across equivalent execution modes

### Wrapper Tests

- MEX smoke tests for argument validation
- shape and dtype handling
- output layout checks
- propagation of Rust-side errors into Matlab

### Performance Checks

Not as strict pass/fail unit tests, but recurring benchmarks should cover:

- `B = 1` common case
- `B = 2` and `B = 3`
- larger `N`
- realistic voxel chunk sizes

## Initial Deliverables

The first implementation plan should target:

1. Rust crate layout for core and FFI layers
2. normalized input and dimension handling
3. pivoted QR decomposition backend abstraction
4. general block solver path
5. scalar `B = 1` specialization if profiling indicates clear benefit
6. stateless C ABI fit call
7. Matlab MEX wrapper for the fit call
8. synthetic numerical validation suite

Permutation-specific APIs, Python bindings, and regularization can then be built on the same foundation.

## Open Future Directions

These are intentionally out of scope for v1 but should remain enabled by the design:

- permutation-batch API with label updates
- SVD backend for robustness and AFNI comparison
- ridge regularization
- Python wrapper
- optional stateful handle-based APIs for repeated setup reuse

## Decision Summary

The approved direction is:

- Rust numerical core
- thin C ABI
- thin Matlab MEX wrapper
- stateless v1 public API
- multiple voxels per fit call
- multi-basis semantics as first-class behavior
- scalar `B = 1` fast path when justified
- pivoted QR as the initial backend
- SVD backend reserved for later
- no public regularization in v1
- permutation support as a separate later function
