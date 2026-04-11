# Python Wrapper For Rust Core

Status: Reviewed decisions locked for v1

Owner: `stglm` Python wrapper workstream

This document is intentionally both a spec draft and an implementation plan. The goal is to keep API decisions, layout contracts, and execution steps in one place so we can iterate on the public Python surface before writing code.

## Goal

Add a Python wrapper for the existing Rust core with these constraints:

- the public API should feel natural to NumPy users
- axis order must be explicit and documented
- the Python-facing layout should follow NumPy conventions rather than Matlab/Fortran conventions
- the wrapper must normalize inputs into the Rust core's canonical layout before calling native code
- layout validation and error messages should fail early on the Python side, before bad buffers reach Rust

## Why This Needs Its Own Wrapper Design

The current native contracts were chosen around the Rust core and Matlab:

- `X`: `T x p`, column-major
- `Y`: `T x V`, column-major
- `C`: one contiguous `T`-length column per `(trial, basis)` block in trial-major order
- `out_betas`: logical `N x B x V`, flattened with `trial` fastest

That is appropriate for Rust and Matlab, but it is not the right public contract for Python. NumPy defaults to row-major (`C`-order) arrays, and Python users should not need to reason about Fortran-style flattening to call `stglm.fit(...)`.

The wrapper should therefore do two things:

1. expose a Pythonic axis contract
2. convert that contract into the Rust core's canonical memory layout internally

## Locked V1 Decisions

The following decisions are now fixed for the first Python wrapper implementation:

- use a memory-optimal Python input layout for the trial basis tensor
- use a memory-optimal Python output layout for fitted coefficients
- implement the native Python boundary with `PyO3`

Concretely:

- public `C` input shape: scalar `(n, t)`, multi-basis `(n, b, t)`
- public `betas` output shape: `(v, b, n)`
- Python wrapper path: `python/stglm` -> `crates/stglm-py` -> `stglm-core`

## Proposed Public API

### Top-Level Entry Point

Proposed public function:

```python
result = stglm.fit(
    X,
    C,
    labels,
    Y,
    *,
    rank_tol=1e-10,
    voxel_chunk_size=256,
    check_finite=True,
    copy="if_needed",
)
```

Proposed result object:

```python
result.betas
result.diagnostics
result.dims
```

### Return Type

Locked return type: a small Python `dataclass` or lightweight class `FitResult`.

Reasons:

- keeps the public API extensible without growing tuple outputs
- matches Python expectations better than Matlab-style optional second outputs
- lets us attach documented shape metadata and helper methods later if needed

Locked diagnostics object: lightweight Python dataclass mirroring the Rust diagnostics fields:

- `invalid_trial_count`
- `rank`
- `rcond_estimate`

Locked dims object: lightweight Python dataclass `ProblemDims` containing:

- `t`
- `p`
- `n`
- `b`
- `k`
- `v`

This should mirror the Rust-side dimension struct closely so debugging and test assertions stay simple across languages.

## Mental Model: `X` Versus `C`

The full regression problem is still an ordinary 2-D time-by-regressor model.

It is split into two pieces because only part of the design is naturally trial-structured:

- `X : (t, p)` contains nuisance or shared regressors that are not tied to individual trials
- `C` contains the trial-specific regressors

Examples that belong in `X`:

- intercepts
- linear or polynomial drift terms
- motion regressors
- physiological nuisance regressors
- any confound signal that is not "one block per trial"

Examples that belong in `C`:

- one HRF regressor per trial
- one HRF-plus-derivative block per trial
- one FIR block per trial

So the structured Python object `C` is not the whole design matrix. It is only the trialwise part of the design.

Equivalent views of the same trialwise block:

- structured Python view: `C.shape == (n, b, t)` for multi-basis inputs
- flat solver view: `C_flat.shape == (t, n * b)`

The mapping is:

```python
C_flat[:, i * b + j] = C[i, j, :]
```

where:

- `i` indexes trials
- `j` indexes basis functions inside a trial
- `:` spans time

This is why both trial and time axes exist:

- `time` is the sample axis of every regressor
- `trial` groups the regressors that belong to a single event
- `basis` allows each trial to have one or more regressors

## Python Axis Contract

### Inputs

- `X`: shape `(t, p)`
- `Y`: shape `(t, v)`
- `labels`: shape `(n,)`
- `C` for scalar fits: shape `(n, t)`
- `C` for multi-basis fits: shape `(n, b, t)`

Interpretation:

- axis `0` indexes trials in `C`
- axis `1` indexes basis functions in multi-basis `C`
- the last axis of `C` is time
- `X` and `Y` keep the usual "samples/time on axis 0" matrix convention

### Label Semantics

`labels[i]` is the class or condition assignment for trial `i`.

Semantically:

- trials with the same label belong to the same class
- the solver builds one class-sum basis block per unique label value
- for a target trial `i`, the model keeps its own trial block separate while representing other trials through these class-level sums

In v1, labels are integer-coded class IDs used directly by the solver. Gaps are allowed:

- labels `[0, 2, 2, 5]` are valid
- `k` is still derived as `labels.max() + 1`
- missing intermediate label values simply correspond to empty classes

### Why `(n, b, t)` For `C`

This is the most important shape choice.

Reasons to prefer `(n, b, t)` in Python:

- it is natural for NumPy users to keep the most rapidly varying axis last
- in default NumPy `C`-order, each `(trial, basis)` block becomes one contiguous `t`-length segment
- flattening a `C`-contiguous `(n, b, t)` array already matches the Rust core's required trial-major basis-block order
- it avoids exposing the Matlab-first `T x B x N` convention in Python

Concretely, for `C.shape == (n, b, t)` in standard NumPy `C`-order:

- `C[i, j, :]` is one contiguous time-series block
- `C.reshape(n * b, t)` groups blocks in `(trial, basis)` order
- the wrapper can pass those blocks into the Rust canonical layout without reinterpreting ambiguous axes

### Outputs

Locked public output shape:

- `betas`: shape `(v, b, n)`

Reasons:

- this matches the native flattened output order with trial contiguous in memory
- basis is the next-fastest varying dimension
- voxels are the slowest varying dimension
- the wrapper can expose the result with a reshape rather than a reshape-plus-transpose

Memory-order interpretation in NumPy `C`-order:

- `n` is contiguous
- `b` is next
- `v` is slowest

This is the preferred layout because wrapper efficiency is prioritized over semantic prettiness.

## Normalization Contract Between Python And Rust

The wrapper should accept normal Python/NumPy inputs and normalize them explicitly.

### Accepted Inputs

The Python API should accept:

- `numpy.ndarray`
- array-like values accepted by `np.asarray(...)`

The first implementation should not depend on pandas or xarray types directly. Those can work incidentally through `np.asarray`, but they should not be part of the documented surface yet.

### Dtypes

Normalize to:

- `X`, `C`, `Y`: `float64`
- `labels`: `int32`

The wrapper should reject:

- complex arrays
- object arrays
- non-integral label arrays
- negative labels

Locked v1 label policy:

- accept only integer-like labels
- normalize accepted labels to `int32`
- do not support arbitrary category-like Python labels in v1

Category normalization can be added later as a convenience layer, but it should not be part of the initial spec.

### Copy Policy

The public `copy` parameter controls whether the wrapper is allowed to materialize normalized buffers.

Locked valid values:

- `"if_needed"`: default; copy only when dtype or memory layout normalization is required
- `"always"`: always allocate normalized buffers owned by the wrapper
- `"never"`: do not copy; raise an error if any input is not already in the required dtype and layout

Required layouts for `copy="never"`:

- `X`: `float64`, 2-D, Fortran-contiguous
- `Y`: `float64`, 2-D, Fortran-contiguous
- `C` scalar: `float64`, 2-D, C-contiguous, shape `(n, t)`
- `C` block: `float64`, 3-D, C-contiguous, shape `(n, b, t)`
- `labels`: `int32`, 1-D, contiguous

For `copy="never"`, normalization failures should raise `StglmInputError` with a message identifying which array violated the required contract.

### Contiguity Policy

Proposed input normalization:

- `X`: `np.asfortranarray(X, dtype=np.float64)`
- `Y`: `np.asfortranarray(Y, dtype=np.float64)`
- `C` scalar: `np.ascontiguousarray(C, dtype=np.float64)` with shape `(n, t)`
- `C` block: `np.ascontiguousarray(C, dtype=np.float64)` with shape `(n, b, t)`
- `labels`: `np.ascontiguousarray(labels, dtype=np.int32)`

Reasoning:

- `X` and `Y` are passed to Rust as column-major matrices
- `C` is easiest to reason about in Python as a `C`-contiguous block tensor with time on the last axis
- labels should be a simple contiguous `int32` vector

### Option Validation

The Python API should validate option values before entering Rust.

Locked option rules:

- `rank_tol` must be a finite positive scalar
- `voxel_chunk_size` must be a positive integer-valued scalar

Normalization targets:

- `rank_tol -> float`
- `voxel_chunk_size -> int`

These map directly to Rust `FitOptions` fields:

- `FitOptions.rank_tol`
- `FitOptions.voxel_chunk_size`

### Shape Validation

Python-side validation should check before calling Rust:

- `X.ndim == 2`
- `Y.ndim == 2`
- `labels.ndim == 1`
- `C.ndim in {2, 3}`
- `X.shape[0] == Y.shape[0] == t`
- `C.shape[-1] == t`
- `C.shape[0] == labels.shape[0] == n`
- if `C.ndim == 3`, `b = C.shape[1]`
- if `C.ndim == 2`, `b = 1`
- `labels.min() >= 0`

The wrapper should derive:

- `t`, `p`, `n`, `b`, `v`
- `k = labels.max() + 1`

We should keep the current native behavior where label gaps are allowed.

### Finite Checks

Proposed v1 behavior:

- `check_finite=True` by default
- validate `X`, `C`, and `Y` with `np.isfinite(...).all()`
- skip finite scans when `check_finite=False`

This belongs in Python because the user explicitly asked for input semantics and documentation to be clear before data reaches Rust.

## Native Architecture

Add a dedicated Python extension crate:

- `crates/stglm-py`

and a small Python package:

- `python/stglm`

Recommended binding stack:

- `PyO3`
- `numpy` crate for typed NumPy array interop
- `maturin` for wheel and editable builds

### Why `PyO3` Instead Of `ctypes`/`cffi`

The Python wrapper should not call the C ABI in v1.

Reasons:

- cleaner packaging story for local editable installs and wheels
- better error translation into Python exceptions
- easier typed handling of NumPy buffers
- avoids an unnecessary extra ABI boundary between Python and the Rust core

### Rust Call Boundary

Locked boundary:

- Python user calls pure Python API
- pure Python API normalizes shapes, dtypes, and contiguity
- Python API calls a small PyO3 native function
- PyO3 layer translates normalized arrays into `stglm-core` inputs
- Rust core does the fit

`stglm-ffi` remains the right boundary for Matlab and other C-ABI consumers. The Python path can move inward and call `stglm-core` directly through `PyO3`.

Implementation note:

- the Python wrapper should still preserve the same canonical trial-major basis-block semantics already used by the FFI layer

### Concrete Array Handoff

The PyO3 layer should receive already-normalized NumPy buffers from the pure Python API.

Concrete mapping:

- `X` arrives as Fortran-contiguous `(t, p)` and maps directly to the Rust `T x p` column-major matrix convention
- `Y` arrives as Fortran-contiguous `(t, v)` and maps directly to the Rust `T x V` column-major matrix convention
- scalar `C` arrives as C-contiguous `(n, t)` and should be interpreted as `B = 1`, one contiguous `t`-length block per trial
- block `C` arrives as C-contiguous `(n, b, t)` and should be interpreted as trial-major basis blocks, where each `C[i, j, :]` is one contiguous `t`-length block

For multi-basis `C`, the PyO3 layer should flatten the normalized buffer in native row-major order and construct the Rust-side trial-major block representation from those contiguous `t`-length segments. This is equivalent to the Rust canonical flattened ordering:

```python
flat_block_index = i * b + j
```

with each flattened block representing one `T`-length column.

The implementation may either:

- pass raw normalized slices into a Rust constructor that understands trial-major blocks, or
- explicitly construct the existing Rust tensor representation from the flattened buffer

but it should not transpose or reorder the data on the fast path.

### GIL Policy

The PyO3 layer should release the Python GIL while running the Rust solve.

Expected boundary:

- validate and normalize while holding the GIL in Python space
- release the GIL for the actual `fit_class_lss` call and any Rust-side reshaping work that does not touch Python objects

## Proposed Package Layout

- `pyproject.toml`
  Python packaging and maturin build configuration.
- `crates/stglm-py/Cargo.toml`
  PyO3 extension crate definition.
- `crates/stglm-py/src/lib.rs`
  Native module entry point and Rust/Python error translation.
- `python/stglm/__init__.py`
  Public package exports.
- `python/stglm/_api.py`
  Public `fit(...)` function and input normalization helpers.
- `python/stglm/_types.py`
  `FitResult` and diagnostics dataclasses.
- `python/tests/test_api.py`
  Public API behavior tests.
- `python/tests/test_layout.py`
  Axis-order, copy-policy, and shape-validation tests.
- `python/tests/test_smoke.py`
  End-to-end correctness smoke tests against small fixtures.
- `README.md`
  Python installation and usage examples.
- `docs/superpowers/plans/2026-04-11-python-wrapper-rust-core.md`
  This living spec/plan.

## Detailed Implementation Plan

### Phase 1: Lock The Public Python Contract

Deliverable:

- this document updated with the reviewed v1 decisions

Tasks:

- encode the fixed public `C` shape in the plan and README
- encode the fixed public `betas` shape in the plan and README
- document the `X` versus `C` separation explicitly
- fix the native boundary on `PyO3 -> stglm-core`

Exit criteria:

- no ambiguity remains about axis names, shapes, dtypes, or native call boundary

### Phase 2: Add Python Packaging Skeleton

Deliverable:

- editable local install works

Tasks:

- add `pyproject.toml` with maturin backend
- add `crates/stglm-py`
- add `python/stglm/__init__.py`
- add a minimal import smoke test

Exit criteria:

- `pip install -e .` or `maturin develop` succeeds locally
- `python -c "import stglm"` succeeds

### Phase 3: Implement Python-Side Normalization And Validation

Deliverable:

- Python API rejects bad shapes and dtypes before entering Rust

Tasks:

- implement `fit(...)` in `python/stglm/_api.py`
- normalize arrays and options
- produce precise Python exceptions with axis-aware messages
- document copy behavior in docstrings
- enforce the locked `copy` semantics
- enforce integer-only label validation for v1

Exit criteria:

- layout and dtype tests pass without invoking the solver for obvious input failures

### Phase 4: Implement The Native Extension

Deliverable:

- Python can call the Rust core successfully

Tasks:

- accept normalized NumPy arrays in the PyO3 layer
- map Python options to `FitOptions`
- construct `ProblemDims`
- convert normalized arrays into the Rust core's expected layout
- call `fit_class_lss`
- reshape the output into `(v, b, n)` without an extra transpose
- translate Rust errors into Python exceptions
- release the GIL around the Rust solve

Rust-side option mapping in Phase 4:

- Python `rank_tol` -> Rust `FitOptions.rank_tol`
- Python `voxel_chunk_size` -> Rust `FitOptions.voxel_chunk_size`

Exit criteria:

- a small scalar case runs from Python end-to-end
- a multi-basis case runs from Python end-to-end

### Phase 5: Add Cross-Language Layout Tests

Deliverable:

- layout guarantees are executable, not just documented

Tasks:

- test scalar `C` shape `(n, t)`
- test block `C` shape `(n, b, t)`
- test that trial-major basis ordering is preserved
- test that `X` and `Y` with default NumPy `C`-order are accepted and normalized correctly
- test non-contiguous sliced inputs
- test dtype coercion and rejection behavior
- test label-gap handling

Exit criteria:

- failures clearly distinguish Python validation errors from Rust solver errors

### Phase 6: Add Public Documentation And Examples

Deliverable:

- a Python user can install and call the package without reading Rust code

Tasks:

- add README Python usage section
- add one scalar example
- add one multi-basis example
- explicitly document all array shapes with axis names
- document memory-order normalization and likely-copy cases

Exit criteria:

- README examples match tested behavior exactly

## Test Plan

Minimum test coverage for the first implementation:

- import smoke test
- scalar fit smoke test
- multi-basis fit smoke test
- public shape validation tests
- axis-order round-trip test for `C`
- non-finite input rejection test
- label validation test
- output shape test for `betas`
- diagnostics field exposure test
- `copy="if_needed"` behavior test
- `copy="always"` behavior test
- `copy="never"` acceptance and rejection tests

Specific layout assertions:

- multi-basis input `C` in shape `(n, b, t)` is accepted as the primary fast path
- output `betas` in shape `(v, b, n)` preserves contiguous trial coefficients

Recommended extra coverage:

- compare Python wrapper output to direct Rust fixture expectations on a tiny deterministic case
- test `check_finite=False`
- test contiguous and non-contiguous arrays separately

## Error-Handling Plan

Python should raise Python exceptions with wrapper-specific messages when possible.

Examples:

- bad `C` rank or axis order: `ValueError`
- non-integral labels: `TypeError` or `ValueError`
- unsupported dtype coercion: `TypeError`
- Rust-side solver validation failure after normalization: wrapper-defined exception or `ValueError`

Open design choice:

Locked exception hierarchy:

- `StglmError`: base package exception
- `StglmInputError(StglmError)`: Python-side validation and normalization failures
- `StglmSolverError(StglmError)`: Rust-side solver failures surfaced through PyO3

Translation policy:

- bad shapes, dtypes, contiguity, or invalid option values -> `StglmInputError`
- Rust validation or solver failures after native entry -> `StglmSolverError`

## Performance Notes

The public API should optimize for clarity first, but the wrapper should still avoid accidental extra copies.

Expected copy behavior:

- `X` and `Y` will usually require conversion to Fortran-contiguous buffers
- `C` can often avoid a costly reorder if the user provides `C`-contiguous `(n, b, t)` input
- result exposure should be a reshape into `(v, b, n)` with no output transpose on the fast path

We should document this explicitly so users understand which layouts are fastest.

## Review Items

Resolved decisions:

1. Public `C` shape is `(n, b, t)` for multi-basis and `(n, t)` for scalar.
2. Public `betas` shape is `(v, b, n)` for memory-efficient output exposure.
3. The Python wrapper will call `stglm-core` directly through `PyO3`.
4. `fit(...)` returns a `FitResult`.
5. V1 labels are integer-only and normalize to `int32`.
6. Python wrapper errors use the `StglmError` hierarchy.

Still-open implementation details:

1. Whether the public API should expose any convenience accessors beyond `FitResult.betas`, `FitResult.diagnostics`, and `FitResult.dims`.
2. Whether later versions should add category-like label normalization on the Python side.

## Current Recommendation Summary

The agreed v1 starting point is:

- public API: `stglm.fit(...)`
- result type: `FitResult`
- public `C` shape: `(n, b, t)` and `(n, t)` for scalar
- public `betas` shape: `(v, b, n)`
- binding stack: PyO3 + NumPy + maturin
- Python layer owns validation, dtype normalization, contiguity normalization, and axis documentation
- Rust core remains the numerical authority
