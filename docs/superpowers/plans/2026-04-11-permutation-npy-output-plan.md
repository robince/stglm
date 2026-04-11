# Permutation `.npy` Output Implementation Plan

Status: Proposed

Owner: `stglm` permutation API workstream

## Goal

Add prepared permutation-fitting APIs for Python and Matlab, with an optional `.npy`-backed batch output mode for large runs that should not materialize the full permutation result in RAM.

The first version should support:

- repeated relabel fits over fixed `X`, `C`, and `Y`
- in-memory batch output for small-to-moderate workloads
- `.npy` on-disk batch output for large workloads
- Python and Matlab tooling to memory-map the `.npy` result and iterate or reduce over permutations without loading the whole batch

## Why `.npy`

We only need a dense array artifact with:

- dtype
- shape
- contiguous raw payload
- small standard header

That makes `.npy` a better fit than Zarr for the first disk-backed implementation:

- much simpler file format
- no chunk/codecs/container complexity
- still memory-mappable
- standard header rather than a bespoke one
- easy Python loading
- workable Matlab memory-mapping with a thin header parser

This is intentionally not a general storage layer. It is a dense permutation-result sink.

## Scope

### In scope

- prepared permutation object in Rust
- one relabel fit and many relabel fits over that prepared object
- optional batch output to `.npy`
- Python API for in-memory and `.npy` output modes
- Matlab API for in-memory and `.npy` output modes
- Matlab helper for parsing and memory-mapping `.npy`
- Python helper for memory-mapping `.npy`
- per-permutation status/diagnostics sidecar

### Out of scope

- Zarr support
- reducer/callback APIs
- TFCE-specific logic
- cluster correction logic
- explicit thread-count control in the first implementation
- cloud/object-store storage

## High-Level Design

Split the implementation into three layers:

### 1. `stglm-core`

Add a prepared permutation problem API that owns fixed normalized inputs and exposes:

- `fit(labels)`
- `fit_many(labelings, sink)`

This layer remains responsible for numerics and permutation orchestration, but not for wrapper-specific APIs.

### 2. Shared Rust batch sink layer

Add a small shared output layer responsible for:

- in-memory batch accumulation
- `.npy` file creation
- writing permutation slabs into the `.npy` payload
- writing a sidecar status/diagnostics file

This should not live in the pure numerical kernel module itself, but should be shared by Python and Matlab through Rust.

### 3. Language wrappers

Python and Matlab should both expose:

- prepared object construction
- one-fit relabel call
- batch relabel call
- helper tooling for memory mapping on-disk `.npy` outputs

## Public API

### Python

Recommended API:

```python
perm = stglm.prepare_permutation_fit(
    X,
    C,
    Y,
    rank_tol=1e-10,
    voxel_chunk_size=256,
    check_finite=True,
    copy="if_needed",
)

result = perm.fit(labels)

batch = perm.fit_many(labelings)

batch = perm.fit_many(
    labelings,
    output="npy",
    path="null_betas.npy",
)
```

Recommended return behavior:

- `perm.fit(labels)` returns the existing `FitResult`
- `perm.fit_many(labelings)` in memory returns `PermutationBatchResult`
- `perm.fit_many(..., output="npy", path=...)` returns a lightweight descriptor object instead of the whole dense batch in memory

Recommended descriptor type:

```python
@dataclass(frozen=True)
class PermutationNpyResult:
    path: str
    diagnostics_path: str
    shape: tuple[int, ...]
    dtype: str
    fortran_order: bool
    dims: ProblemDims
```

Recommended Python helper:

```python
arr = stglm.open_permutation_npy("null_betas.npy", mmap_mode="r")
diag = stglm.load_permutation_diagnostics("null_betas.status.npy")
```

### Matlab

Recommended API:

```matlab
perm = stglm_prepare_permutation_fit(X, C, Y, opts);

[betas, diag] = perm.fit(labels);

[betas_batch, diag_batch] = perm.fit_many(labelings);

desc = perm.fit_many(labelings, struct( ...
    'output', 'npy', ...
    'path', 'null_betas.npy'));
```

Recommended descriptor fields:

- `path`
- `diagnostics_path`
- `shape`
- `dtype`
- `fortran_order`

Recommended Matlab helpers:

```matlab
[data, info] = stglm_npy_mmap('null_betas.npy');
diag = stglm_load_permutation_diagnostics('null_betas.status.npy');
```

## On-Disk Artifact Design

### Main beta array

Use a single `.npy` file for the dense batch output.

The payload should match the raw Rust batch layout exactly.

That means:

- no extra transpose before writing
- no wrapper-specific layout conversion before writing
- Python and Matlab loaders reinterpret the stored layout appropriately

The exact stored shape should therefore be defined from the Rust batch buffer layout, not from a language-specific public shape preference.

### Diagnostics and status sidecar

Do not try to pack diagnostics into the main `.npy` beta array.

Write a second small artifact containing one record per permutation:

- success/failure status
- invalid-trial count
- rank
- rcond estimate

For the first version, use a second `.npy` file rather than JSON:

- `null_betas.npy`
- `null_betas.status.npy`

This keeps the sidecar simple, typed, and easy to load from both Python and Matlab.

Recommended sidecar layout:

- a 2-D numeric array with shape `(m, 4)` or `(4, m)` depending on the chosen raw layout
- a fixed documented column/row convention

Recommended fields:

1. status code
2. invalid_trial_count
3. rank
4. rcond_estimate

Status code semantics:

- `0`: success
- `1`: relabel-specific feasibility failure
- `2`: relabel-specific numerical failure

The main beta slab for failed permutations should be filled with `NaN`.

## `.npy` Format Policy

### Version

Use `.npy` v1.0 unless the header size forces v2.0.

In practice, v1.0 should be sufficient for these dense arrays.

### Dtype

Use `float64` for beta output in the main array.

Use `float64` or `int64`/`uint64` in the status file according to the simplest stable scheme. If mixed fields are awkward in `.npy`, prefer a single `float64` status matrix with documented integer-valued columns for status, invalid-trial count, and rank.

### Order

Write the main array using the raw Rust batch layout.

The implementation must document:

- the stored `.npy` shape
- the `fortran_order` flag
- how Python and Matlab map that stored shape back to user-facing views

The current assumption is:

- preserve the raw Rust order, even if that is not the most direct layout for either wrapper

That keeps writing simple and avoids unnecessary transposes.

## Memory-Mapping Tooling

### Python

Python helper requirements:

- open `.npy` with memory mapping
- return an array-like object without loading the whole file
- expose the stored shape directly
- provide a thin helper to iterate over permutation slabs

Recommended implementation:

- `numpy.load(path, mmap_mode="r")`
- wrapper helper that yields one permutation view at a time if useful

### Matlab

Matlab helper requirements:

- parse `.npy` header
- compute payload offset
- map the payload with `memmapfile`
- expose the stored raw shape
- document the reshape/permutation rule needed to recover language-facing axis order

Important caveat:

- if the stored `.npy` uses C-order, a fully lazy Matlab view with original axis order is awkward
- in that case the helper should expose the raw mapped layout and a documented index convention, rather than silently forcing a full `permute` read

That means the Matlab helper should prioritize:

- true memory mapping
- explicit raw-layout access

over pretending to provide a fully lazily permuted Matlab-native array when that is not actually possible.

## Failure Semantics

### Single fit

`perm.fit(labels)` should behave like the one-shot fit:

- malformed labels => hard failure
- per-trial invalidity => `NaN` within the fit plus diagnostics

### Batch fit

Whole-call failures:

- malformed `labelings`
- wrong dtype
- wrong trial count
- disk write setup failure
- unable to create output files

These should fail the whole call immediately.

Per-relabeling failures:

- relabel-specific feasibility failure
- relabel-specific numerical failure

These should:

- fill that permutation slab with `NaN`
- write the per-permutation status/diagnostics row
- continue with the remaining permutations

## Large-Data Positioning

Document the intended usage clearly:

- in-memory batch output is for small-to-moderate problems
- `.npy` output is the large-data path
- users can reduce over the mapped array incrementally in Python or Matlab

This is especially useful for:

- fUS workloads where full beta caching may still be practical
- fMRI workflows that need full-pattern access but cannot hold the full permutation tensor in RAM

It is still not a full solution to every large-scale inference problem:

- full-pattern methods like TFCE may still create large I/O workloads
- large permutation counts still produce large files

But it avoids the immediate RAM blow-up of dense in-memory stacking.

## Rust Implementation Tasks

### Task 1: Add prepared permutation problem type

Add a public core type, for example:

```rust
pub struct PreparedPermutationProblem { ... }
```

Responsibilities:

- own fixed normalized `X`, `C`, and `Y`
- reuse fixed validation and normalization
- expose `fit(labels)`
- expose internal batch iteration hooks for `fit_many(...)`

### Task 2: Refactor setup boundary

Refactor the current one-pass setup path so fixed problem preparation is separated from relabel-dependent setup.

The implementation should make it explicit that:

- preparation succeeds without labels
- relabel-specific feasibility checks happen later

### Task 3: Add batch sink abstraction

Add an internal sink trait or equivalent abstraction supporting:

- write one permutation result into memory
- write one permutation result into `.npy`
- write one diagnostics/status record

Keep the sink abstraction narrow and dense-array-focused.

### Task 4: Add `.npy` writer

Implement a minimal `.npy` writer in Rust with no heavy dependencies unless a small focused crate is clearly better.

Requirements:

- create header
- preallocate file
- support writing the contiguous payload
- support writing permutation slabs at known offsets

The supplied example writer is a reasonable starting point, but the actual implementation should support incremental slab writes rather than only one-shot whole-array writes.

### Task 5: Add sidecar status writer

Write one sidecar `.npy` diagnostics/status array alongside the beta file.

### Task 6: Add batch tests

Core tests should cover:

- prepared single-fit matches one-shot fit
- prepared repeated fits match repeated one-shot fits
- in-memory and `.npy` batch outputs agree
- failed relabelings produce `NaN` slabs plus failure status rows

## Python Tasks

### Task 1: Add prepared permutation object

Expose:

- `stglm.prepare_permutation_fit(...)`
- `perm.fit(labels)`
- `perm.fit_many(labelings, output="memory" | "npy", path=...)`

### Task 2: Add `.npy` descriptor and helpers

Expose:

- `open_permutation_npy(path, mmap_mode="r")`
- `load_permutation_diagnostics(path)`

### Task 3: Add Python docs and tests

Tests should cover:

- in-memory batch output
- `.npy` output descriptor
- memory-mapped loading
- reduction over permutations without full materialization

## Matlab Tasks

### Task 1: Add prepared permutation handle object

Expose:

- `stglm_prepare_permutation_fit(...)`
- `perm.fit(labels)`
- `perm.fit_many(labelings, opts)`

### Task 2: Add `.npy` mmap helper

Add a Matlab helper based on the supplied sketch, but tuned for the exact stored Rust layout and documented lazy-access constraints.

Recommended public helper:

- `stglm_npy_mmap(filename, mode)`

### Task 3: Add diagnostics/status loader

Expose:

- `stglm_load_permutation_diagnostics(filename)`

### Task 4: Add Matlab docs and tests

Tests should cover:

- `.npy` header parsing
- raw memmap access
- agreement between in-memory and `.npy` batch outputs
- large-file access without loading the full result

## Threading Follow-Up

Do not block this `.npy` output work on public thread controls.

Later, when permutation threading is added:

- parallelize over permutations
- if `num_threads > 1`, restrict BLAS to one thread per worker
- ensure slab writes into the `.npy` output are race-free by giving each worker a non-overlapping permutation range

## Recommended Order Of Work

1. Refactor the core into prepared fixed-state plus relabel-dependent setup.
2. Add prepared-object single-fit tests.
3. Add in-memory `fit_many(...)`.
4. Add sink abstraction.
5. Add `.npy` writer and sidecar status writer.
6. Add Python prepared-object API.
7. Add Python `.npy` mmap helpers.
8. Add Matlab prepared-object API.
9. Add Matlab `.npy` mmap helpers.
10. Add large-data examples and reduction examples in both languages.

## Decision Summary

The recommended plan is:

- implement prepared permutation fitting first
- add `.npy` as the first disk-backed large-data output mode
- preserve raw Rust batch layout on disk
- provide thin Python and Matlab mmap tooling rather than forcing language-specific rewrites of the stored array
- keep diagnostics/status in a separate small sidecar array
