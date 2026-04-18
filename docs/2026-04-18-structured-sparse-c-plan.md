# Structured-Sparse `C` Plan

## Goal

Reduce reduced/prepared setup cost by avoiding dense `C'Y` work when `C` is highly sparse and structured.

The target is not generic sparse linear algebra. The target is the specific trial-regressor structure in this project:

- `C` is logically `T x (N*B)`
- each trial regressor has short temporal support relative to `T`
- support is usually contiguous or nearly contiguous
- current reduced/prepared paths still treat `C` as dense for `C'Y`

## Non-goals

- Do not redesign the whole solver around sparse matrices.
- Do not remove the existing dense BLAS path.
- Do not change MATLAB/Python public APIs in phase 1.
- Do not implement generic CSC/CSR sparse GEMM first.

## Proposed approach

Implement a second internal representation for `C` that captures each trial/basis column as a short supported segment:

- `start_row`
- `len`
- `values[len]`

Then add a specialized `C'Y` kernel that computes each trial row of `C'Y` by accumulating only over that supported time window.

Keep the current dense path and compare both on real workloads.

## Why this shape

This avoids the main risk of a naive sparse proposal:

- generic sparse loops can lose badly to dense BLAS
- arbitrary index chasing is cache-unfriendly

The structured segment representation keeps memory access simple:

- contiguous reads from `Y[start:end, voxel_chunk]`
- contiguous reads from per-trial waveform values
- contiguous writes into the output row for that trial

## Implementation phases

### Phase 1: Internal representation only

Add a new internal type in `stglm-core`, for example:

- `SegmentedTrialRegressorSet`
- or `StructuredSparseC`

Suggested contents:

- `t`, `n`, `b`
- per column/trial-basis block:
  - `start`
  - `len`
  - `values: Vec<f64>`

Initial builder:

- accept the current dense `ColMajorTensor3Ref`
- scan each trial/basis column once
- detect the active support span
- copy only the supported values into the segmented representation

Notes:

- this still pays a one-time scan/copy cost
- that is acceptable for an experiment
- no binding/API changes required

### Phase 2: Segmented `C'Y` kernel

Add a kernel for reduced/prepared cache construction only:

- dense path today: `problem.c_flat().transpose_gemm(&y)?`
- new path: `segmented_c.transpose_gemm_segmented(&y, voxel_chunk_size)?`

Algorithm sketch:

1. Allocate output `cty` with shape `(N*B) x V`.
2. Iterate over voxel chunks.
3. For each trial/basis column:
   - load its `start`, `len`, `values`
   - take `Y[start:start+len, voxel_chunk]`
   - accumulate dot products into `cty[col, voxel_chunk]`

Important:

- chunk over voxels, not over time
- keep inner loops over contiguous slices
- benchmark serial first, parallel second

### Phase 3: Dispatch policy

Do not make the segmented path universal immediately.

Add one of:

- an explicit option for benchmarking
- or a heuristic based on average support fraction

Example heuristic inputs:

- average nonzero span / `T`
- `N * B`
- `V`

Until proven, default conservatively.

### Phase 4: Optional reuse in other kernels

If phase 2 wins clearly, evaluate reuse for:

- class-sum construction `S = C * selector`
- other trialwise contractions that currently touch full dense `C`

Do not expand scope before `C'Y` is benchmarked.

### Phase 5: Binding/API work only if justified

Only after the internal prototype shows a real win:

- MATLAB: consider accepting sparse CSC `C`
- Python: consider accepting SciPy sparse or a custom compressed form

This would avoid the initial dense-to-segmented scan, but should not be first.

## Suggested code entry points

Likely files to touch:

- `crates/stglm-core/src/workspace.rs`
  - optional place to hang a segmented view/cache off the problem
- `crates/stglm-core/src/matrix.rs`
  - only if shared chunk helpers are useful
- `crates/stglm-core/src/fit.rs`
  - reduced one-shot cache construction
- `crates/stglm-core/src/permutation.rs`
  - prepared `cty` construction
- new file:
  - `crates/stglm-core/src/segmented_c.rs`

Suggested first API:

```rust
pub(crate) struct SegmentedTrialRegressorSet {
    // metadata + per-column segments
}

impl SegmentedTrialRegressorSet {
    pub(crate) fn from_dense(c: ColMajorTensor3Ref<'_>, zero_tol: f64) -> Result<Self, StglmError>;

    pub(crate) fn transpose_gemm_into(
        &self,
        y: ColMajorMatrixRef<'_>,
        voxel_chunk_size: usize,
        out: &mut ColMajorMatrix,
    ) -> Result<(), StglmError>;
}
```

## Benchmark plan

Measure separately:

1. Build segmented representation from dense `C`
2. Dense BLAS `C'Y`
3. Segmented `C'Y`
4. End-to-end reduced observed fit
5. End-to-end prepared permutation prepare

Report:

- wall time
- peak memory if possible
- numerical agreement vs dense path

Primary success criterion:

- segmented path wins on real datasets after including representation-build cost, or clearly wins once amortized in prepared workflows

## Validation requirements

- exact/near-exact beta agreement with current dense path
- permutation prepared outputs match existing implementation
- keep dense fallback available
- test both contiguous-support and non-contiguous-support edge cases
- test a low-sparsity case where dispatch should stay dense

## Decision rule

Proceed only if the segmented kernel shows a clear measured win on the real workload.

If it does not beat dense BLAS in practice, keep the dense path and drop the experiment.
