# Public Permutation API Design

## Summary

This note proposes a public permutation-facing API for both Python and Matlab that is consistent around two ideas:

- `relabel`: run the same fixed problem under a new trial-label assignment
- `reuse`: reuse fixed input normalization, fixed buffers, and prepared problem data across relabelings

The standard one-shot fit API should remain unchanged. Permutation support should ship as a separate public surface built around a prepared permutation object plus a convenience batch method.

## Why A Separate API

The current design already draws this line:

- `fit` is the simple one-shot user path
- permutation support is a later, separate function
- the Rust core keeps an internal setup/apply split specifically so repeated relabeling can be added later

That separation is still the right design. Relabeling changes the class-sum design and therefore changes the label-dependent setup state. It should not be hidden behind extra arguments on `fit`.

## Current Implemented State

### Rust core

Current public Rust surface:

- one public stateless function: `fit_class_lss(...)`

Current internal split:

- fixed problem normalization and trial-block flattening
- label-dependent workspace construction
- voxel apply over the workspace

This is enough structure to support a prepared permutation API, but the relevant types are still crate-private and not reusable from FFI or wrappers.

### Python

Current public Python surface:

- `stglm.fit(X, C, labels, Y, *, rank_tol=..., voxel_chunk_size=..., check_finite=True, copy="if_needed")`

Current Python shape contract:

- `X`: `(t, p)`
- `Y`: `(t, v)`
- scalar `C`: `(n, t)`
- multi-basis `C`: `(n, b, t)`
- `labels`: `(n,)`
- output `betas`: `(v, b, n)`

### Matlab

Current public Matlab surface:

- `stglm_fit(X, C, labels, Y, opts)`

Current Matlab shape contract:

- `X`: `(T, p)`
- `Y`: `(T, V)`
- scalar `C`: `(T, N)`
- multi-basis `C`: `(T, B, N)`
- `labels`: `N`-element `int32` vector
- output `betas`: `(N, B, V)`

### Threading and execution

Current threading state:

- the Rust core is single-threaded at the source level
- voxel work is chunked via `voxel_chunk_size`
- Python releases the GIL during the native fit call
- BLAS may still use its own internal threading, but the library does not expose thread control today

This means the permutation API should not yet expose a public `num_threads` knob.

## Terminology

### Reuse

`reuse` means reusing state that depends only on fixed inputs:

- normalized `X`
- normalized `C`
- normalized `Y`
- fixed dimension metadata
- fixed layout conversions
- fixed scratch allocation sized from the problem
- any fixed trial-block views or flattened trial-block buffers

`reuse` does not imply reusing the label-dependent factorization or class-sum workspace across different relabelings.

### Relabel

`relabel` means supplying a complete replacement label vector for the same trials:

- trial count stays fixed
- trial ordering stays fixed
- only the class assignment changes

The relabel operation rebuilds label-dependent setup state and then applies it to the same `Y`.

### Permutation

A permutation workflow is just repeated relabeling of a fixed problem:

- same `X`
- same `C`
- same `Y`
- many label vectors

This includes:

- full label permutations
- restricted or blocked shuffles prepared by the user
- sign-flip-derived relabelings if the labels are still represented as integer classes

The API should not encode a specific randomization scheme. It should accept relabelings prepared by the caller.

## Design Principles

- Keep one-shot `fit` unchanged.
- Add a separate permutation-oriented entry point.
- Keep Python and Matlab conceptually identical even when syntax differs.
- Preserve existing language-specific array conventions.
- Make relabel semantics explicit and full-vector based.
- Expose a prepared object for repeated calls, plus a batch convenience method.
- Do not promise factorization reuse across relabelings.
- Do not expose thread controls until the core actually has an internal threading policy to control.

## Recommended Public API

### Python

Recommended top-level constructor:

```python
perm = stglm.prepare_permutation_fit(
    X,
    C,
    Y,
    *,
    rank_tol=1e-10,
    voxel_chunk_size=256,
    check_finite=True,
    copy="if_needed",
)
```

Recommended prepared object methods:

```python
result = perm.fit(labels)
batch = perm.fit_many(labelings)
```

Recommended input and output shapes:

- `labels`: `(n,)`
- `labelings`: `(m, n)`
- `result.betas`: `(v, b, n)`
- `batch.betas`: `(m, v, b, n)`

Recommended Python types:

```python
@dataclass(frozen=True)
class PermutationBatchResult:
    betas: NDArray[np.float64]        # (m, v, b, n)
    diagnostics: Sequence[PermutationFitDiagnostics]
```

```python
@dataclass(frozen=True)
class PermutationFitDiagnostics:
    invalid_trial_count: int
    rank: int
    rcond_estimate: float
    class_count: int
    error: str | None
```

Recommended prepared object behavior:

- validates and normalizes `X`, `C`, and `Y` once
- stores the normalized buffers
- validates labels on each `fit(labels)` call
- validates `labelings.shape == (m, n)` on `fit_many(...)`
- returns the existing `FitResult` type for `fit(labels)`

Recommended Python examples:

```python
perm = stglm.prepare_permutation_fit(X, C, Y)

observed = perm.fit(labels)
null = perm.fit_many(labelings)
```

### Matlab

Recommended constructor:

```matlab
perm = stglm_prepare_permutation_fit(X, C, Y, opts);
```

Recommended prepared object methods:

```matlab
[betas, diag] = perm.fit(labels);
[betas_batch, diag_batch] = perm.fit_many(labelings);
delete(perm);
```

Recommended input and output shapes:

- `labels`: `N`-element `int32` vector
- `labelings`: `N x M` `int32`
- single-fit `betas`: `(N, B, V)`
- batch `betas_batch`: `(N, B, V, M)`

Recommended Matlab object semantics:

- `perm` is a handle object that owns a native prepared-permutation handle
- `delete(perm)` releases native resources explicitly
- object destruction should also clean up automatically if the user forgets

Recommended Matlab examples:

```matlab
perm = stglm_prepare_permutation_fit(X, C, Y, opts);

[betas_obs, diag_obs] = perm.fit(labels_obs);
[betas_null, diag_null] = perm.fit_many(labelings);

delete(perm);
```

## Why Object Plus Batch Helper

The prepared object is the honest model of what the library is doing:

- hold fixed problem state
- relabel many times
- return one fit at a time or many fits in a loop

The batch method is still useful because it:

- avoids repeated wrapper overhead
- keeps output stacking consistent
- gives one obvious user path for permutation testing

This is better than a single monolithic `permutation_fit(X, C, Y, labelings, ...)` function because that function hides the reuse boundary. It is also better than overloading `fit(...)` with optional batch labels because that blurs the one-shot API.

## Consistency Across Languages

The APIs should be consistent in concept, not forced into identical syntax.

Shared concepts:

- one-shot fit remains separate
- explicit preparation step for repeated relabels
- `fit(labels)` for one relabeling
- `fit_many(labelings)` for many relabelings
- same fixed-data versus relabel distinction
- same diagnostics meaning

Language-specific shape conventions should remain unchanged:

- Python keeps `betas` as `(v, b, n)`
- Matlab keeps `betas` as `(n, b, v)`

Batch results should simply prepend or append the permutation axis in the language-natural place:

- Python: `(m, v, b, n)`
- Matlab: `(n, b, v, m)`

## Result and Diagnostics Semantics

### Single fit

Single-fit permutation results should use the same semantics as the current `fit` result:

- same `betas` shape for the language
- same `dims`
- same `FitDiagnostics`
- same public result type as the current one-shot API

In practice:

- Python: `perm.fit(labels)` should return `FitResult`
- Matlab: `perm.fit(labels)` should return the same outputs and shapes as `stglm_fit(...)`

### Batch fit

Batch results should expose one diagnostics record per relabeling.

Recommended batch diagnostics representation:

- Python: sequence of `PermutationFitDiagnostics`
- Matlab: `1 x M` struct array with current diagnostic fields plus `class_count` and `status`

Batch results should not expose one shared `ProblemDims`, because `k` can vary across relabelings.
Instead:

- single-fit `perm.fit(labels)` returns the usual per-fit `dims`
- batch-fit `perm.fit_many(labelings)` reports per-relabeling `class_count`

This is preferable to reducing diagnostics across permutations because:

- invalid-trial counts may differ across relabelings
- poor-conditioning events may be permutation-specific
- downstream QC often needs per-permutation visibility

### Batch failure semantics

Batch failures should be split into two categories.

Whole-call failures:

- malformed `labelings` shape
- wrong dtype
- wrong trial count
- invalid prepared object state

These should fail the full `fit_many(...)` call immediately.

Per-relabeling failures:

- relabel-specific feasibility failures
- relabel-specific numerical failures

These should not abort the whole batch. Instead, the library should:

- fill that permutation's output with `NaN`
- record a per-permutation failure status in the batch diagnostics
- continue processing the remaining relabelings

This matches the spirit of the current solver behavior, which already treats some failures as local invalidity rather than whole-call failure.

## Batch Scaling and Memory

Full beta materialization for every relabeling does not scale to the largest permutation workloads.

That limitation matters much more for large fMRI problems than for many fUS workloads, because fMRI commonly combines:

- very large voxel counts
- many permutations
- many trials and basis functions

The proposed `fit_many(...)` API is still useful, but it should be positioned honestly:

- good for small-to-moderate permutation batches
- good for testing and prototyping
- often practical for fUS-sized problems
- not the final scalable solution for large fMRI permutation inference

For large jobs, users can still build higher-level procedures on top of the prepared object:

- loop over `fit(labels)` in Python or Matlab
- chunk over voxels outside the core
- reduce each relabeling to a smaller statistic before storing results

That is enough for workflows such as max-statistic permutation testing, but it is not sufficient for methods that need the full spatial pattern across voxels at once, such as TFCE-style procedures. Those workflows likely need a later streaming or native reducer design rather than simple outer-language looping alone.

### Threading and memory

Parallelizing over permutations can further increase memory use if each worker materializes large temporary workspaces or large unreduced outputs at the same time.

In rough terms:

- output memory still scales with the total batch result you choose to keep
- temporary working memory can scale with the number of concurrent workers

So explicit permutation threading does not automatically make the output representation worse, but it can raise peak memory usage because several permutations may be in flight at once. This is another reason to keep `fit_many(...)` simple at first and treat large-scale reduction-oriented workflows as a later design step.

## Relabel Validation Rules

Each relabeling must satisfy:

- length exactly `n`
- integer dtype
- non-negative labels
- labels fit in `int32` for Python and FFI

Allowed:

- label gaps such as `[0, 2, 2, 5]`
- different active class counts across relabelings

Not allowed within one prepared object:

- changing `n`
- changing trial order
- changing `X`, `C`, or `Y`

The prepared object should derive `k` per relabeling from `max(labels) + 1`, just as the current wrappers do for one-shot fits.

Preparation cannot validate relabel-specific rank or active-class feasibility conditions in advance, because those conditions depend on the particular label vector supplied to `fit(...)` or `fit_many(...)`.

So this is an expected behavior:

- `prepare_permutation_fit(...)` succeeds
- one relabeling later fails feasibility checks or produces a relabel-specific numerical failure

### Label gaps and active classes

Label gaps are allowed for consistency with the current one-shot API.

Important nuance:

- the current setup path compacts active classes before building the class-sum design
- so label gaps do not necessarily inflate the QR design width directly
- they can still enlarge some metadata or bookkeeping structures tied to `k`

## Mapping To Rust Core

The current internal split suggests the following public-core direction:

- `PreparedProblem`: fixed normalized problem state for one `X`, `C`, `Y`
- `RelabeledWorkspace`: label-dependent setup derived from a `PreparedProblem` plus `labels`
- `apply_relabeled_workspace(...)`: apply one relabeled workspace to the fixed `Y`

Recommended public Rust shape:

```rust
pub struct PreparedPermutationProblem { ... }

impl PreparedPermutationProblem {
    pub fn new(
        x: &ColMajorMatrix,
        c: &ColMajorTensor3,
        y: &ColMajorMatrix,
        opts: FitOptions,
    ) -> Result<Self, StglmError>;

    pub fn fit(&self, labels: &[i32]) -> Result<FitOutput, StglmError>;

    pub fn fit_many(&self, labelings: &[i32], m: usize) -> Result<PermutationBatchOutput, StglmError>;
}
```

Important semantic point:

- `PreparedPermutationProblem::fit(labels)` reuses fixed normalized problem state
- it still rebuilds label-dependent workspace state for each label vector

This matches the current algorithm more honestly than claiming setup reuse across labelings.

## Mapping To FFI

The current FFI is stateless, so Matlab cannot implement a true prepared object without a native handle API.

Recommended FFI additions:

- create prepared handle
- destroy prepared handle
- fit one label vector through the handle
- fit many label vectors through the handle

Conceptual ABI shape:

```c
typedef struct stglm_perm_handle stglm_perm_handle;

int32_t stglm_perm_prepare(
    const double* x,
    const double* c,
    const double* y,
    StglmDims dims,
    StglmOptions opts,
    stglm_perm_handle** out_handle
);

int32_t stglm_perm_fit(
    const stglm_perm_handle* handle,
    const int32_t* labels,
    double* out_betas,
    StglmDiag* out_diag
);

int32_t stglm_perm_fit_many(
    const stglm_perm_handle* handle,
    const int32_t* labelings,
    size_t permutation_count,
    double* out_betas,
    StglmDiag* out_diags
);

void stglm_perm_free(stglm_perm_handle* handle);
```

The handle must own only fixed problem state. It must not cache relabel-specific outputs in a way that makes repeated calls stateful from the user point of view.

## Threading Policy

The first prepared permutation API does not need to ship with public thread controls, because the current source implementation does not yet have explicit internal parallelism.

That said, the recommended future policy is clear:

- parallelize over permutations
- when explicit permutation parallelism is enabled, force BLAS to one thread per worker

This is the right execution model for permutation workloads because it avoids nested parallelism and oversubscription.

### Recommended future public shape

Python:

```python
batch = perm.fit_many(labelings, num_threads=8)
```

Matlab:

```matlab
[betas_batch, diag_batch] = perm.fit_many(labelings, struct('num_threads', 8));
```

Recommended semantics:

- `num_threads = 1`: serial permutation loop
- `num_threads > 1`: parallelize over permutations
- when `num_threads > 1`, restrict BLAS to `1` thread inside each worker

### Why this policy

Permutation loops are an outer level of embarrassingly parallel work.

If the library parallelizes over permutations while BLAS is also free to use many threads inside each worker, performance will usually degrade due to oversubscription:

- too many runnable threads
- worse cache locality
- higher scheduling overhead
- unstable throughput across machines and BLAS backends

So the intended model should be:

- one permutation per worker
- BLAS single-threaded inside each worker

### Caveat: BLAS thread control

This policy is straightforward in concept but awkward in implementation because BLAS thread controls are backend-specific and often process-global rather than cleanly scoped to one call.

That means the implementation must choose one of these approaches:

- manage BLAS thread limits explicitly and document any process-wide effects
- require the caller to set BLAS thread count to `1` externally before enabling permutation parallelism
- avoid exposing `num_threads` until the active BLAS/threading stack can be controlled safely

Because of that caveat, thread control should be treated as a second-stage execution feature after the prepared permutation API itself lands.

## Recommended Naming

### Python

- `stglm.prepare_permutation_fit(...)`
- `PreparedPermutationFit.fit(labels)`
- `PreparedPermutationFit.fit_many(labelings)`

### Matlab

- `stglm_prepare_permutation_fit(...)`
- `perm.fit(labels)`
- `perm.fit_many(labelings)`

These names make the preparation step explicit and keep the user mental model aligned across languages.

## Non-Goals

- No RNG or randomization-policy API in this layer.
- No built-in exchangeability-block logic in the first public permutation API.
- No public thread-count option yet.
- No attempt to unify Python and Matlab array shapes.
- No extension of the existing one-shot `fit` signature with permutation-only options.

## Recommended Implementation Staging

1. Promote a reusable fixed-problem type in `stglm-core`.
2. Add core tests that compare prepared-object relabel fits against repeated one-shot fits.
3. Add a batch output type and batch diagnostics shape in Rust.
4. Add a handle-based FFI for prepared permutation problems.
5. Add a Python prepared object first, since the Python wrapper already calls Rust directly and does not need FFI handle management.
6. Add the Matlab prepared object on top of the new FFI handle API.
7. After the prepared API is stable, add permutation-level threading with the policy: parallelize over permutations and pin BLAS to `1` thread inside each worker when `num_threads > 1`.

## Decision Summary

The recommended public design is:

- keep `fit` unchanged
- add a separate prepared permutation API
- make relabeling explicit through `fit(labels)` and `fit_many(labelings)`
- define `reuse` as reuse of fixed problem state, not reuse of label-dependent factorization
- preserve existing Python and Matlab shape conventions
- avoid public thread controls until the core actually supports a stable threading policy
