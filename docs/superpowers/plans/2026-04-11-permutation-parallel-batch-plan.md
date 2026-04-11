# Permutation Parallel Batch Execution Plan

Status: Proposed

Owner: `stglm` permutation API workstream

## Goal

Add high-performance parallel execution over permutations for the prepared permutation APIs, with support for both:

- in-memory batch output
- on-disk `.npy` batch output

Primary requirements:

- preserve correctness exactly relative to the current serial implementation
- scale well on machines with many CPU cores
- avoid thread oversubscription from BLAS/OpenBLAS
- preserve deterministic output ordering by permutation index
- keep the Python and Matlab wrappers thin by doing the real parallel work in Rust

## Recommendation

Implement native Rust multithreading over permutation ranges as the first and primary parallel execution mode.

Do not make Python multiprocessing or Matlab process orchestration part of the first implementation.

Why:

- the prepared problem state already lives in Rust and is shared by both wrappers
- Python multiprocessing would duplicate large `X`, `C`, and `Y` state across processes
- Matlab process orchestration would duplicate the same numerical logic in a wrapper-specific way
- native Rust multithreading gives one correctness and performance story for Python and Matlab
- wrapper-level multiprocessing can be added later as a separate distribution layer if needed, without changing the core batch executor

## Current State

Today the prepared permutation batch path is fully serial:

- `PreparedPermutationProblem::fit_many(...)` loops over permutations in order
- `PreparedPermutationProblem::fit_many_to_npy(...)` uses the same serial loop
- each permutation rebuilds setup state and allocates its own temporary fit output
- the `.npy` sink uses `seek + write` and is explicitly single-writer
- Python releases the GIL during native execution, so wrapper-level Python threads are not the bottleneck

This is a good baseline for correctness, but it will not scale.

## High-Level Design

Split the work into three layers:

### 1. Worker-local compute path

Refactor the core fit path so one worker can repeatedly evaluate many permutations without allocating fresh large temporaries each time.

Add a worker-local scratch object, for example:

```rust
struct PermutationWorker {
    // reusable setup/apply scratch
}
```

Responsibilities:

- own reusable temporary matrices/vectors needed by setup and apply
- run one permutation fit into caller-provided output storage
- avoid cross-thread mutable sharing

Important nuance:

- `k` can vary across permutations, so not all scratch buffers have fixed shapes
- the worker scratch design should therefore allocate for the maximum shape seen so far and reuse prefixes/subslices where possible
- if a later permutation requires a larger `k` than the worker has seen before, that worker may grow its scratch once and then reuse the larger capacity afterward
- the goal is not literally zero allocations for every possible sequence of `k`, but amortized reuse with at most occasional monotonic growth per worker

This is the main performance prerequisite. Parallelizing the current allocation-heavy one-permutation path would leave a lot of speed on the table.

### 2. Parallel permutation-range executor

Add a native executor that partitions the permutation axis into contiguous ranges and assigns each range to one worker thread.

The key unit of work should be a contiguous permutation block, not one permutation at a time.

Why contiguous ranges:

- better scheduling amortization than one-task-per-permutation
- better cache locality for the in-memory output buffer
- sequential slab writes for the `.npy` sink
- lower file-system contention on the on-disk path

### 3. Sink-specific parallel write adapters

Support two output modes under the same executor:

- in-memory output
- `.npy` output

Both modes must expose disjoint per-range write ownership so workers never contend for the same output region.

The main-thread sink setup must also own cleanup for partial initialization:

- output files are created and sized only after full shape validation
- if file creation succeeds and a later setup step fails before workers complete, the sink must remove the partially created artifacts

## Core API Shape

Introduce a permutation-batch-specific options type rather than overloading `FitOptions`:

```rust
pub struct PermutationBatchOptions {
    pub num_threads: Option<usize>,
    pub block_size: Option<usize>,
    pub output: PermutationBatchMode,
}

pub enum PermutationBatchMode {
    Memory,
    Npy { path: PathBuf },
}
```

Recommended semantics:

- `num_threads = None` means auto-select from `std::thread::available_parallelism()`
- `num_threads = Some(1)` forces serial execution
- `block_size = None` means auto-tune from problem size and thread count
- `block_size = Some(value)` overrides the scheduler chunk size for benchmarking and tuning
- invalid values like `0` are rejected

Keep the existing convenience APIs:

- `fit_many(...)` delegates to `fit_many_with_options(..., Memory)`
- `fit_many_to_npy(...)` delegates to `fit_many_with_options(..., Npy { ... })`

## Threading Model

Use a native Rust thread pool, preferably `rayon`, for the first implementation.

Why `rayon`:

- dynamic work-stealing handles uneven permutation cost well
- easy parallel iteration over permutation ranges
- proven behavior on many-core machines
- small integration surface

Use a per-batch `rayon::ThreadPool`, not the global Rayon pool.

Why:

- `num_threads` is a public batch option and must be enforced exactly
- the global Rayon pool is process-global and may already be initialized elsewhere
- a per-batch pool avoids surprising interference from unrelated Rayon users in the same process

Recommended execution structure:

1. Validate shapes and batch options on the main thread.
2. Create the output sink and preallocate all output storage.
3. Partition `0..permutation_count` into contiguous ranges.
4. Run those ranges in parallel.
5. Each worker:
   - owns its own reusable `PermutationWorker`
   - iterates serially within its assigned range
   - writes only to its assigned output region
6. Finalize the sink after all workers finish.

Recommended integration pattern:

- build an explicit `Vec<PermutationRange>` on the main thread
- run `ranges.into_par_iter()` with `rayon`
- keep `rayon` responsible for scheduling whole ranges, not single permutations
- keep per-range inner loops serial

That gives both:

- contiguous range ownership for writes
- dynamic work-stealing across ranges when some ranges are more expensive than others

Important:

- do not parallelize within one permutation in the first version
- parallelize only over permutations
- keep output order fixed by permutation index

That yields deterministic layout while still exploiting inter-permutation parallelism.

## BLAS Thread Control

This is the main correctness and scaling hazard on many-core systems.

If we spawn `P` Rust worker threads while the linked BLAS backend also uses `B` threads inside each worker, the runtime can oversubscribe to `P * B` threads and scaling will collapse.

Recommended policy:

- when `num_threads > 1` for permutation batching, set the BLAS backend thread count to `1` for the duration of the batch
- restore the previous backend thread count afterward
- guard that with a process-global mutex so nested callers do not race the global BLAS thread setting

This should be implemented as a small RAII guard in Rust.

Notes:

- first version recommendation: serialize concurrent parallel permutation batches at the BLAS guard boundary
- this is simpler than a ref-counted guard and avoids restore-order bugs for process-global BLAS state
- if concurrent batch execution later becomes important, move to a ref-counted backend-thread guard explicitly rather than relying on implicit RAII ordering
- the first implementation should support the backends we actually ship against, with OpenBLAS as the primary case
- if other backends are later supported, add backend-specific guards rather than baking OpenBLAS assumptions into the public design
- Rayon work-stealing is compatible with this design because all work inside the per-batch pool runs while the batch owns the BLAS guard
- single-fit APIs can remain unchanged as public APIs, but they may still observe the process-global backend thread setting while a parallel batch is active

## In-Memory Output Design

The in-memory path should preallocate:

- one `Vec<f64>` for all betas
- one diagnostics buffer with one slot per permutation

Recommended ownership model:

- partition the beta buffer by permutation range
- partition diagnostics by permutation range
- each worker writes only to its own slices

Do not use a mutex around pushes into a shared `Vec`.

That would destroy scaling and introduce unnecessary contention.

Preferred implementation shape:

- use slice splitting / chunked mutable views
- write exact permutation positions directly

## On-Disk `.npy` Output Design

Keep the current file-format contract:

- beta file: C-order `float64`, shape `(m, v, b, n)`
- diagnostics file: C-order `float64`, shape `(m, 5)`

Do not switch to mmap in the first threading pass.

The current `seek + write` design is acceptable if we change the ownership model:

- create and size the output files once on the main thread
- each worker opens its own file handles for the beta file and diagnostics file
- each worker writes only to its assigned contiguous permutation range

Recommended commit pattern:

- create worker-visible temporary files such as `null_betas.npy.tmp` and `null_betas.status.npy.tmp`
- write all output into those temporary paths
- rename to the final paths only after all workers succeed and final flush completes

That reduces the risk of a partial `.npy` artifact being mistaken for a complete successful output.

Important detail:

- do not use `File::try_clone()` for worker writers
- open the file paths separately per worker so each worker has its own file offset state
- each worker still needs only two file descriptors for the batch sink, but this should be noted when choosing very high thread counts on systems with low `ulimit -n`
- a per-worker handle model is still preferred over a shared handle pool in the first version because it preserves lock-free range ownership and simpler correctness
- preserve worker-local reusable `NaN` slabs for failure filling rather than reallocating one per failed permutation

Auto thread selection for the `.npy` path may also clamp against a simple file-descriptor budget if that proves necessary on low-limit systems.

This keeps the future mmap swap small and internal:

- the batch executor remains range-based
- only the writer implementation changes later if mmap becomes desirable

## Worker-Local Scratch Refactor

This is the most important internal refactor for performance.

The current path allocates large temporaries per permutation:

- setup matrices
- correction blocks
- fit output vector

Refactor the core so workers can reuse storage across permutations.

Recommended direction:

### Setup

Refactor `build_workspace_for_problem(...)` into a form that can reuse caller-owned buffers.

Examples of reusable pieces:

- class-sum matrix
- concatenated design matrix
- projected trial matrix
- correction blocks
- validity mask
- label scratch

Variable-`k` handling must be explicit:

- buffers whose logical size depends on `k` should be capacity-managed, not recreated from scratch every permutation
- worker scratch should track the largest active-class footprint it has seen
- setup code should write into the active prefix and ignore the unused tail

### Apply

Refactor `apply_workspace(...)` into an `apply_workspace_into(...)` style function:

```rust
fn apply_workspace_into(
    workspace: &SetupWorkspace,
    y: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError>
```

That avoids allocating a fresh `Vec<f64>` per permutation when the caller already owns the destination slab.

If apply-stage refactoring reveals that apply needs mutable reusable scratch of its own, prefer:

```rust
fn apply_workspace_into(
    workspace: &SetupWorkspace,
    apply_scratch: &mut ApplyScratch,
    y: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    out_betas: &mut [f64],
    out_diag: &mut FitDiagnostics,
) -> Result<(), StglmError>
```

The important contract is:

- betas are written directly into caller-owned storage
- diagnostics land in a caller-owned slot
- mutability is carried by worker-local scratch, not by shared global state

### End Result

Each worker should be able to execute:

```text
labels -> setup scratch -> apply scratch -> write directly into final slab
```

with no per-permutation heap allocation on the hot path except where numerically unavoidable.

## Scheduling Strategy

Use contiguous permutation blocks with dynamic scheduling.

Recommended starting heuristic:

- split into more blocks than threads
- target a block size in the range of roughly `8` to `64` permutations
- clamp so very small jobs do not over-partition
- allow explicit override through `PermutationBatchOptions.block_size`

Recommended auto heuristic:

- start from a small multiple of `num_threads`, for example `4 * num_threads` total blocks
- estimate bytes per permutation as:

```text
beta_bytes_per_perm = 8 * n * b * v
diag_bytes_per_perm = 8 * 5
```

Use this concrete first-pass rule:

```text
target_blocks = max(4 * num_threads, 1)
base_block_size = ceil(permutation_count / target_blocks)

if beta_bytes_per_perm <= 256 * 1024:
    tuned_block_size = max(base_block_size, 64)
else if beta_bytes_per_perm <= 4 * 1024 * 1024:
    tuned_block_size = max(base_block_size, 16)
else:
    tuned_block_size = max(base_block_size, 4)

block_size = min(tuned_block_size, 64)
block_size = min(block_size, permutation_count)
block_size = max(block_size, 1)
```

Interpretation:

- small per-permutation outputs favor larger blocks because setup and scheduling overhead dominate
- medium outputs use a balanced default
- large outputs favor smaller blocks so one worker range does not become too cache- and I/O-heavy

This is intentionally simple and should be treated as the fixed v1 heuristic until benchmark data justifies changing it.

Why not one permutation per task:

- too much scheduler overhead
- too many file seeks on the `.npy` path
- weaker locality for diagnostics and beta output

Why not one giant static partition only:

- permutation cost can vary with `k`
- invalid permutations can short-circuit
- many-core machines benefit from work-stealing near the tail

## Public Wrapper API

### Python

Extend:

```python
perm.fit_many(
    labelings,
    output="memory" | "npy",
    path=None,
    num_threads=None,
    block_size=None,
)
```

Recommended behavior:

- `num_threads=None` means auto
- `num_threads=1` means serial
- reject `num_threads <= 0`
- `block_size=None` means auto
- reject `block_size <= 0` when provided

Do not add a Python multiprocessing path in this phase.

### Matlab

Extend `opts`:

```matlab
perm.fit_many(labelings, struct( ...
    'output', 'memory', ...
    'num_threads', [], ...
    'block_size', []))
```

and for `.npy`:

```matlab
perm.fit_many(labelings, struct( ...
    'output', 'npy', ...
    'path', 'null_betas.npy', ...
    'num_threads', 16, ...
    'block_size', 32))
```

This is an extension of the existing Matlab `fit_many(..., opts)` surface, not a separate new Matlab entry point.

### Rust FFI

Add a batch-options-aware entry point or extend the existing ones with a new options struct.

Avoid encoding thread controls only in wrapper layers.

## Multiprocessing Position

Do not implement wrapper-level multiprocessing in the first version.

Reasons:

- large immutable inputs would be copied or separately memory-mapped per process
- process startup and IPC would dominate small-to-medium jobs
- Python and Matlab would each need separate orchestration code
- the Rust core already has the right abstraction boundary for shared-memory parallelism

If process-based execution is needed later, it should be a separate outer orchestration layer for:

- multi-host distribution
- process isolation
- NUMA-aware experiments

That should not block the core multithreading work.

## Progress And Cancellation

Do not block the first threading implementation on public progress callbacks or cancellation APIs.

For v1:

- batch execution is fire-and-wait once launched
- internal cancellation is only for batch-abort conditions such as worker panic or sink failure

Later follow-up work can add:

- progress counters by completed permutation range
- cooperative cancellation tokens exposed to wrappers
- wrapper-specific UX for long-running jobs

## Correctness Requirements

Parallel output must match serial output exactly in layout and per-permutation indexing.

Required invariants:

- output slab `p` contains the result for labeling row `p`
- diagnostics row `p` corresponds to the same permutation
- failure semantics are unchanged:
  - whole-call preflight failures still fail immediately
  - per-permutation failures still fill that slab with `NaN` and write a failure diagnostics row
- result ordering is deterministic regardless of scheduling

## Error Propagation Semantics

There are three distinct error classes and they should be handled differently:

### 1. Whole-call preflight failures

Examples:

- invalid batch options
- invalid output path
- output file creation failure
- overflow in shape/size calculations

These fail the batch immediately before any worker is launched.

### 2. Per-permutation numerical / feasibility failures

Examples:

- relabel-specific setup infeasibility
- relabel-specific rank failure
- relabel-specific numerical failure

These do not abort the batch.

They should:

- fill that permutation slab with `NaN`
- write the failure diagnostics/status row
- continue processing other permutations

### 3. Worker-level unrecoverable failures

Examples:

- panic inside worker code
- sink write failure after workers have started
- internal invariant violation

These should abort the batch.

Recommended policy:

- signal shared cancellation to other workers as soon as an unrecoverable failure is observed
- stop launching additional range work
- let in-flight workers exit at the next convenient cancellation check
- return one batch-level error to the caller

For the `.npy` path:

- best-effort cleanup should remove partially written files on batch abort
- partial results should not be treated as successful output

## Test Plan

### Core correctness tests

Add tests that compare:

- serial vs parallel in-memory output
- serial vs parallel `.npy` output
- `num_threads = 1` vs `num_threads = 2`
- `num_threads = 1` vs auto
- uneven permutation counts vs thread counts
- failure-heavy batches vs clean batches

For the `.npy` path, verify:

- exact beta payload equality
- exact diagnostics payload equality
- cleanup on setup failure
- no missing or shifted slabs at range boundaries

### Stress tests

Add larger tests for:

- many permutations with small `v`
- fewer permutations with large `v`
- mixed valid and invalid permutations
- thread counts greater than permutation count

### Determinism tests

Run the same parallel batch multiple times and assert:

- identical diagnostics order
- identical beta payload bytes

## Benchmark Plan

Add permutation benchmarks that report:

- serial baseline
- parallel scaling by thread count
- in-memory vs `.npy`
- small, medium, and large `v`
- small and large permutation counts

Measure at least:

- wall-clock time
- speedup vs serial
- throughput in permutations/sec
- throughput in output bytes/sec for `.npy`

Benchmark thread counts such as:

- `1`
- `2`
- `4`
- `8`
- `16`
- `available_parallelism()`

The benchmark suite should explicitly detect oversubscription regressions.

For fair comparisons:

- report a pure serial baseline with the same BLAS thread setting used by the parallel batch path
- if useful, also report the current legacy serial path separately when it uses different backend threading behavior
- do not compare parallel Rust workers against a serial baseline that is silently using multi-threaded BLAS

## Memory Pressure

Worker-local scratch improves allocation behavior, but it also means peak scratch memory scales with worker count.

Approximate peak behavior:

- shared immutable prepared problem state is paid once
- plus the final output payload
- plus total scratch memory, roughly `num_threads * scratch_size_per_worker`
- plus any `.npy` writer-side buffers and file-system page cache effects

This matters most when:

- `t`, `n`, `b`, or `k` are large
- `num_threads` is high
- the in-memory output path is used for very large `m * v * b * n`

Recommended policy:

- cap the auto-selected thread count conservatively when worker scratch grows large
- expose manual `num_threads` override for users who want to trade memory for speed
- document that more threads are not always better when scratch dominates memory pressure

Recommended first-pass heuristic:

- estimate `scratch_size_per_worker` conservatively from the largest worker-local buffers
- compute `max_k` by scanning the supplied labelings once on the main thread before launching workers
- use that scan to bound variable-`k` scratch sizes; this extra pass is `O(m * n)` and acceptable relative to the batch itself
- estimate `shared_output_bytes` from the selected output mode:
  - memory mode: `8 * permutation_count * n * b * v + diagnostics_bytes`
  - `.npy` mode: writer buffers only, not the full dense beta tensor
- use a concrete v1 `memory_budget` default rather than platform-specific physical-memory queries:
  - `memory_budget = 4 GiB` by default
  - later versions can replace that with a system-memory-aware heuristic if needed
- choose:

```text
auto_threads = min(
    available_parallelism,
    max(
        1,
        floor(
            max(memory_budget - shared_output_bytes, 0)
            / max(scratch_size_per_worker, 1)
        )
    )
)
```

- use the fixed `4 GiB` default in v1 unless the caller overrides thread count explicitly
- if `shared_output_bytes >= memory_budget`, auto thread selection should fall back to `1` rather than pretending extra worker parallelism is safe
- and keep the heuristic intentionally conservative until benchmark data and real workloads justify something more aggressive

## Recommended Order Of Work

1. Add `PermutationBatchOptions` and thread-count validation.
2. Refactor the fit path to support `apply_workspace_into(...)`.
3. Introduce worker-local scratch and a serial `fit_many_with_options(...)` that writes directly into caller-owned slabs.
4. Add a range-based in-memory executor and validate serial/parallel equality.
5. Add BLAS thread guard and many-core benchmarks.
6. Extend the `.npy` sink so each worker can open its own writer handles for assigned ranges.
7. Add parallel `.npy` execution and equality tests.
8. Expose `num_threads` and `block_size` in Python and Matlab.
9. Add documentation and benchmark results.

## Decision Summary

The recommended implementation is:

- Rust multithreading first, not wrapper-level multiprocessing
- parallelize over contiguous permutation ranges
- add worker-local reusable scratch to avoid hot-path allocation churn
- support both in-memory and `.npy` outputs under the same executor
- keep `.npy` on `seek + write` for now, with separate file handles per worker
- clamp the active BLAS backend to one thread during parallel permutation batches
- expose one batch-level `num_threads` and `block_size` control through Rust, Python, and Matlab
