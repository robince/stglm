# Class-Aware LSS for Trialwise Beta Estimation (v2: Multi-Basis per Trial)

## Purpose

Implement a **class-aware extension of AFNI 3dLSS** that estimates, for each trial \(i\), a **vector of basis-function coefficients** under a model that represents overlapping activity from **other trials by class** rather than collapsing them into a single pooled regressor.

This version generalizes the single-beta-per-trial formulation to support:

- canonical HRF + temporal derivative
- HRF + temporal + dispersion derivative
- FIR basis sets
- any other fixed per-trial basis-function block

The implementation should emphasize:

- efficient repeated application across many voxels,
- efficient repeated recomputation under **label permutations**,
- reuse of expensive linear algebra,
- a clear separation between setup, label update, and apply phases,
- efficient handling of a **small block of coefficients per trial**.

This spec is language-agnostic, but intended to map well onto a **C++/MEX backend** and/or **Python/Numba orchestration**.

---

## Model

Let:

- \(z \in \mathbb{R}^{T}\): one voxel time series after censoring
- \(X \in \mathbb{R}^{T \times p}\): nuisance/fixed regressors
- \(B\): number of basis functions per trial
- \(C_i \in \mathbb{R}^{T \times B}\): basis-function block for target trial \(i\)
- \(g(i) \in \{0,\dots,K-1\}\): class label for trial \(i\)
- \(S_h = \sum_{j: g(j)=h} C_j\): class-sum basis block for class \(h\), so \(S_h \in \mathbb{R}^{T \times B}\)

For target trial \(i\), the desired class-aware LSS model is:

\[
z
= X\beta
+ \sum_{h \neq g(i)} S_h \alpha_h
+ (S_{g(i)} - C_i)\alpha_{g(i)}
+ C_i \tau_i
\]

where:

- \(\alpha_h \in \mathbb{R}^{B}\): class-level basis coefficients for class \(h\)
- \(\tau_i \in \mathbb{R}^{B}\): **basis-coefficient vector attributable to trial \(i\)**

This can be rewritten as:

\[
z = X\beta + \sum_{h=0}^{K-1} S_h \alpha_h + C_i \delta_i
\]

with:

\[
\tau_i = \alpha_{g(i)} + \delta_i
\]

where \(\alpha_{g(i)}\) and \(\delta_i\) are both \(B\)-vectors, so the addition is elementwise.

This is the quantity that must be estimated.

---

## Desired output

For each trial \(i\), return the full basis-coefficient vector:

\[
\tau_i \in \mathbb{R}^{B}
\]

Examples:

- canonical HRF + temporal derivative:
  - \(B=2\)
  - output one 2-vector per trial
- canonical HRF + temporal + dispersion derivative:
  - \(B=3\)
- FIR basis:
  - \(B=L\)
  - output one \(L\)-vector per trial

No scalar summary is required in this spec. The full per-trial coefficient vector is the primary output.

---

## Key computational idea

Define the fixed base matrix:

\[
A = [X \;\; S_0 \;\; S_1 \;\; \dots \;\; S_{K-1}]
\]

where each \(S_h\) is a \(T \times B\) block.

Then:

- \(A \in \mathbb{R}^{T \times q}\)
- \(q = p + K B\)

For each target trial \(i\), augment by one extra block \(C_i\):

\[
M_i = [A \;\; C_i]
\]

Thus the per-trial problem differs only by **one appended block of \(B\) columns**, even though the model is class-aware. This is the block generalization of AFNI 3dLSS’s one-column bordering idea.

The goal is to precompute, for each trial \(i\), an estimator matrix \(W_i \in \mathbb{R}^{T \times B}\) such that:

\[
\tau_i = W_i^\top z
\]

for any voxel time series \(z\).

Equivalently, the \(b\)-th column of \(W_i\) is the estimator vector for the \(b\)-th basis coefficient of trial \(i\).

---

## Function family

### 1. `build_class_lss_workspace(...) -> workspace`

Construct all trial-independent and permutation-reusable quantities.

### 2. `update_labels(workspace, new_labels)`

Update the workspace in place for a new permutation of class labels.

### 3. `apply_class_lss(workspace, Y) -> betas`

Apply the precomputed estimators to many voxel time series.

### 4. `run_permutation_batch(workspace, Y, permuted_label_matrix, options)`

Repeatedly update labels and apply the estimator across many permutations.

---

## API specification

## `build_class_lss_workspace(X, C, labels, n_classes, basis_dim, options) -> workspace`

### Inputs

- `X : (T, p)`
  - Fixed nuisance design after censoring.

- `C : (T, N, B)` or equivalent block representation
  - `C[:, i, :]` is the \(T \times B\) basis block for trial `i`.

- `labels : (N,) int`
  - Class identity for each trial, values in `0..K-1`.

- `n_classes : int`
  - Number of classes \(K\).

- `basis_dim : int`
  - Number of basis functions per trial \(B\).

- `options`
  - `decomposition_method`
    - one of: `QR`, `pivoted_QR`, `SVD`, `chol_gram`
    - prefer `QR` or `pivoted_QR`
  - `rank_tol`
  - `store_trial_projected`
  - `store_full_estimators`
  - `dtype`
  - `threading_options`
  - `degenerate_policy`
    - e.g. `nan`, `fallback_base_only`
  - `regularization`
    - `none` or `ridge`
  - `ridge_lambda`

### Output

A `workspace` object/struct holding:

#### Static fields
- `T, N, p, K, B, q`
- `X`
- `C`

#### Label-dependent fields
- `labels`
- `class_counts`
- `S : (T, K, B)` or flattened `(T, K*B)`
- `A : (T, q)`

#### Factorization-dependent fields
- factorization of `A`
- numerical rank
- condition estimate

#### Precomputed apply-time fields
- `U_blocks`
  - rows/blocks of \(A^+\) corresponding to class-sum coefficients
  - shape conceptually `(K, B, T)` or equivalent flattened layout
- `Vtrial`
  - projected trial basis blocks \(V_i = Q C_i\)
  - shape `(N, T, B)` or equivalent
- `R`
  - trial-specific small coefficient matrices, one per trial
  - shape `(N, B, B)`
- `valid : (N,) bool`
- `target_class : (N,)`

#### Scratch buffers
- `XC : (q, N*B)` or blockwise equivalent
- temporary matrix multiplication buffers
- chunked output buffers

---

## Data layout conventions

A coding agent may choose any efficient internal representation, but the following conceptual layouts should be preserved.

### Trial basis blocks

Preferred conceptual representation:

- `C : (T, N, B)`

Alternative flattened representation:

- `Cflat : (T, N*B)`

with trial `i` occupying basis columns:

\[
[iB, iB+1, \dots, iB+B-1]
\]

### Class-sum blocks

Conceptual representation:

- `S : (T, K, B)`

Flattened:

- `Sflat : (T, K*B)`

with class `h` occupying basis columns:

\[
[hB, hB+1, \dots, hB+B-1]
\]

This flattened representation is recommended for direct BLAS-compatible operations.

---

## `update_labels(workspace, new_labels)`

### Purpose

Given a new label permutation, update all label-dependent quantities **in place** without reallocation where possible.

### Inputs

- `workspace`
- `new_labels : (N,) int`

### Required steps

1. overwrite labels
2. rebuild class-sum basis blocks `S`
3. rebuild base matrix `A = [X S]`
4. refactorize `A`
5. recompute selected class-block rows of \(A^+\)
6. recompute all trialwise projected blocks
7. recompute trialwise small solve matrices
8. recompute validity flags

### Important note

When labels change:

- `C` does **not** change
- `X` does **not** change
- class-sum blocks `S` **do** change
- therefore `A` changes
- therefore all estimator components depending on `A` must be recomputed

This means label permutation requires rerunning the estimator setup, but only over the relatively small base system.

---

## `apply_class_lss(workspace, Y, good_rows=None, out=None) -> betas`

### Inputs

- `workspace`
- `Y : (T, V)` or `(T_full, V)`
  - voxel data matrix
- `good_rows`
  - optional mapping from censored/full time series to retained rows
- `out`
  - optional preallocated output array

### Output

- `betas : (N, B, V)` or equivalent flattened `(N*B, V)`
  - trialwise basis-coefficient estimates \(\tau_i\)

### Required behavior

1. if needed, map `Y` to censored rows
2. compute class-block projections:
   \[
   Uproj = U Y
   \]
   producing one \(B\)-vector per class per voxel
3. compute trial projected-block projections:
   \[
   Vproj_i = V_i^\top Y
   \]
   producing one \(B\)-vector per trial per voxel
4. assemble per-trial outputs:
   \[
   \tau_i = \alpha_{g(i)} + \delta_i
   \]
   using the precomputed block coefficients
5. handle invalid trials according to configured policy

Should support:
- voxel chunking
- multithreading
- preallocated output

---

## `run_permutation_batch(workspace, Y, permuted_label_matrix, options)`

### Inputs

- `workspace`
- `Y : (T, V)`
- `permuted_label_matrix : (P, N)`
- `options`
  - chunk size
  - callback/stat function
  - whether to store all betas or only summaries

### Recommended behavior

For each permutation:

1. `update_labels(workspace, permuted_labels[p])`
2. `apply_class_lss(workspace, Y)`
3. either:
   - return/store betas, or
   - compute downstream statistic immediately via callback

### Strong recommendation

Support a callback such as:

```text
stat_fn(betas, perm_index)
```

so full `(P, N, B, V)` output need not be stored.

---

## Mathematical estimator

## Base quantities

Let:

- \(A^+\): pseudoinverse / least-squares left inverse of \(A\)
- \(Q = I - AA^+\): projector orthogonal to the column space of \(A\)

Do **not** form full \(Q\). Only apply it implicitly.

For each trial \(i\):

- \(g = g(i)\)
- \(U_g \in \mathbb{R}^{T \times B}\): the \(B\)-column estimator block extracted from the class-sum part of \(A^+\) for class \(g\)
- \(V_i = Q C_i \in \mathbb{R}^{T \times B}\)
- \(G_i = C_i^\top V_i = C_i^\top Q C_i \in \mathbb{R}^{B \times B}\)
- \(M_i = U_g^\top C_i \in \mathbb{R}^{B \times B}\)

Then define:

\[
W_i = U_g + V_i R_i
\]

where:

\[
R_i = G_i^{-1}(I - M_i)
\]

provided \(G_i\) is nonsingular or numerically well-conditioned.

Then:

\[
\tau_i = W_i^\top z
\]

for any voxel time series \(z\).

This is the block analogue of AFNI 3dLSS. In the single-basis case \(B=1\), it reduces to the scalar estimator form.

---

## Interpretation of the block estimator

For each trial \(i\):

- \(U_g\) contributes the class-level basis coefficients for the target trial’s class
- \(V_i R_i\) provides the target-trial correction needed to recover total trial-attributable basis coefficients
- the result is the full \(B\)-vector:
  \[
  \tau_i = \alpha_{g(i)} + \delta_i
  \]

This is the desired per-trial coefficient vector.

---

## Efficient computation strategy

### Step A: build class-sum basis blocks

Construct:

\[
S_h = \sum_{j: labels[j]=h} C_j
\]

Algorithm:
- zero `S`
- loop once over trials
- accumulate each `C[:, i, :]` into `S[:, labels[i], :]`

Cost:
- \(O(T N B)\)

This is cheap relative to voxel application.

---

### Step B: factorize the base matrix

Flatten class blocks and build:

\[
A = [X \;\; S_0 \;\; S_1 \;\; \dots \;\; S_{K-1}]
\]

Then factorize it.

Preferred methods:

- pivoted QR
- QR
- SVD if necessary
- Cholesky on \(A^\top A\) only if conditioning is acceptable

Expose abstractions that support:

- solve least-squares against multiple RHS:
  - `solve_A_ls(rhs)` returning \(A^+ rhs\)
- projection:
  - `project_out_A(rhs)` returning \(rhs - A(A^+ rhs)\)

Do **not** explicitly form full pseudoinverse unless practical.

---

### Step C: batch trialwise computations

After factorizing `A`, compute all trialwise quantities in batch.

#### Solve against all trial basis columns

Flatten all trial basis columns into:

- `Cflat : (T, N*B)`

Then compute:

\[
XC = A^+ Cflat
\]

with `XC : (q, N*B)`.

This contains, for every trial basis column, the least-squares coefficients against the base matrix.

#### Compute projected trial blocks

\[
Vflat = Cflat - A XC
\]

Then reshape `Vflat` back into trial blocks:

- `Vtrial : (T, N, B)` or equivalent

For each trial:

\[
V_i = Q C_i
\]

#### Compute trialwise small matrices

For each trial \(i\):

1. extract \(V_i\)
2. compute:
   \[
   G_i = C_i^\top V_i
   \]
3. extract class \(g = labels[i]\)
4. obtain:
   \[
   M_i = U_g^\top C_i
   \]
   or equivalently from the relevant class-block rows of `XC`
5. solve:
   \[
   R_i = G_i^{-1}(I - M_i)
   \]

Set validity flags based on conditioning of \(G_i\).

#### Compute class estimator blocks

Need only the rows/blocks of \(A^+\) corresponding to class-sum basis coefficients:

\[
U_g \in \mathbb{R}^{T \times B}, \quad g=0,\dots,K-1
\]

Store as:
- `U_blocks : (K, T, B)` or
- `Uflat : (K*B, T)`

If `T` is modest and memory is acceptable, form these explicitly.
Otherwise compute just these blocks via factorization-based solves.

---

## Apply-time fast formula

Rather than explicitly storing every full \(W_i\), store:

- `U_blocks`
- `Vtrial`
- `R`
- `labels`

Then for data matrix `Y : (T, V)`:

### Class projections

\[
Uproj_g = U_g^\top Y
\]

for each class \(g\), yielding:
- shape `(K, B, V)` or equivalent

### Trial projected-block projections

\[
P_i = V_i^\top Y
\]

for each trial \(i\), yielding:
- shape `(N, B, V)` or equivalent

### Assemble per-trial basis vectors

For each trial \(i\):

\[
\tau_i = Uproj_{g(i)} + R_i^\top P_i
\]

where:
- \(Uproj_{g(i)} \in \mathbb{R}^{B \times V}\)
- \(P_i \in \mathbb{R}^{B \times V}\)
- \(R_i^\top P_i \in \mathbb{R}^{B \times V}\)

This produces the full \(B\)-vector of coefficients for each trial and voxel.

Equivalently, if one prefers column-vector notation per voxel:

\[
\tau_i(v) = \alpha_{g(i)}(v) + R_i^\top p_i(v)
\]

where \(p_i(v) = V_i^\top z_v\).

---

## Memory/layout recommendations

### Preferred storage

- `Cflat`
  - contiguous in memory in a layout friendly for repeated solves / GEMM
- `Vtrial`
  - store in the orientation most efficient for computing \(V_i^\top Y\)
- `Y`
  - process in voxel chunks if necessary
- `R`
  - contiguous trial-major layout, shape `(N, B, B)`

### Chunking

For large `V`, process `Y` in blocks:

1. compute class projections for the voxel block
2. compute trial projected-block projections for the voxel block
3. assemble output block

This keeps peak memory bounded.

### Output layout

Recommended:
- internal flattened layout `(N*B, V_chunk)`
- optional reshape to `(N, B, V)` for user-facing output

---

## Numerical behavior

## Rank deficiency in `A`

If `A` is rank-deficient or nearly so:

- detect via decomposition tolerance
- allow:
  - SVD pseudoinverse
  - optional ridge regularization

Expose:
- `regularization = none | ridge`
- `ridge_lambda`

If ridge is used, document that the solution is no longer exact OLS/LSS.

---

## Ill-conditioning of trial block solve

If:

\[
G_i = C_i^\top Q C_i
\]

is singular or ill-conditioned, then the appended trial basis block is not sufficiently independent of the base space.

Policy should be configurable:

- `nan`
  - mark trial invalid and output NaN for all \(B\) coefficients
- `fallback_base_only`
  - use only class-block estimator contribution
- `pseudo_inverse`
  - solve \(R_i\) using pseudoinverse of \(G_i\)
- `ridge_block`
  - use \(G_i + \lambda I\)

Recommended default:
- invalid -> NaN

Track:
- trial validity flags
- condition numbers or stability diagnostics for \(G_i\)

---

## Permutation efficiency design

## What changes under permutation?

When labels are permuted:

- class-sum blocks `S` change
- `A = [X S]` changes
- factorization changes
- `U_blocks` change
- `Vtrial` changes
- `R` changes

What does **not** change:

- `X`
- `C`
- voxel data `Y`

So the implementation must optimize repeated recomputation of the small base system rather than attempting to hold label-dependent estimators fixed.

---

## Required efficiency characteristics

### 1. Reuse allocated buffers
Allocate once for:

- `S`
- `A`
- factorization work arrays
- `XC`
- `Vflat`
- `Uproj`
- trial projection buffers
- output chunks

Avoid repeated allocation inside permutation loops.

### 2. Rebuild class sums in \(O(TNB)\)
This should be a simple accumulation pass.

### 3. Refactorize only the small base matrix
Since `A` has `p + K B` columns, this is usually cheap relative to voxel operations.

### 4. Solve/project all trial basis columns in batch
Avoid looping over trials if possible.
Use matrix solves and matrix multiplications.

### 5. Apply to voxels via dense multiplies
This will likely dominate runtime for large voxel counts; optimize here with BLAS and threading.

---

## Pseudocode

### Workspace construction

```text
function build_class_lss_workspace(X, C, labels, K, B, options):
    T, p = shape(X)
    T2, N, B2 = shape(C)
    assert T == T2
    assert B == B2

    workspace.X = X
    workspace.C = C
    workspace.K = K
    workspace.B = B
    workspace.p = p
    workspace.T = T
    workspace.N = N

    update_labels(workspace, labels)
    return workspace
```

### Label update

```text
function update_labels(workspace, labels):
    X = workspace.X
    C = workspace.C            # shape (T, N, B)
    T, N, B = shape(C)
    p = workspace.p
    K = workspace.K

    workspace.labels = labels

    S = zeros(T, K, B)
    for i in 0..N-1:
        g = labels[i]
        S[:, g, :] += C[:, i, :]

    Sflat = flatten_class_blocks(S)          # shape (T, K*B)
    A = concat_columns(X, Sflat)             # shape (T, p + K*B)

    fact = factorize(A)

    # class estimator blocks from A^+
    Uflat = selected_rows_of_pseudoinverse(
        fact,
        rows = p .. p + K*B - 1
    )                                        # shape (K*B, T)

    # flatten all trial basis columns
    Cflat = flatten_trial_blocks(C)          # shape (T, N*B)

    XC = solve_least_squares(fact, Cflat)    # shape (p + K*B, N*B)
    Vflat = Cflat - A @ XC                   # shape (T, N*B)

    Vtrial = reshape_to_trial_blocks(Vflat)  # shape (T, N, B)

    R = zeros(N, B, B)
    valid = true(N)

    for i in 0..N-1:
        g = labels[i]

        Ci = C[:, i, :]                      # shape (T, B)
        Vi = Vtrial[:, i, :]                 # shape (T, B)

        Ug = class_block(Uflat, g, B)        # shape (T, B)

        Gi = transpose(Ci) @ Vi              # shape (B, B)
        Mi = transpose(Ug) @ Ci              # shape (B, B)

        if ill_conditioned(Gi):
            valid[i] = false
            R[i, :, :] = fallback_or_nan
        else:
            R[i, :, :] = solve(Gi, I - Mi)

    workspace.S = S
    workspace.A = A
    workspace.fact = fact
    workspace.Uflat = Uflat
    workspace.Vtrial = Vtrial
    workspace.R = R
    workspace.valid = valid
```

### Apply

```text
function apply_class_lss(workspace, Y):
    # Y shape (T, V)

    Uproj = workspace.Uflat @ Y              # shape (K*B, V)

    # Flatten Vtrial to (N*B, T) for batched multiplication
    Vflat_apply = flatten_V_for_apply(workspace.Vtrial)   # shape (N*B, T)
    Pflat = Vflat_apply @ Y                                 # shape (N*B, V)

    betas = zeros(N, B, V)

    for i in 0..N-1:
        g = workspace.labels[i]

        alpha_g = class_proj_block(Uproj, g, B)            # shape (B, V)
        Pi = trial_proj_block(Pflat, i, B)                 # shape (B, V)
        Ri = workspace.R[i, :, :]                          # shape (B, B)

        betas[i, :, :] = alpha_g + transpose(Ri) @ Pi

        if not workspace.valid[i]:
            betas[i, :, :] = NaN or fallback

    return betas
```

---

## Validation tests

### Test 1: direct OLS equivalence
For small synthetic data:

- explicitly construct the per-trial design matrix for each trial
- solve direct least squares
- compare the direct \(\tau_i\) vector to fast-estimator output

This must match to tight tolerance.

---

### Test 2: reduction to standard scalar case when `B = 1`
When there is one basis function per trial, the method should reduce to the single-beta-per-trial class-aware formulation.

---

### Test 3: reduction to standard pooled-all-trials case when `K = 1`
When there is only one class, the method should reduce to the non-class-split multi-basis LSS form.

---

### Test 4: permutation consistency
For multiple random relabelings:

- compare fast method against direct OLS reconstruction for each permutation

---

### Test 5: degenerate cases
Must handle:

- empty class
- singleton class
- ill-conditioned appended trial basis block
- rank-deficient nuisance design

---

### Test 6: chunking equivalence
Chunked and non-chunked voxel application must match.

---

## Notes for downstream implementation

1. **Do not form full \(Q\).**
   Always compute:
   \[
   Q C_i = C_i - A(A^+ C_i)
   \]

2. Prefer **batched linear algebra** over explicit loops over trials wherever possible.

3. The estimator is **label-dependent**, so under permutation the label update must be rerun.

4. The target quantity is:
   \[
   \tau_i = \alpha_{g(i)} + \delta_i
   \]
   as a full \(B\)-vector, not merely the appended-block coefficient vector.

5. If memory is tight:
   - keep factorization in high precision
   - optionally store projected trial blocks in reduced precision if validated

6. Design rows must already reflect censoring consistently.
   The setup assumes that `X`, `C`, and `Y` all refer to the same retained time rows.

7. Internal flattened storage is strongly recommended for:
   - `Sflat`
   - `Cflat`
   - `Uflat`
   - apply-time matrix multiplies

8. For small `B` (e.g. 2 or 3), the block solve per trial is cheap.
   For larger `B` (e.g. long FIR), conditioning may worsen and regularization options become more important.

---

## One-line summary

Implement a class-aware multi-basis extension of 3dLSS that uses a fixed base design \(A=[X\;S_0\;\dots\;S_{K-1}]\) with class-sum basis blocks, computes trial-specific estimator matrices for \(\tau_i=\alpha_{g(i)}+\delta_i\) via block bordering against the appended trial basis block \(C_i\), and supports fast in-place label updates so the full label-dependent estimator can be recomputed efficiently under permutation.
