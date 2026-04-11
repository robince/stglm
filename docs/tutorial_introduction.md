# STGLM: A Tutorial Introduction

## The Problem Domain

In fMRI, you observe a time series at each voxel in the brain. An experiment presents discrete **trials** (e.g., showing a face, playing a tone), and you want to estimate the **brain response amplitude** for each individual trial. This is called **trialwise beta estimation**.

The standard approach is the **General Linear Model (GLM)**: you build a design matrix describing when each trial happened (convolved with a hemodynamic response function), regress the time series against it, and get one coefficient (beta) per trial.

The complication: trials overlap in time. The hemodynamic response takes ~15–20 seconds to rise and fall, but trials may be spaced only 2–4 seconds apart. So the signal at any time point is a mixture of responses from several trials.

## Why Not Just Use Ordinary Least Squares?

You could put every trial as its own column in one big design matrix and solve via OLS. The problem is that with many trials (e.g., 200+), this matrix becomes very wide and potentially ill-conditioned. The resulting beta estimates have high variance and are correlated with each other.

**LSS (Least Squares Separate)** — introduced by Mumford et al. and implemented in AFNI's `3dLSS` — takes a different approach: for each trial $i$, fit a model with just two regressors for the trials:

1. Trial $i$'s regressor (the one you care about)
2. The sum of all other trials' regressors (everything else)

This gives a separate 2-regressor model per trial. Each model is well-conditioned, and you get one beta per trial.

## What STGLM Adds: Class-Awareness

Standard LSS lumps all other trials into one "everything else" regressor. But in a typical experiment, trials belong to different **classes** (conditions) — faces vs. houses, congruent vs. incongruent, etc.

STGLM keeps these classes separate. For trial $i$ belonging to class $g(i)$, the model is:

$$
z = X\beta + \sum_{h \neq g(i)} S_h \alpha_h + (S_{g(i)} - C_i)\alpha_{g(i)} + C_i \tau_i
$$

Where:

- $z \in \mathbb{R}^{T}$: one voxel's time series
- $X \in \mathbb{R}^{T \times p}$: nuisance regressors (intercept, drift, motion, etc.)
- $C_i \in \mathbb{R}^{T \times B}$: trial $i$'s basis function block ($B$ basis functions)
- $S_h = \sum_{j:\, \text{label}[j]=h} C_j$: the sum of all trial regressors in class $h$
- $\tau_i \in \mathbb{R}^{B}$: **the output** — basis coefficients attributable to trial $i$

The class-sum regressors $S_h$ capture the average temporal pattern for each class without collapsing the class structure. This matters for downstream multivariate analysis (e.g., decoding), where preserving between-class variance structure is important.

## What STGLM Also Adds: Multi-Basis Support

Standard LSS gives one scalar beta per trial ($B=1$), assuming a canonical HRF shape. STGLM generalizes to $B$ **basis functions per trial**:

- $B=1$: canonical HRF (scalar case, equivalent to standard LSS)
- $B=2$: HRF + temporal derivative
- $B=3$: HRF + temporal + dispersion derivative
- $B=L$: FIR basis set ($L$ time bins)

The output $\tau_i$ is a $B$-vector per trial, not just a scalar.

---

## The Core Mathematical Trick

### The Key Insight: Block Bordering

Naively, you'd solve a separate linear system for every trial. But all these systems share most of their columns. The only thing that changes from trial to trial is which trial gets "singled out."

Define the **base matrix**:

$$
A = \begin{bmatrix} X & S_0 & S_1 & \cdots & S_{K-1} \end{bmatrix} \in \mathbb{R}^{T \times q}, \quad q = p + KB
$$

This is the same for every trial. For trial $i$, the full design is:

$$
M_i = \begin{bmatrix} A & C_i \end{bmatrix} \in \mathbb{R}^{T \times (q + B)}
$$

So $M_i$ differs from the base only by **one appended block of $B$ columns**. This is the "block bordering" structure that makes efficient computation possible.

### The Estimator Formula

Rather than solving $N$ separate $T \times (q+B)$ systems, we derive a closed-form estimator. The result for trial $i$ is:

$$
\tau_i = W_i^\top z
$$

where the estimator matrix $W_i$ decomposes as:

$$
W_i = U_g + V_i R_i
$$

Let me unpack each piece:

**$U_g$ (class estimator):** The rows of $A$'s pseudoinverse corresponding to class $g(i)$. This gives the class-level basis coefficients — what you'd estimate for class $g$ if you only had the base model. Think of it as "the average response pattern for this class."

**$V_i = QC_i$ (projected trial block):** Trial $i$'s basis block projected into the space orthogonal to $A$:

$$
V_i = QC_i = C_i - A(A^+ C_i)
$$

where $Q = I - AA^+$ is the projector onto the orthogonal complement of the column space of $A$. This is the part of $C_i$ that $A$ can't explain — the "residual information" unique to trial $i$. Note that $Q$ is never formed explicitly.

**$G_i = C_i^\top V_i$ (Gram matrix):** A $B \times B$ matrix measuring how much independent information trial $i$ contributes beyond $A$. If $G_i$ is singular, trial $i$ is entirely redundant with the base model.

**$M_i = U_g^\top C_i$:** A $B \times B$ matrix capturing how much the class estimator already accounts for trial $i$'s pattern.

**$R_i = G_i^{-1}(I - M_i)$:** The correction factor. It adjusts for the fact that the class estimator partially captures trial $i$.

So the final answer is:

$$
\tau_i = \underbrace{U_g^\top z}_{\text{class part } \alpha_{g(i)}} + \underbrace{R_i^\top V_i^\top z}_{\text{trial-specific correction } \delta_i}
$$

The class part $\alpha_{g(i)}$ gives the "average class response." The correction $\delta_i$ isolates what's unique to this trial. Together:

$$
\tau_i = \alpha_{g(i)} + \delta_i
$$

### Why This Works (Intuition)

Imagine the base model $A$ already explains most of the signal. $U_g$ extracts the class-level coefficients from the data. But the base model doesn't distinguish individual trials within a class — it only knows class sums.

$V_i$ captures the part of trial $i$'s regressor that the base model can't see. By projecting the data onto $V_i$, we find trial-specific signal that the class-level model misses. $R_i$ properly scales and adjusts this correction so the combined estimate equals exactly what you'd get from solving the full per-trial system directly.

---

## The Two-Phase Architecture

### Phase 1: Setup (expensive, done once per label assignment)

1. **Build class sums:**

$$S_h = \sum_{j:\, \text{label}[j]=h} C_j \quad \text{for each class } h \qquad O(TNB)$$

2. **Assemble base matrix:**

$$A = \begin{bmatrix} X & S_0 & S_1 & \cdots & S_{K-1} \end{bmatrix}$$

3. **Factorize $A$** via pivoted QR — $O(Tq^2)$, where $q = p + KB$

4. **Batch solve all trial blocks** (one LAPACK call):

$$XC = A^+ C_{\text{flat}} \quad \text{where } C_{\text{flat}} \in \mathbb{R}^{T \times NB}$$

5. **Compute projected blocks:**

$$V_{\text{flat}} = C_{\text{flat}} - A \cdot XC$$

6. **Extract class estimator rows** $U_g$ from $A^+$

7. **Per-trial small solves** — for each trial $i$, compute the $B \times B$ matrices:

$$G_i = C_i^\top V_i, \qquad M_i = U_g^\top C_i, \qquad R_i = G_i^{-1}(I - M_i)$$

For typical fMRI: $T \approx 500$, $N \approx 200$, $B \approx 2$, $K \approx 4$, $p \approx 10$. So $q \approx 18$, meaning $A$ is $500 \times 18$. The QR factorization is cheap. The batch solve against all $NB = 400$ trial columns is one LAPACK call.

### Phase 2: Apply (cheap, done for each voxel chunk)

Given data $Y \in \mathbb{R}^{T \times V}$:

1. **Class projections:**

$$U_{\text{proj}} = U_{\text{flat}}^\top Y \in \mathbb{R}^{KB \times V}$$

2. **Trial projections:**

$$P_{\text{flat}} = V_{\text{flat}}^\top Y \in \mathbb{R}^{NB \times V}$$

3. **Assembly** — for each trial $i$:

$$\tau_i = U_{\text{proj}}[g(i)] + R_i^\top P_i$$

This is all dense matrix multiplication — BLAS `dgemm` calls. For large $V$ (e.g., 100K voxels), this dominates runtime, so voxels are processed in chunks to bound memory.

The key efficiency point: **setup depends on labels but not on $Y$; apply depends on $Y$ but not on labels** (given a fixed setup). This separation is what makes permutation testing efficient.

---

## Permutation Testing

### Why Permutations?

To test whether class labels are associated with neural response patterns, you:

1. Compute a test statistic (e.g., classification accuracy) from the observed betas
2. Permute the class labels $M$ times
3. For each permutation, recompute betas and the test statistic
4. Compare the observed statistic to the null distribution

This requires running the full estimation $M$ times (e.g., $M = 5000$) with different label assignments.

### What Changes Under Permutation

When labels change:

- $S_h$ changes (different trials sum into different classes)
- $A$ changes (because $S$ is part of $A$)
- Everything downstream changes (QR, $U$, $V$, $R$)

What does **not** change:

- $X$ (nuisance regressors)
- $C$ (trial basis blocks — the timing of trials is fixed)
- $Y$ (the data)

### The PreparedPermutationProblem

STGLM pre-allocates $X$, $C$, and $Y$ once, then for each permutation:

1. Receives new labels
2. Runs setup (rebuild $S$, refactorize $A$, recompute $U$/$V$/$R$)
3. Runs apply across all voxels
4. Returns or writes betas

This avoids re-allocating large buffers on every permutation.

### Parallelization

Permutations are embarrassingly parallel. STGLM uses Rayon to distribute permutations across threads. Each thread gets its own workspace and processes a range of permutations independently.

One subtlety: when using multiple Rayon threads, each thread sets OpenBLAS to single-threaded mode (`OPENBLAS_NUM_THREADS=1`) to avoid oversubscription — you want parallelism at the permutation level, not within each BLAS call.

### NPY Output Mode

For large permutation batches, the full output ($M \times V \times B \times N$ float64) may not fit in RAM. STGLM supports streaming results directly to `.npy` files on disk. Python can then memory-map these files for downstream analysis without loading everything.

---

## The Pivoted QR Factorization

The factorization of $A$ is done with **column-pivoted QR** (LAPACK's `dgeqp3`). This decomposes:

$$
AP = QR
$$

where $P$ is a permutation matrix that reorders columns by decreasing norm. This has two advantages:

1. **Rank detection:** The diagonal of $R$ is monotonically decreasing (in absolute value). You can read off the numerical rank by finding where $|R_{ii}|$ drops below $\texttt{rank\_tol} \cdot |R_{11}|$.

2. **Robustness:** If $A$ is rank-deficient (e.g., collinear regressors), pivoted QR handles this gracefully by zeroing out the contribution of dependent columns.

The factorization provides two key operations:

- **solve_many(RHS):** Computes $A^+ \cdot \text{RHS}$ (least-squares solution)
- **project_many(RHS):** Computes $(I - AA^+) \cdot \text{RHS}$ (projection onto null space of $A^\top$)

The projector $Q = I - AA^+$ is never formed explicitly — it's computed as $\text{RHS} - A \cdot (A^+ \cdot \text{RHS})$.

---

## Validity and Degeneracy

A trial is marked **invalid** when $G_i = C_i^\top V_i$ is ill-conditioned. This means trial $i$'s basis block is nearly in the column space of $A$ — the base model already explains it, so there's no independent trial-specific information to extract.

This can happen when:

- Two trials overlap almost completely in time
- A trial's regressor is nearly a linear combination of class sums
- The design is poorly conditioned

Invalid trials get NaN betas. The count of invalid trials is reported in diagnostics.

---

## Dimensions Cheat Sheet

| Symbol | Meaning | Typical range |
|--------|---------|---------------|
| $T$ | time points | 200–1000 |
| $p$ | nuisance regressors | 5–30 |
| $N$ | trials | 50–500 |
| $B$ | basis functions per trial | 1–3 (HRF), 5–20 (FIR) |
| $K$ | classes | 2–10 |
| $V$ | voxels | 50K–200K |
| $q$ | base matrix columns $= p + KB$ | 10–50 |
| $M$ | permutations | 1000–10000 |
