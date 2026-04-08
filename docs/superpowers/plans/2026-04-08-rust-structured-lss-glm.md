# Rust Structured LSS GLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Rust core, C ABI, and Matlab MEX wrapper for class-aware structured single-trial LSS GLM fitting over many voxels, with multi-basis support and a scalar fast path.

**Architecture:** Create a Cargo workspace with `stglm-core` for the solver and `stglm-ffi` for the C ABI, then add a thin `matlab/` MEX bridge that forwards column-major `double` buffers into the ABI. The solver should expose one stateless fit path for v1, but keep internal immutable-problem and label-dependent setup boundaries so permutation-specific APIs and future SVD or ridge backends can be added without reshaping the public interface.

**Tech Stack:** Rust 2021, LAPACK/BLAS through C ABI bindings, `thiserror`, `approx`, `nalgebra` for tiny direct-OLS test helpers, C/C++ MEX, Matlab R2024b test runner

---

## File Structure

Create this file layout before filling in behavior:

- `Cargo.toml`
  Workspace root for Rust crates.
- `rust-toolchain.toml`
  Pins the Rust toolchain used by all crates and CI.
- `crates/stglm-core/Cargo.toml`
  Solver crate dependencies and benchmark targets.
- `crates/stglm-core/src/lib.rs`
  Public Rust API exports for the solver crate.
- `crates/stglm-core/src/error.rs`
  Shared solver error types.
- `crates/stglm-core/src/types.rs`
  Dimension, option, diagnostics, and output structs.
- `crates/stglm-core/src/matrix.rs`
  Column-major matrix and tensor wrappers used internally.
- `crates/stglm-core/src/input.rs`
  Input normalization and validation.
- `crates/stglm-core/src/workspace.rs`
  Immutable problem data and label-dependent setup state.
- `crates/stglm-core/src/linalg/mod.rs`
  Decomposition trait and backend selection.
- `crates/stglm-core/src/linalg/pivoted_qr.rs`
  LAPACK-backed pivoted QR implementation.
- `crates/stglm-core/src/setup.rs`
  Label-dependent setup workspace construction.
- `crates/stglm-core/src/apply.rs`
  Chunked apply path over voxel blocks.
- `crates/stglm-core/src/scalar.rs`
  `B = 1` specialization.
- `crates/stglm-core/src/fit.rs`
  Top-level stateless fit entry point.
- `crates/stglm-core/tests/support/mod.rs`
  Synthetic fixtures and direct OLS helpers for tests.
- `crates/stglm-core/tests/input_validation.rs`
  Input/layout validation tests.
- `crates/stglm-core/tests/pivoted_qr.rs`
  Backend behavior tests.
- `crates/stglm-core/tests/block_fit.rs`
  Multi-basis end-to-end correctness tests.
- `crates/stglm-core/tests/scalar_fit.rs`
  Scalar fast-path correctness tests.
- `crates/stglm-core/benches/class_lss.rs`
  Criterion benchmarks for `B = 1`, `B = 2`, and `B = 3`.
- `crates/stglm-ffi/Cargo.toml`
  FFI crate configuration.
- `crates/stglm-ffi/src/lib.rs`
  `extern "C"` surface for Matlab and future Python wrappers.
- `crates/stglm-ffi/include/stglm.h`
  Public C header for the ABI.
- `matlab/build_mex.m`
  Build script for the MEX target.
- `matlab/src/stglm_fit_mex.cpp`
  Thin Matlab wrapper around `stglm_fit_class_lss`.
- `matlab/stglm_fit.m`
  Matlab entry point that calls the compiled MEX file.
- `matlab/tests/test_stglm_fit.m`
  Matlab smoke tests for shape, errors, and diagnostics.
- `README.md`
  Build and test instructions for Rust and Matlab users.

## Scope Check

This spec is one subsystem with three dependent layers, not multiple independent products. The tasks below keep the layers separate but land them in the same plan because each one depends on the previous layer being testable.

### Task 1: Scaffold The Cargo Workspace And Matlab Entry Points

**Files:**
- Create: `Cargo.toml`
- Create: `rust-toolchain.toml`
- Create: `crates/stglm-core/Cargo.toml`
- Create: `crates/stglm-core/src/lib.rs`
- Create: `crates/stglm-ffi/Cargo.toml`
- Create: `crates/stglm-ffi/src/lib.rs`
- Create: `matlab/build_mex.m`
- Create: `matlab/stglm_fit.m`
- Modify: `README.md`

- [ ] **Step 1: Write the failing smoke command**

```bash
cargo test -p stglm-core
```

Expected: FAIL with `package ID specification 'stglm-core' did not match any packages`

- [ ] **Step 2: Add the workspace skeleton**

```toml
# Cargo.toml
[workspace]
members = ["crates/stglm-core", "crates/stglm-ffi"]
resolver = "2"

[workspace.package]
edition = "2021"
license = "MIT"
version = "0.1.0"

[workspace.dependencies]
approx = "0.5"
thiserror = "1.0"
```

```toml
# rust-toolchain.toml
[toolchain]
channel = "1.87.0"
components = ["rustfmt", "clippy"]
profile = "minimal"
```

```toml
# crates/stglm-core/Cargo.toml
[package]
name = "stglm-core"
version.workspace = true
edition.workspace = true
license.workspace = true

[dependencies]
thiserror.workspace = true

[dev-dependencies]
approx.workspace = true
nalgebra = "0.33"
criterion = "0.5"

[[bench]]
name = "class_lss"
harness = false
```

```rust
// crates/stglm-core/src/lib.rs
pub mod error;
pub mod types;
pub mod matrix;
pub mod input;
pub mod linalg;
pub mod setup;
pub mod apply;
pub mod scalar;
pub mod fit;

pub use fit::fit_class_lss;
pub use types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
```

```toml
# crates/stglm-ffi/Cargo.toml
[package]
name = "stglm-ffi"
version.workspace = true
edition.workspace = true
license.workspace = true

[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
stglm-core = { path = "../stglm-core" }
```

```rust
// crates/stglm-ffi/src/lib.rs
#[no_mangle]
pub extern "C" fn stglm_ffi_version() -> i32 {
    1
}
```

```matlab
% matlab/build_mex.m
function build_mex()
error('build_mex:missingSources', 'MEX source files are not present yet.');
end
```

```matlab
% matlab/stglm_fit.m
function varargout = stglm_fit(varargin)
error('stglm_fit:notBuilt', 'Compile the MEX target with build_mex first.');
end
```

```md
# README.md

## Development

Run Rust tests:

```bash
cargo test --workspace
```

Build the Matlab wrapper:

```matlab
build_mex
```
```

- [ ] **Step 3: Run the workspace smoke test**

```bash
cargo test -p stglm-core
```

Expected: PASS with `running 0 tests`

- [ ] **Step 4: Verify the Matlab entry point fails in a controlled way**

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('/Users/robince/code/stglm'); addpath('matlab'); try, stglm_fit(); catch ME, disp(ME.identifier); end"
```

Expected output contains: `stglm_fit:notBuilt`

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml rust-toolchain.toml README.md crates/stglm-core/Cargo.toml crates/stglm-core/src/lib.rs crates/stglm-ffi/Cargo.toml crates/stglm-ffi/src/lib.rs matlab/build_mex.m matlab/stglm_fit.m
git commit -m "chore: scaffold stglm workspace"
```

### Task 2: Add Shared Types, Matrix Primitives, Layout Contracts, And Input Validation

**Files:**
- Create: `crates/stglm-core/src/error.rs`
- Create: `crates/stglm-core/src/types.rs`
- Create: `crates/stglm-core/src/matrix.rs`
- Create: `crates/stglm-core/src/input.rs`
- Create: `crates/stglm-core/tests/input_validation.rs`

- [ ] **Step 1: Write the failing validation tests**

```rust
// crates/stglm-core/tests/input_validation.rs
use stglm_core::fit::FitInputRef;
use stglm_core::matrix::{ColMajorMatrix, ColMajorTensor3};
use stglm_core::types::{FitOptions, ProblemDims};

#[test]
fn rejects_out_of_range_labels() {
    let x = ColMajorMatrix::from_vec(4, 1, vec![1.0, 1.0, 1.0, 1.0]);
    let c = ColMajorTensor3::from_vec(4, 2, 1, vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    ]);
    let y = ColMajorMatrix::from_vec(4, 1, vec![0.1, 0.2, 0.3, 0.4]);
    let dims = ProblemDims { t: 4, p: 1, n: 2, b: 1, k: 2, v: 1 };
    let err = FitInputRef::new(&x, &c, &[0, 2], &y, dims, FitOptions::default()).unwrap_err();
    assert!(format!("{err}").contains("label 2 at index 1 is outside 0..2"));
}

#[test]
fn accepts_trial_major_basis_column_order_for_t_b_n_layout() {
    let c = ColMajorTensor3::from_vec(3, 2, 2, vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
        10.0, 11.0, 12.0,
    ]);
    assert_eq!(c.column(1, 0), &[7.0, 8.0, 9.0]);
    assert_eq!(c.column(1, 1), &[10.0, 11.0, 12.0]);
}

#[test]
fn rejects_non_finite_values_and_shape_mismatches() {
    let x = ColMajorMatrix::from_vec(4, 1, vec![1.0, 1.0, f64::NAN, 1.0]);
    let c = ColMajorTensor3::from_vec(4, 2, 1, vec![
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
    ]);
    let y = ColMajorMatrix::from_vec(4, 1, vec![0.1, 0.2, 0.3, 0.4]);
    let dims = ProblemDims { t: 4, p: 1, n: 2, b: 1, k: 2, v: 1 };
    let err = FitInputRef::new(&x, &c, &[0, 1], &y, dims, FitOptions::default()).unwrap_err();
    assert!(format!("{err}").contains("non-finite values"));
}
```

- [ ] **Step 2: Run the validation tests and confirm they fail**

```bash
cargo test -p stglm-core --test input_validation
```

Expected: FAIL with unresolved imports for `FitInputRef`, `ColMajorMatrix`, and `ColMajorTensor3`

- [ ] **Step 3: Add the validation and layout code**

```rust
// crates/stglm-core/src/error.rs
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StglmError {
    #[error("shape mismatch for {name}: expected {expected}, got {actual}")]
    ShapeMismatch { name: &'static str, expected: String, actual: String },
    #[error("label {value} at index {index} is outside 0..{n_classes}")]
    InvalidLabel { index: usize, value: i32, n_classes: usize },
    #[error("input contains non-finite values in {name}")]
    NonFinite { name: &'static str },
}
```

```rust
// crates/stglm-core/src/types.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProblemDims {
    pub t: usize,
    pub p: usize,
    pub n: usize,
    pub b: usize,
    pub k: usize,
    pub v: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct FitOptions {
    pub rank_tol: f64,
    pub voxel_chunk_size: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self { rank_tol: 1e-10, voxel_chunk_size: 256 }
    }
}

#[derive(Clone, Debug, Default)]
pub struct FitDiagnostics {
    pub invalid_trial_count: usize,
    pub rank: usize,
    pub rcond_estimate: f64,
}

#[derive(Clone, Debug)]
pub struct FitOutput {
    pub betas: Vec<f64>,
    pub dims: ProblemDims,
    pub diagnostics: FitDiagnostics,
}
```

```rust
// crates/stglm-core/src/matrix.rs
#[derive(Debug)]
pub struct ColMajorMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl ColMajorMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }

    pub fn add_column_in_place(&mut self, col: usize, src: &[f64]) {
        let offset = col * self.rows;
        for (dst, value) in self.data[offset..offset + self.rows].iter_mut().zip(src.iter()) {
            *dst += *value;
        }
    }
}

#[derive(Debug)]
pub struct ColMajorTensor3 {
    rows: usize,
    trials: usize,
    basis: usize,
    data: Vec<f64>,
}

impl ColMajorTensor3 {
    pub fn from_vec(rows: usize, trials: usize, basis: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * trials * basis, data.len());
        Self { rows, trials, basis, data }
    }

    pub fn column(&self, trial: usize, basis_col: usize) -> &[f64] {
        let offset = (trial * self.basis + basis_col) * self.rows;
        &self.data[offset..offset + self.rows]
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }
}
```

```rust
// crates/stglm-core/src/input.rs
use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::types::{FitOptions, ProblemDims};

pub struct FitInputRef<'a> {
    pub x: &'a ColMajorMatrix,
    pub c: &'a ColMajorTensor3,
    pub labels: &'a [i32],
    pub y: &'a ColMajorMatrix,
    pub dims: ProblemDims,
    pub opts: FitOptions,
}

impl<'a> FitInputRef<'a> {
    pub fn new(
        x: &'a ColMajorMatrix,
        c: &'a ColMajorTensor3,
        labels: &'a [i32],
        y: &'a ColMajorMatrix,
        dims: ProblemDims,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        if dims.t == 0 || dims.n == 0 || dims.b == 0 || dims.k == 0 || dims.v == 0 {
            return Err(StglmError::ShapeMismatch {
                name: "dims",
                expected: "all dimensions > 0".to_string(),
                actual: format!("t={} n={} b={} k={} v={}", dims.t, dims.n, dims.b, dims.k, dims.v),
            });
        }
        if x.rows() != dims.t || x.cols() != dims.p {
            return Err(StglmError::ShapeMismatch {
                name: "X",
                expected: format!("{}x{}", dims.t, dims.p),
                actual: format!("{}x{}", x.rows(), x.cols()),
            });
        }
        if x.has_non_finite() || c.has_non_finite() || y.has_non_finite() {
            return Err(StglmError::NonFinite { name: "inputs" });
        }
        if labels.len() != dims.n {
            return Err(StglmError::ShapeMismatch {
                name: "labels",
                expected: format!("{} labels", dims.n),
                actual: format!("{} labels", labels.len()),
            });
        }
        for (index, &value) in labels.iter().enumerate() {
            if value < 0 || value as usize >= dims.k {
                return Err(StglmError::InvalidLabel { index, value, n_classes: dims.k });
            }
        }
        if y.rows() != dims.t || y.cols() != dims.v {
            return Err(StglmError::ShapeMismatch {
                name: "Y",
                expected: format!("{}x{}", dims.t, dims.v),
                actual: format!("{}x{}", y.rows(), y.cols()),
            });
        }
        Ok(Self { x, c, labels, y, dims, opts })
    }
}
```

```rust
// crates/stglm-core/src/lib.rs
pub use input::FitInputRef;
```

- [ ] **Step 4: Run the validation tests**

```bash
cargo test -p stglm-core --test input_validation
```

Expected: PASS with `3 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-core/src/error.rs crates/stglm-core/src/types.rs crates/stglm-core/src/matrix.rs crates/stglm-core/src/input.rs crates/stglm-core/src/lib.rs crates/stglm-core/tests/input_validation.rs
git commit -m "feat: add solver input validation"
```

### Task 3: Add Tiny Synthetic Fixtures And A Direct OLS Reference Path For Scalar And Multi-Basis Tests

**Files:**
- Create: `crates/stglm-core/tests/support/mod.rs`
- Modify: `crates/stglm-core/Cargo.toml`
- Modify: `crates/stglm-core/tests/input_validation.rs`

- [ ] **Step 1: Write the failing fixture test**

```rust
// append to crates/stglm-core/tests/input_validation.rs
mod support;

use support::{small_scalar_fixture, trialwise_direct_ols};

#[test]
fn direct_ols_reference_returns_one_value_per_trial() {
    let fixture = small_scalar_fixture();
    let direct = trialwise_direct_ols(&fixture);
    assert_eq!(direct.len(), fixture.dims.n * fixture.dims.b * fixture.dims.v);
}
```

- [ ] **Step 2: Run the test and confirm support code is missing**

```bash
cargo test -p stglm-core --test input_validation direct_ols_reference_returns_one_value_per_trial
```

Expected: FAIL with `cannot find function 'small_scalar_fixture'`

- [ ] **Step 3: Add fixture builders and direct OLS helpers**

```toml
# append to crates/stglm-core/Cargo.toml
[dev-dependencies]
approx.workspace = true
nalgebra = "0.33"
criterion = "0.5"
```

```rust
// crates/stglm-core/tests/support/mod.rs
use nalgebra::{DMatrix, DVector};
use stglm_core::matrix::{ColMajorMatrix, ColMajorTensor3};
use stglm_core::types::{FitOptions, ProblemDims};

pub struct Fixture {
    pub x: ColMajorMatrix,
    pub c: ColMajorTensor3,
    pub labels: Vec<i32>,
    pub y: ColMajorMatrix,
    pub dims: ProblemDims,
    pub opts: FitOptions,
}

pub fn small_scalar_fixture() -> Fixture {
    let x = ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]);
    let c = ColMajorTensor3::from_vec(6, 3, 1, vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ]);
    let y = ColMajorMatrix::from_vec(6, 2, vec![
        0.2, 0.4, 0.8, 0.0, 0.0, 0.0,
        1.0, 1.2, 1.4, 0.0, 0.0, 0.0,
    ]);
    let dims = ProblemDims { t: 6, p: 1, n: 3, b: 1, k: 2, v: 2 };
    Fixture { x, c, labels: vec![0, 1, 0], y, dims, opts: FitOptions::default() }
}

pub fn small_multibasis_fixture() -> Fixture {
    let x = ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]);
    let c = ColMajorTensor3::from_vec(6, 3, 2, vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.5, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.5, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.5, 0.0, 0.0, 0.0,
    ]);
    let y = ColMajorMatrix::from_vec(6, 2, vec![
        0.2, 0.4, 0.8, 0.0, 0.0, 0.0,
        1.0, 1.2, 1.4, 0.0, 0.0, 0.0,
    ]);
    let dims = ProblemDims { t: 6, p: 1, n: 3, b: 2, k: 2, v: 2 };
    Fixture { x, c, labels: vec![0, 1, 0], y, dims, opts: FitOptions::default() }
}

pub fn small_triple_basis_fixture() -> Fixture {
    let x = ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]);
    let c = ColMajorTensor3::from_vec(6, 3, 3, vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.5, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.25, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.5, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.25, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.5, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.25, 0.0, 0.0, 0.0,
    ]);
    let y = ColMajorMatrix::from_vec(6, 2, vec![
        0.2, 0.4, 0.8, 0.0, 0.0, 0.0,
        1.0, 1.2, 1.4, 0.0, 0.0, 0.0,
    ]);
    let dims = ProblemDims { t: 6, p: 1, n: 3, b: 3, k: 2, v: 2 };
    Fixture { x, c, labels: vec![0, 1, 0], y, dims, opts: FitOptions::default() }
}

pub fn trialwise_direct_ols(fixture: &Fixture) -> Vec<f64> {
    let mut out = vec![0.0; fixture.dims.n * fixture.dims.b * fixture.dims.v];
    for trial in 0..fixture.dims.n {
        let design = build_trial_design(fixture, trial);
        let qr = design.clone().svd(true, true);
        for voxel in 0..fixture.dims.v {
            let y = DVector::from_column_slice(&fixture.y.as_slice()[voxel * fixture.dims.t..(voxel + 1) * fixture.dims.t]);
            let beta = qr.solve(&y, 1e-12);
            for basis in 0..fixture.dims.b {
                let out_index = trial + fixture.dims.n * (basis + fixture.dims.b * voxel);
                out[out_index] = beta[design.ncols() - fixture.dims.b + basis];
            }
        }
    }
    out
}

fn build_trial_design(fixture: &Fixture, trial: usize) -> DMatrix<f64> {
    let mut cols = Vec::new();
    cols.push(DVector::from_column_slice(&fixture.x.as_slice()[0..fixture.dims.t]));
    for class in 0..fixture.dims.k {
        for basis in 0..fixture.dims.b {
            let mut class_sum = vec![0.0; fixture.dims.t];
            for j in 0..fixture.dims.n {
                if fixture.labels[j] as usize == class && j != trial {
                    for (dst, src) in class_sum.iter_mut().zip(fixture.c.column(j, basis)) {
                        *dst += *src;
                    }
                }
            }
            cols.push(DVector::from_vec(class_sum));
        }
    }
    for basis in 0..fixture.dims.b {
        cols.push(DVector::from_column_slice(fixture.c.column(trial, basis)));
    }
    DMatrix::from_columns(&cols)
}
```

- [ ] **Step 4: Run the fixture test**

```bash
cargo test -p stglm-core --test input_validation direct_ols_reference_returns_one_value_per_trial
```

Expected: PASS with `1 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-core/Cargo.toml crates/stglm-core/tests/input_validation.rs crates/stglm-core/tests/support/mod.rs
git commit -m "test: add direct OLS fixtures"
```

### Task 4: Implement The Pivoted QR Backend

**Files:**
- Create: `crates/stglm-core/src/linalg/mod.rs`
- Create: `crates/stglm-core/src/linalg/pivoted_qr.rs`
- Create: `crates/stglm-core/tests/pivoted_qr.rs`
- Modify: `crates/stglm-core/Cargo.toml`

- [ ] **Step 1: Write failing backend tests**

```rust
// crates/stglm-core/tests/pivoted_qr.rs
use approx::assert_relative_eq;
use stglm_core::linalg::{Decomposition, PivotedQr};
use stglm_core::matrix::ColMajorMatrix;

#[test]
fn solve_many_matches_known_least_squares_solution() {
    let a = ColMajorMatrix::from_vec(3, 2, vec![
        1.0, 0.0, 1.0,
        0.0, 1.0, 1.0,
    ]);
    let rhs = ColMajorMatrix::from_vec(3, 1, vec![1.0, 2.0, 2.5]);
    let qr = PivotedQr::factorize(&a, 1e-12).unwrap();
    let x = qr.solve_many(&rhs).unwrap();
    assert_relative_eq!(x.as_slice()[0], 0.833333333333, epsilon = 1e-9);
    assert_relative_eq!(x.as_slice()[1], 1.833333333333, epsilon = 1e-9);
}

#[test]
fn project_many_returns_residual_orthogonal_to_a() {
    let a = ColMajorMatrix::from_vec(4, 2, vec![
        1.0, 0.0, 1.0, 0.0,
        0.0, 1.0, 0.0, 1.0,
    ]);
    let rhs = ColMajorMatrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]);
    let qr = PivotedQr::factorize(&a, 1e-12).unwrap();
    let residual = qr.project_many(&rhs).unwrap();
    let dot0 = residual.as_slice()[0] + residual.as_slice()[2];
    let dot1 = residual.as_slice()[1] + residual.as_slice()[3];
    assert_relative_eq!(dot0, 0.0, epsilon = 1e-9);
    assert_relative_eq!(dot1, 0.0, epsilon = 1e-9);
}
```

- [ ] **Step 2: Run the backend tests and confirm the interface is missing**

```bash
cargo test -p stglm-core --test pivoted_qr
```

Expected: FAIL with unresolved imports for `Decomposition` and `PivotedQr`

- [ ] **Step 3: Add the decomposition trait and pivoted QR implementation**

```toml
# append to crates/stglm-core/Cargo.toml
[dependencies]
thiserror.workspace = true
lapacke = "0.5"
```

```rust
// crates/stglm-core/src/linalg/mod.rs
use crate::error::StglmError;
use crate::matrix::ColMajorMatrix;

pub trait Decomposition {
    fn solve_many(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError>;
    fn project_many(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError>;
    fn rank(&self) -> usize;
    fn rcond_estimate(&self) -> f64;
}

pub use pivoted_qr::PivotedQr;

mod pivoted_qr;
```

Add the helper surface in `crates/stglm-core/src/matrix.rs` before implementing the backend so later tasks do not invent APIs ad hoc:

```rust
impl ColMajorMatrix {
    pub fn transpose_gemm(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError>;
    pub fn gemm(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError>;
    pub fn subtract(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError>;
    pub fn top_rows(&self, rows: usize) -> ColMajorMatrix;
    pub fn block(&self, row_offset: usize, rows: usize) -> ColMajorMatrix;
    pub fn column_chunks(&self, chunk_cols: usize) -> Vec<ColMajorMatrix>;
    pub fn r_diagonal_abs(&self, ncols: usize) -> Vec<f64>;
    pub fn solve_upper_triangular_in_place(&mut self, r: &ColMajorMatrix, rank: usize) -> Result<(), StglmError>;
    pub fn apply_inverse_permutation(&mut self, jpvt: &[i32]);
}
```

```rust
// crates/stglm-core/src/linalg/pivoted_qr.rs
use crate::error::StglmError;
use crate::linalg::Decomposition;
use crate::matrix::ColMajorMatrix;

pub struct PivotedQr {
    qr_factors: ColMajorMatrix,
    jpvt: Vec<i32>,
    tau: Vec<f64>,
    rcond_estimate: f64,
    rank: usize,
}

impl PivotedQr {
    pub fn factorize(a: &ColMajorMatrix, rank_tol: f64) -> Result<Self, StglmError> {
        let mut qr_factors = ColMajorMatrix::from_vec(a.rows(), a.cols(), a.as_slice().to_vec());
        let mut jpvt = vec![0_i32; a.cols()];
        let mut tau = vec![0.0; a.cols()];
        let info = lapacke::dgeqp3(
            lapacke::Layout::ColumnMajor,
            a.rows() as i32,
            a.cols() as i32,
            qr_factors.as_mut_slice(),
            a.rows() as i32,
            &mut jpvt,
            &mut tau,
        );
        if info != 0 {
            return Err(StglmError::ShapeMismatch {
                name: "A factorization",
                expected: "LAPACK dgeqp3 info == 0".to_string(),
                actual: format!("info={info}"),
            });
        }

        let diag = qr_factors.r_diagonal_abs(a.cols());
        let rank = diag.iter().filter(|&&value| value > rank_tol).count();
        let max_diag = diag.iter().copied().fold(0.0_f64, f64::max);
        let min_diag = diag
            .iter()
            .copied()
            .filter(|&value| value > rank_tol)
            .fold(f64::INFINITY, f64::min);
        let rcond_estimate = if min_diag.is_finite() && max_diag > 0.0 {
            min_diag / max_diag
        } else {
            0.0
        };
        Ok(Self { qr_factors, jpvt, tau, rcond_estimate, rank })
    }
}

impl Decomposition for PivotedQr {
    fn solve_many(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError> {
        let mut qt_rhs = rhs.to_owned();
        self.apply_qt(&mut qt_rhs)?;
        let mut x = qt_rhs.top_rows(self.qr_factors.cols());
        x.solve_upper_triangular_in_place(self.qr_factors.r_triangle(self.rank), self.rank)?;
        x.apply_inverse_permutation(&self.jpvt);
        Ok(x)
    }

    fn project_many(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError> {
        let coeffs = self.solve_many(rhs)?;
        let fitted = self.qr_factors.original_columns(self.rank).gemm(&coeffs)?;
        rhs.subtract(&fitted)
    }

    fn rank(&self) -> usize { self.rank }
    fn rcond_estimate(&self) -> f64 { self.rcond_estimate }
}
```

- [ ] **Step 4: Run the backend tests**

```bash
cargo test -p stglm-core --test pivoted_qr
```

Expected: PASS with `2 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-core/Cargo.toml crates/stglm-core/src/linalg/mod.rs crates/stglm-core/src/linalg/pivoted_qr.rs crates/stglm-core/tests/pivoted_qr.rs
git commit -m "feat: add pivoted QR backend"
```

### Task 5: Implement Immutable Problem Data, Label-Dependent Setup, And The General Multi-Basis Fit Path

**Files:**
- Create: `crates/stglm-core/src/workspace.rs`
- Create: `crates/stglm-core/src/setup.rs`
- Create: `crates/stglm-core/src/apply.rs`
- Create: `crates/stglm-core/src/fit.rs`
- Create: `crates/stglm-core/tests/block_fit.rs`
- Modify: `crates/stglm-core/src/lib.rs`

- [ ] **Step 1: Write the failing multi-basis correctness tests**

```rust
// crates/stglm-core/tests/block_fit.rs
mod support;

use approx::assert_relative_eq;
use stglm_core::fit_class_lss;
use support::{small_multibasis_fixture, trialwise_direct_ols};

#[test]
fn multi_basis_fit_matches_direct_ols() {
    let fixture = small_multibasis_fixture();
    let fit = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    let direct = trialwise_direct_ols(&fixture);
    for (lhs, rhs) in fit.betas.iter().zip(direct.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
    }
}

#[test]
fn chunked_apply_matches_unchunked_apply() {
    let mut fixture = small_multibasis_fixture();
    fixture.opts.voxel_chunk_size = 1;
    let chunked = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    fixture.opts.voxel_chunk_size = 64;
    let full = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    assert_eq!(chunked.betas, full.betas);
}
```

- [ ] **Step 2: Run the multi-basis tests and confirm the solver entry point is missing**

```bash
cargo test -p stglm-core --test block_fit
```

Expected: FAIL with `cannot find function 'fit_class_lss'`

- [ ] **Step 3: Implement workspace setup and the block fit path**

```rust
// crates/stglm-core/src/setup.rs
use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::linalg::{Decomposition, PivotedQr};
use crate::matrix::ColMajorMatrix;
use crate::types::FitDiagnostics;
use crate::workspace::ProblemData;

pub struct SetupWorkspace {
    pub problem: ProblemData,
    pub a: ColMajorMatrix,
    pub labels: Vec<i32>,
    pub u_flat: ColMajorMatrix,
    pub v_flat: ColMajorMatrix,
    pub r_blocks: Vec<f64>,
    pub valid: Vec<bool>,
    pub diagnostics: FitDiagnostics,
}

pub fn build_workspace(input: &FitInputRef<'_>) -> Result<SetupWorkspace, StglmError> {
    let problem = ProblemData::new(input.x, input.c, input.dims);
    let s_flat = build_class_sums(input);
    let a = concat_x_and_s(problem.x(), &s_flat);
    let qr = PivotedQr::factorize(&a, input.opts.rank_tol)?;
    let c_flat = flatten_trial_blocks(input.c);
    let xc = qr.solve_many(&c_flat)?;
    let v_flat = c_flat.subtract(&a.gemm(&xc)?)?;
    let u_flat = qr.selected_solution_rows(input.dims.p, input.dims.k * input.dims.b)?;
    let (r_blocks, valid) = build_trial_corrections(input, &u_flat, &v_flat)?;
    let diagnostics = FitDiagnostics {
        invalid_trial_count: valid.iter().filter(|&&ok| !ok).count(),
        rank: qr.rank(),
        rcond_estimate: qr.rcond_estimate(),
    };
    Ok(SetupWorkspace {
        problem,
        a,
        labels: input.labels.to_vec(),
        u_flat,
        v_flat,
        r_blocks,
        valid,
        diagnostics,
    })
}

fn build_class_sums(input: &FitInputRef<'_>) -> ColMajorMatrix {
    let mut s_flat = ColMajorMatrix::zeros(input.dims.t, input.dims.k * input.dims.b);
    for trial in 0..input.dims.n {
        let class = input.labels[trial] as usize;
        for basis in 0..input.dims.b {
            s_flat.add_column_in_place(class * input.dims.b + basis, input.c.column(trial, basis));
        }
    }
    s_flat
}
```

Create the missing helper functions in this task with these exact signatures so the setup and apply code stays concrete:

```rust
fn concat_x_and_s(x: &ColMajorMatrix, s_flat: &ColMajorMatrix) -> ColMajorMatrix;
fn flatten_trial_blocks(c: &ColMajorTensor3) -> ColMajorMatrix;
fn build_trial_corrections(
    input: &FitInputRef<'_>,
    u_flat: &ColMajorMatrix,
    v_flat: &ColMajorMatrix,
) -> Result<(Vec<f64>, Vec<bool>), StglmError>;
fn store_trial_chunk(
    out: &mut [f64],
    dims: ProblemDims,
    chunk_index: usize,
    voxel_chunk_size: usize,
    trial: usize,
    values: &ColMajorMatrix,
);
```

```rust
// crates/stglm-core/src/apply.rs
use crate::setup::SetupWorkspace;
use crate::types::{FitDiagnostics, FitOutput, ProblemDims};

pub fn apply_workspace(
    workspace: &SetupWorkspace,
    y: &crate::matrix::ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
) -> Result<FitOutput, crate::error::StglmError> {
    let mut betas = vec![0.0; dims.n * dims.b * dims.v];
    for (chunk_index, y_chunk) in y.column_chunks(voxel_chunk_size).enumerate() {
        let u_proj = workspace.u_flat.transpose_gemm(&y_chunk)?;
        let p_flat = workspace.v_flat.transpose_gemm(&y_chunk)?;
        for trial in 0..dims.n {
            let class = workspace.labels[trial] as usize;
            let alpha = u_proj.block(class * dims.b, dims.b);
            let p_i = p_flat.block(trial * dims.b, dims.b);
            let correction = workspace.r_block(trial, dims.b).transpose_gemm(&p_i)?;
            store_trial_chunk(&mut betas, dims, chunk_index, voxel_chunk_size, trial, &alpha.add(&correction)?);
        }
    }
    Ok(FitOutput {
        betas,
        dims,
        diagnostics: FitDiagnostics {
            invalid_trial_count: workspace.valid.iter().filter(|&&ok| !ok).count(),
            rank: workspace.diagnostics.rank,
            rcond_estimate: workspace.diagnostics.rcond_estimate,
        },
    })
}
```

```rust
// crates/stglm-core/src/fit.rs
use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::setup::build_workspace;
use crate::types::{FitOptions, FitOutput, ProblemDims};

pub fn fit_class_lss(
    x: &ColMajorMatrix,
    c: &ColMajorTensor3,
    labels: &[i32],
    y: &ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    let input = FitInputRef::new(x, c, labels, y, dims, opts)?;
    let workspace = build_workspace(&input)?;
    crate::apply::apply_workspace(&workspace, y, dims, opts.voxel_chunk_size)
}
```

```rust
// crates/stglm-core/src/lib.rs
pub use fit::fit_class_lss;
```

- [ ] **Step 4: Run the multi-basis tests**

```bash
cargo test -p stglm-core --test block_fit
```

Expected: PASS with `2 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-core/src/setup.rs crates/stglm-core/src/apply.rs crates/stglm-core/src/fit.rs crates/stglm-core/src/lib.rs crates/stglm-core/tests/block_fit.rs
git commit -m "feat: add block structured LSS solver"
```

### Task 6: Add Scalar Dispatch First, Then Optimize The Scalar Fast Path If Benchmarks Justify It

**Files:**
- Create: `crates/stglm-core/src/scalar.rs`
- Create: `crates/stglm-core/tests/scalar_fit.rs`
- Modify: `crates/stglm-core/src/fit.rs`
- Modify: `crates/stglm-core/tests/support/mod.rs`

- [ ] **Step 1: Write the failing scalar-path tests**

```rust
// crates/stglm-core/tests/scalar_fit.rs
mod support;

use approx::assert_relative_eq;
use stglm_core::fit_class_lss;
use support::{small_scalar_fixture, trialwise_direct_ols};

#[test]
fn scalar_fast_path_matches_direct_ols() {
    let fixture = small_scalar_fixture();
    let fit = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    let direct = trialwise_direct_ols(&fixture);
    for (lhs, rhs) in fit.betas.iter().zip(direct.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
    }
}

#[test]
fn one_class_case_matches_block_dispatch() {
    let mut fixture = small_scalar_fixture();
    fixture.labels = vec![0, 0, 0];
    fixture.dims.k = 1;
    let fit = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    assert_eq!(fit.betas.len(), fixture.dims.n * fixture.dims.v);
}
```

- [ ] **Step 2: Run the scalar-path tests**

```bash
cargo test -p stglm-core --test scalar_fit
```

Expected: FAIL because the solver does not yet dispatch on `B == 1`

- [ ] **Step 3: Implement the scalar specialization**

```rust
// crates/stglm-core/src/scalar.rs
use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::setup::build_workspace;
use crate::types::FitOutput;

pub fn fit_scalar(input: &FitInputRef<'_>) -> Result<FitOutput, StglmError> {
    let workspace = build_workspace(input)?;
    crate::apply::apply_workspace(&workspace, input.y, input.dims, input.opts.voxel_chunk_size)
}
```

```rust
// crates/stglm-core/src/fit.rs
use crate::scalar::fit_scalar;

pub fn fit_class_lss(
    x: &ColMajorMatrix,
    c: &ColMajorTensor3,
    labels: &[i32],
    y: &ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    let input = FitInputRef::new(x, c, labels, y, dims, opts)?;
    if dims.b == 1 {
        return fit_scalar(&input);
    }
    let workspace = build_workspace(&input)?;
    crate::apply::apply_workspace(&workspace, y, dims, opts.voxel_chunk_size)
}
```

The first half of this task is correctness-only dispatch for `B == 1`. After the scalar benchmarks from Task 9 exist, optimize further only if the measurements show a meaningful win. The optimized end state should do all of the following before the commit:

- skips `B x B` block allocation and uses scalar buffers
- computes scalar `G_i`, `M_i`, and `R_i`
- returns results identical to the general formulation

- [ ] **Step 4: Run the scalar-path tests**

```bash
cargo test -p stglm-core --test scalar_fit
```

Expected: PASS with `2 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-core/src/scalar.rs crates/stglm-core/src/fit.rs crates/stglm-core/tests/scalar_fit.rs crates/stglm-core/tests/support/mod.rs
git commit -m "feat: add scalar fast path"
```

### Task 7: Expose A Stable C ABI With Explicit Trial-Major Basis Ordering

**Files:**
- Create: `crates/stglm-ffi/include/stglm.h`
- Modify: `crates/stglm-ffi/src/lib.rs`
- Create: `crates/stglm-ffi/tests/ffi_smoke.rs`

- [ ] **Step 1: Write the failing FFI smoke test**

```rust
// crates/stglm-ffi/tests/ffi_smoke.rs
use stglm_ffi::{stglm_fit_class_lss, StglmDiag, StglmDims, StglmOptions, STGLM_STATUS_OK};

#[test]
fn ffi_fit_returns_success_for_small_problem() {
    let x = vec![1.0; 6];
    let c = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let labels = vec![0_i32, 1, 0];
    let y = vec![0.2, 0.4, 0.8, 0.0, 0.0, 0.0];
    let dims = StglmDims { t: 6, p: 1, n: 3, b: 1, k: 2, v: 1 };
    let opts = StglmOptions { rank_tol: 1e-10, voxel_chunk_size: 32 };
    let mut out = vec![0.0; 3];
    let mut diag = StglmDiag::default();
    let status = unsafe {
        stglm_fit_class_lss(
            x.as_ptr(),
            c.as_ptr(),
            labels.as_ptr(),
            y.as_ptr(),
            dims,
            opts,
            out.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(status, STGLM_STATUS_OK);
}
```

- [ ] **Step 2: Run the FFI test and confirm the ABI symbols are missing**

```bash
cargo test -p stglm-ffi --test ffi_smoke
```

Expected: FAIL with unresolved items for `stglm_fit_class_lss` and the exported structs

- [ ] **Step 3: Implement the C ABI and header**

```rust
// crates/stglm-ffi/src/lib.rs
use stglm_core::matrix::{ColMajorMatrix, ColMajorTensor3};
use stglm_core::types::{FitDiagnostics, FitOptions, ProblemDims};

pub const STGLM_STATUS_OK: i32 = 0;
pub const STGLM_STATUS_INVALID_INPUT: i32 = 1;
pub const STGLM_STATUS_INTERNAL_ERROR: i32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StglmDims {
    pub t: usize,
    pub p: usize,
    pub n: usize,
    pub b: usize,
    pub k: usize,
    pub v: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StglmOptions {
    pub rank_tol: f64,
    pub voxel_chunk_size: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StglmDiag {
    pub invalid_trial_count: u64,
    pub rank: u64,
    pub rcond_estimate: f64,
}

#[no_mangle]
pub unsafe extern "C" fn stglm_fit_class_lss(
    x: *const f64,
    c: *const f64,
    labels: *const i32,
    y: *const f64,
    dims: StglmDims,
    opts: StglmOptions,
    out_betas: *mut f64,
    out_diag: *mut StglmDiag,
) -> i32 {
    let x = ColMajorMatrix::from_vec(dims.t, dims.p, std::slice::from_raw_parts(x, dims.t * dims.p).to_vec());
    let c = ColMajorTensor3::from_vec(dims.t, dims.n, dims.b, std::slice::from_raw_parts(c, dims.t * dims.n * dims.b).to_vec());
    let labels = std::slice::from_raw_parts(labels, dims.n).to_vec();
    let y = ColMajorMatrix::from_vec(dims.t, dims.v, std::slice::from_raw_parts(y, dims.t * dims.v).to_vec());
    let dims_core = ProblemDims { t: dims.t, p: dims.p, n: dims.n, b: dims.b, k: dims.k, v: dims.v };
    let opts_core = FitOptions { rank_tol: opts.rank_tol, voxel_chunk_size: opts.voxel_chunk_size };
    match stglm_core::fit_class_lss(&x, &c, &labels, &y, dims_core, opts_core) {
        Ok(result) => {
            std::slice::from_raw_parts_mut(out_betas, result.betas.len()).copy_from_slice(&result.betas);
            if !out_diag.is_null() {
                *out_diag = map_diag(&result.diagnostics);
            }
            STGLM_STATUS_OK
        }
        Err(_) => STGLM_STATUS_INVALID_INPUT,
    }
}

fn map_diag(diag: &FitDiagnostics) -> StglmDiag {
    StglmDiag {
        invalid_trial_count: diag.invalid_trial_count as u64,
        rank: diag.rank as u64,
        rcond_estimate: diag.rcond_estimate,
    }
}
```

```c
/* crates/stglm-ffi/include/stglm.h */
#ifndef STGLM_H
#define STGLM_H

#include <stddef.h>
#include <stdint.h>

#define STGLM_STATUS_OK 0
#define STGLM_STATUS_INVALID_INPUT 1
#define STGLM_STATUS_INTERNAL_ERROR 2

typedef struct {
    size_t t;
    size_t p;
    size_t n;
    size_t b;
    size_t k;
    size_t v;
} StglmDims;

typedef struct {
    double rank_tol;
    size_t voxel_chunk_size;
} StglmOptions;

typedef struct {
    uint64_t invalid_trial_count;
    uint64_t rank;
    double rcond_estimate;
} StglmDiag;

int32_t stglm_fit_class_lss(
    const double* x,
    const double* c,
    const int32_t* labels,
    const double* y,
    StglmDims dims,
    StglmOptions opts,
    double* out_betas,
    StglmDiag* out_diag
);

/* Canonical C input layout for C:
 * flatten one T-length column per (trial, basis) block
 * column index = trial * B + basis
 */

#endif
```

- [ ] **Step 4: Run the FFI test**

```bash
cargo test -p stglm-ffi --test ffi_smoke
```

Expected: PASS with `1 passed`

- [ ] **Step 5: Commit**

```bash
git add crates/stglm-ffi/src/lib.rs crates/stglm-ffi/include/stglm.h crates/stglm-ffi/tests/ffi_smoke.rs
git commit -m "feat: add stable C ABI"
```

### Task 8: Add The Matlab MEX Wrapper And Smoke Tests Using `C(T, B, N)` Layout

**Files:**
- Create: `matlab/src/stglm_fit_mex.cpp`
- Modify: `matlab/build_mex.m`
- Modify: `matlab/stglm_fit.m`
- Create: `matlab/tests/test_stglm_fit.m`
- Modify: `README.md`

- [ ] **Step 1: Write the failing Matlab smoke test**

```matlab
% matlab/tests/test_stglm_fit.m
function tests = test_stglm_fit
tests = functiontests(localfunctions);
end

function testSmallProblemReturnsExpectedShape(testCase)
X = ones(6, 1);
C = zeros(6, 1, 3);
C(:, 1, 1) = [1; 0; 0; 0; 0; 0];
C(:, 1, 2) = [0; 1; 0; 0; 0; 0];
C(:, 1, 3) = [0; 0; 1; 0; 0; 0];
labels = int32([0, 1, 0]);
Y = randn(6, 4);
[betas, diag] = stglm_fit(X, C, labels, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 16));
verifySize(testCase, betas, [3, 1, 4]);
verifyEqual(testCase, diag.invalid_trial_count, uint64(0));
end
```

- [ ] **Step 2: Run the Matlab test and confirm the wrapper is not built**

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('/Users/robince/code/stglm'); addpath('matlab'); addpath('matlab/tests'); runtests('matlab/tests/test_stglm_fit.m')"
```

Expected output contains: `stglm_fit:notBuilt`

- [ ] **Step 3: Implement the MEX wrapper and build script**

```cpp
// matlab/src/stglm_fit_mex.cpp
#include "mex.h"
#include "matrix.h"
#include "../../crates/stglm-ffi/include/stglm.h"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 5) {
        mexErrMsgIdAndTxt("stglm_fit:nrhs", "Expected X, C, labels, Y, opts.");
    }

    const mxArray* x_in = prhs[0];
    const mxArray* c_in = prhs[1];
    const mxArray* labels_in = prhs[2];
    const mxArray* y_in = prhs[3];

    StglmDims dims;
    dims.t = mxGetM(x_in);
    dims.p = mxGetN(x_in);
    const mwSize* c_dims = mxGetDimensions(c_in);
    const mwSize c_ndims = mxGetNumberOfDimensions(c_in);
    dims.b = (c_ndims >= 2) ? c_dims[1] : 1;
    dims.n = (c_ndims >= 3) ? c_dims[2] : 1;
    if (mxGetNumberOfElements(labels_in) != dims.n) {
        mexErrMsgIdAndTxt("stglm_fit:labels", "labels must have one entry per trial.");
    }
    const int32_t* labels_ptr = (const int32_t*) mxGetData(labels_in);
    int32_t max_label = labels_ptr[0];
    for (mwSize idx = 1; idx < dims.n; ++idx) {
        if (labels_ptr[idx] > max_label) {
            max_label = labels_ptr[idx];
        }
    }
    dims.k = (size_t) (max_label + 1);
    dims.v = mxGetN(y_in);

    StglmOptions opts;
    opts.rank_tol = mxGetScalar(mxGetField(prhs[4], 0, "rank_tol"));
    opts.voxel_chunk_size = (size_t) mxGetScalar(mxGetField(prhs[4], 0, "voxel_chunk_size"));

    mwSize out_dims[3] = {dims.n, dims.b, dims.v};
    plhs[0] = mxCreateNumericArray(3, out_dims, mxDOUBLE_CLASS, mxREAL);
    double* out_betas = mxGetPr(plhs[0]);

    StglmDiag diag = {0, 0, 0.0};
    int32_t status = stglm_fit_class_lss(
        mxGetPr(x_in),
        mxGetPr(c_in),
        labels_ptr,
        mxGetPr(y_in),
        dims,
        opts,
        out_betas,
        &diag
    );

    if (status != STGLM_STATUS_OK) {
        mexErrMsgIdAndTxt("stglm_fit:solver", "stglm_fit_class_lss failed with status %d", status);
    }

    if (nlhs > 1) {
        plhs[1] = mxCreateStructMatrix(1, 1, 0, NULL);
        mxAddField(plhs[1], "invalid_trial_count");
        mxAddField(plhs[1], "rank");
        mxAddField(plhs[1], "rcond_estimate");
        mxSetField(plhs[1], 0, "invalid_trial_count", mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL));
        *((uint64_t*) mxGetData(mxGetField(plhs[1], 0, "invalid_trial_count"))) = diag.invalid_trial_count;
        mxSetField(plhs[1], 0, "rank", mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL));
        *((uint64_t*) mxGetData(mxGetField(plhs[1], 0, "rank"))) = diag.rank;
        mxSetField(plhs[1], 0, "rcond_estimate", mxCreateDoubleScalar(diag.rcond_estimate));
    }
}
```

```matlab
% matlab/build_mex.m
function build_mex()
root = fileparts(fileparts(mfilename('fullpath')));
libdir = fullfile(root, 'target', 'release');
system(sprintf('cd %s && cargo build -p stglm-ffi --release', root));
mex('-output', fullfile(root, 'matlab', 'stglm_fit_mex'), ...
    '-I', fullfile(root, 'crates', 'stglm-ffi', 'include'), ...
    fullfile(root, 'matlab', 'src', 'stglm_fit_mex.cpp'), ...
    fullfile(libdir, 'libstglm_ffi.a'));
end
```

```matlab
% matlab/stglm_fit.m
function varargout = stglm_fit(varargin)
[varargout{1:nargout}] = stglm_fit_mex(varargin{:});
end
```

```md
# append to README.md

## Matlab

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('/Users/robince/code/stglm'); addpath('matlab'); build_mex"
```
```

- [ ] **Step 4: Run the Matlab smoke test**

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('/Users/robince/code/stglm'); addpath('matlab'); build_mex; addpath('matlab/tests'); runtests('matlab/tests/test_stglm_fit.m')"
```

Expected output contains: `Passed`

- [ ] **Step 5: Commit**

```bash
git add matlab/build_mex.m matlab/stglm_fit.m matlab/src/stglm_fit_mex.cpp matlab/tests/test_stglm_fit.m README.md
git commit -m "feat: add matlab mex wrapper"
```

### Task 9: Add Benchmarks, Degenerate-Case Tests, And Final Developer Documentation

**Files:**
- Create: `crates/stglm-core/benches/class_lss.rs`
- Create: `crates/stglm-core/tests/degenerate_fit.rs`
- Create: `crates/stglm-core/tests/permutation_fit.rs`
- Modify: `README.md`

- [ ] **Step 1: Write the failing degenerate-case tests**

```rust
// crates/stglm-core/tests/degenerate_fit.rs
mod support;

use stglm_core::fit_class_lss;
use support::{empty_class_fixture, singleton_class_fixture};

#[test]
fn empty_class_does_not_crash_fit() {
    let fixture = empty_class_fixture();
    let result = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts);
    assert!(result.is_ok());
}

#[test]
fn singleton_class_returns_output_for_all_trials() {
    let fixture = singleton_class_fixture();
    let result = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    assert_eq!(result.betas.len(), fixture.dims.n * fixture.dims.b * fixture.dims.v);
}
```

- [ ] **Step 2: Run the degenerate-case tests and confirm the cases are not handled yet**

```bash
cargo test -p stglm-core --test degenerate_fit
```

Expected: FAIL until the fixture builders and degenerate-case handling are implemented

- [ ] **Step 3: Write the failing permutation-consistency tests**

```rust
// crates/stglm-core/tests/permutation_fit.rs
mod support;

use approx::assert_relative_eq;
use stglm_core::fit_class_lss;
use support::{small_multibasis_fixture, trialwise_direct_ols};

#[test]
fn repeated_one_shot_fit_matches_direct_ols_under_label_permutations() {
    let mut fixture = small_multibasis_fixture();
    for labels in [vec![0, 1, 0], vec![1, 0, 1], vec![0, 0, 1]] {
        fixture.labels = labels;
        let fit = fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
        let direct = trialwise_direct_ols(&fixture);
        for (lhs, rhs) in fit.betas.iter().zip(direct.iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
        }
    }
}
```

- [ ] **Step 4: Run the permutation-consistency tests and confirm the cases are not handled yet**

```bash
cargo test -p stglm-core --test permutation_fit
```

Expected: FAIL until the direct-OLS path and repeated one-shot fit agree for each relabeling

- [ ] **Step 5: Write the failing benchmark smoke command**

```bash
cargo bench -p stglm-core --bench class_lss --no-run
```

Expected: FAIL with `no bench target named 'class_lss'`

- [ ] **Step 6: Add the benchmark target**

```rust
// crates/stglm-core/benches/class_lss.rs
#[path = "../tests/support/mod.rs"]
mod support;

use criterion::{criterion_group, criterion_main, Criterion};
use stglm_core::fit_class_lss;
use support::{benchmark_fixture_b1, benchmark_fixture_b2, benchmark_fixture_b3};

fn bench_scalar(c: &mut Criterion) {
    c.bench_function("scalar_b1", |b| b.iter(|| {
        let fixture = benchmark_fixture_b1();
        fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    }));
}

fn bench_hrf_derivative(c: &mut Criterion) {
    c.bench_function("block_b2", |b| b.iter(|| {
        let fixture = benchmark_fixture_b2();
        fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    }));
}

fn bench_triple_basis(c: &mut Criterion) {
    c.bench_function("block_b3", |b| b.iter(|| {
        let fixture = benchmark_fixture_b3();
        fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts).unwrap();
    }));
}

criterion_group!(benches, bench_scalar, bench_hrf_derivative, bench_triple_basis);
criterion_main!(benches);
```

```md
# append to README.md

## Benchmarks

```bash
cargo bench -p stglm-core --bench class_lss
```

Run these before optimizing the scalar path or changing chunk sizes.
```

- [ ] **Step 7: Add benchmark and degenerate-case fixtures beside the existing test helpers**

```rust
// append to crates/stglm-core/tests/support/mod.rs
pub fn benchmark_fixture_b1() -> Fixture {
    synthetic_fixture(256, 120, 1, 4, 2048)
}

pub fn benchmark_fixture_b2() -> Fixture {
    synthetic_fixture(256, 120, 2, 4, 2048)
}

pub fn benchmark_fixture_b3() -> Fixture {
    synthetic_fixture(256, 120, 3, 4, 2048)
}

fn synthetic_fixture(t: usize, n: usize, b: usize, k: usize, v: usize) -> Fixture {
    let x = ColMajorMatrix::from_vec(t, 1, vec![1.0; t]);
    let mut c_data = vec![0.0; t * n * b];
    for trial in 0..n {
        for basis in 0..b {
            let row = (trial * 3 + basis) % t;
            c_data[(trial * b + basis) * t + row] = 1.0;
        }
    }
    let c = ColMajorTensor3::from_vec(t, n, b, c_data);
    let labels = (0..n).map(|trial| (trial % k) as i32).collect::<Vec<_>>();
    let y = ColMajorMatrix::from_vec(t, v, vec![0.25; t * v]);
    let dims = ProblemDims { t, p: 1, n, b, k, v };
    Fixture { x, c, labels, y, dims, opts: FitOptions { rank_tol: 1e-10, voxel_chunk_size: 128 } }
}

pub fn empty_class_fixture() -> Fixture {
    synthetic_fixture(32, 8, 1, 4, 16)
}

pub fn singleton_class_fixture() -> Fixture {
    let mut fixture = synthetic_fixture(32, 8, 1, 3, 16);
    fixture.labels = vec![0, 0, 0, 0, 1, 1, 1, 2];
    fixture
}
```

- [ ] **Step 8: Run the benchmark smoke command**

```bash
cargo bench -p stglm-core --bench class_lss --no-run
```

Expected: PASS with a built benchmark executable

- [ ] **Step 9: Run the degenerate-case and permutation-consistency tests after adding fixtures and handling**

```bash
cargo test -p stglm-core --test degenerate_fit
cargo test -p stglm-core --test permutation_fit
```

Expected: PASS with `2 passed` and `1 passed`

- [ ] **Step 10: Commit**

```bash
git add crates/stglm-core/benches/class_lss.rs crates/stglm-core/tests/degenerate_fit.rs crates/stglm-core/tests/permutation_fit.rs README.md
git commit -m "chore: add solver benchmarks and regression tests"
```

## Self-Review Notes

Spec coverage check:

- Rust core architecture is covered by Tasks 2 through 6.
- C ABI is covered by Task 7.
- Matlab MEX wrapper is covered by Task 8.
- Performance checks, degenerate-case coverage, and permutation-consistency coverage are covered by Task 9.
- Multi-basis semantics and scalar fast path are covered by Tasks 5 and 6.
- Future compatibility for permutation and SVD is preserved by the decomposition and workspace boundaries established in Tasks 4 through 7.

Placeholder scan:

- No banned stub markers remain in the plan text.

Type consistency:

- `ProblemDims`, `FitOptions`, `FitDiagnostics`, and `FitOutput` are introduced in Task 2 and reused consistently afterward.
- The exported FFI structs in Task 7 mirror the same field names and ordering as the core types.
- The Matlab wrapper uses the same `N x B x V` output convention described in the approved spec, and the Matlab-facing `C(T, B, N)` input layout matches the solver's canonical trial-major basis-block memory order.
