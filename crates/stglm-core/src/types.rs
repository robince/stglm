use std::path::PathBuf;

pub const STGLM_STATUS_OK: i32 = 0;
pub const STGLM_STATUS_SHAPE_MISMATCH: i32 = 1;
pub const STGLM_STATUS_INVALID_LABEL: i32 = 2;
pub const STGLM_STATUS_NONFINITE_INPUT: i32 = 3;
pub const STGLM_STATUS_INVALID_OPTION: i32 = 4;
pub const STGLM_STATUS_INVALID_INPUT: i32 = 5;
pub const STGLM_STATUS_INTERNAL_ERROR: i32 = 100;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ProblemDims {
    pub t: usize,
    pub p: usize,
    pub n: usize,
    pub b: usize,
    pub k: usize,
    pub v: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    pub rank_tol: f64,
    pub voxel_chunk_size: usize,
    pub use_reduced_apply: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PermutationBatchOptions {
    pub num_threads: Option<usize>,
    pub block_size: Option<usize>,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            rank_tol: 1e-10,
            voxel_chunk_size: 256,
            use_reduced_apply: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FitDiagnostics {
    pub invalid_trial_count: usize,
    pub rank: usize,
    pub rcond_estimate: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitOutput {
    pub betas: Vec<f64>,
    pub dims: ProblemDims,
    pub diagnostics: FitDiagnostics,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PermutationFitDiagnostics {
    pub invalid_trial_count: usize,
    pub rank: usize,
    pub rcond_estimate: f64,
    pub class_count: usize,
    pub status: i32,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PermutationBatchOutput {
    pub betas: Vec<f64>,
    pub diagnostics: Vec<PermutationFitDiagnostics>,
    pub permutation_count: usize,
    pub trial_count: usize,
    pub basis_count: usize,
    pub voxel_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PermutationNpyOutput {
    pub path: PathBuf,
    pub diagnostics_path: PathBuf,
    pub permutation_count: usize,
    pub trial_count: usize,
    pub basis_count: usize,
    pub voxel_count: usize,
    pub dtype: &'static str,
    pub fortran_order: bool,
}
