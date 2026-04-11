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
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            rank_tol: 1e-10,
            voxel_chunk_size: 256,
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

#[derive(Clone, Debug, PartialEq)]
pub struct PermutationFitDiagnostics {
    pub invalid_trial_count: usize,
    pub rank: usize,
    pub rcond_estimate: f64,
    pub class_count: usize,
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
