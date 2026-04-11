use crate::error::StglmError;
use crate::fit::fit_problem;
use crate::input::{derive_class_count, derive_problem_dims, validate_fixed_problem_inputs, FixedProblemDims};
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::types::{
    FitOptions, FitOutput, PermutationBatchOutput, PermutationFitDiagnostics, ProblemDims,
};
use crate::workspace::PreparedProblemData;

#[derive(Debug)]
pub struct PreparedPermutationProblem {
    problem: PreparedProblemData,
    y: ColMajorMatrix,
    fixed_dims: FixedProblemDims,
    opts: FitOptions,
}

impl PreparedPermutationProblem {
    pub fn new(
        x: &ColMajorMatrix,
        c: &ColMajorTensor3,
        y: &ColMajorMatrix,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        let fixed_dims = validate_fixed_problem_inputs(x, c, y, opts)?;
        Ok(Self {
            problem: PreparedProblemData::new(x.clone(), c.clone())?,
            y: y.clone(),
            fixed_dims,
            opts,
        })
    }

    pub fn fit(&self, labels: &[i32]) -> Result<FitOutput, StglmError> {
        let dims = derive_problem_dims(self.fixed_dims, labels)?;
        fit_problem(&self.problem, labels, &self.y, dims, self.opts)
    }

    pub fn fit_many(
        &self,
        labelings: &[i32],
        permutation_count: usize,
    ) -> Result<PermutationBatchOutput, StglmError> {
        let expected_len = self
            .fixed_dims
            .n
            .checked_mul(permutation_count)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "labelings",
                expected: "non-overflowing permutation_count * n".to_string(),
                actual: format!("{} * {} overflows", permutation_count, self.fixed_dims.n),
            })?;
        if labelings.len() != expected_len {
            return Err(StglmError::ShapeMismatch {
                name: "labelings",
                expected: format!("{expected_len} labels for {permutation_count} relabelings"),
                actual: format!("{} labels", labelings.len()),
            });
        }

        let single_len = self
            .fixed_dims
            .n
            .checked_mul(self.fixed_dims.b)
            .and_then(|value| value.checked_mul(self.fixed_dims.v))
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "betas",
                expected: "non-overflowing n * b * v".to_string(),
                actual: format!(
                    "{} * {} * {} overflows",
                    self.fixed_dims.n, self.fixed_dims.b, self.fixed_dims.v
                ),
            })?;
        let total_len = single_len
            .checked_mul(permutation_count)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "betas",
                expected: "non-overflowing permutation_count * n * b * v".to_string(),
                actual: format!("{permutation_count} * {single_len} overflows"),
            })?;

        let mut betas = vec![f64::NAN; total_len];
        let mut diagnostics = Vec::with_capacity(permutation_count);

        for permutation_index in 0..permutation_count {
            let labels_start = permutation_index * self.fixed_dims.n;
            let labels_end = labels_start + self.fixed_dims.n;
            let labels = &labelings[labels_start..labels_end];
            let class_count = derive_class_count(labels)?;
            let dims = ProblemDims {
                t: self.fixed_dims.t,
                p: self.fixed_dims.p,
                n: self.fixed_dims.n,
                b: self.fixed_dims.b,
                k: class_count,
                v: self.fixed_dims.v,
            };

            let beta_start = permutation_index * single_len;
            let beta_end = beta_start + single_len;
            match fit_problem(&self.problem, labels, &self.y, dims, self.opts) {
                Ok(output) => {
                    betas[beta_start..beta_end].copy_from_slice(&output.betas);
                    diagnostics.push(PermutationFitDiagnostics {
                        invalid_trial_count: output.diagnostics.invalid_trial_count,
                        rank: output.diagnostics.rank,
                        rcond_estimate: output.diagnostics.rcond_estimate,
                        class_count,
                        error: None,
                    });
                }
                Err(err) => {
                    diagnostics.push(PermutationFitDiagnostics {
                        invalid_trial_count: 0,
                        rank: 0,
                        rcond_estimate: f64::NAN,
                        class_count,
                        error: Some(err.to_string()),
                    });
                }
            }
        }

        Ok(PermutationBatchOutput {
            betas,
            diagnostics,
            permutation_count,
            trial_count: self.fixed_dims.n,
            basis_count: self.fixed_dims.b,
            voxel_count: self.fixed_dims.v,
        })
    }

    pub fn trial_count(&self) -> usize {
        self.fixed_dims.n
    }

    pub fn basis_count(&self) -> usize {
        self.fixed_dims.b
    }

    pub fn voxel_count(&self) -> usize {
        self.fixed_dims.v
    }
}
