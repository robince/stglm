use std::path::{Path, PathBuf};

use crate::error::StglmError;
use crate::fit::fit_problem;
use crate::input::{
    derive_class_count, derive_problem_dims, validate_fixed_problem_inputs, FixedProblemDims,
};
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::npy::NpyWriter;
use crate::types::{
    FitOptions, FitOutput, PermutationBatchOutput, PermutationFitDiagnostics, PermutationNpyOutput,
    ProblemDims, STGLM_STATUS_INTERNAL_ERROR, STGLM_STATUS_INVALID_INPUT,
    STGLM_STATUS_INVALID_LABEL, STGLM_STATUS_INVALID_OPTION, STGLM_STATUS_NONFINITE_INPUT,
    STGLM_STATUS_OK, STGLM_STATUS_SHAPE_MISMATCH,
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
        x: ColMajorMatrix,
        c: ColMajorTensor3,
        y: ColMajorMatrix,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        let fixed_dims = validate_fixed_problem_inputs(&x, &c, &y, opts)?;
        Ok(Self {
            problem: PreparedProblemData::new(x, c)?,
            y,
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
        let single_len = self.single_beta_len()?;
        let mut sink = BatchSink::Memory(MemoryBatchSink::new(permutation_count, single_len)?);
        self.fit_many_into(labelings, permutation_count, &mut sink)?;
        match sink {
            BatchSink::Memory(sink) => Ok(sink.finish(
                permutation_count,
                self.fixed_dims.n,
                self.fixed_dims.b,
                self.fixed_dims.v,
            )),
            BatchSink::Npy(_) => unreachable!(),
        }
    }

    pub fn fit_many_to_npy<P: AsRef<Path>>(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        path: P,
    ) -> Result<PermutationNpyOutput, StglmError> {
        let single_len = self.single_beta_len()?;
        let mut sink = BatchSink::Npy(NpyBatchSink::new(
            path.as_ref(),
            permutation_count,
            self.fixed_dims.v,
            self.fixed_dims.b,
            self.fixed_dims.n,
            single_len,
        )?);
        if let Err(err) = self.fit_many_into(labelings, permutation_count, &mut sink) {
            if let BatchSink::Npy(npy_sink) = sink {
                npy_sink.cleanup();
            }
            return Err(err);
        }
        match sink {
            BatchSink::Npy(mut sink) => sink.finish(
                permutation_count,
                self.fixed_dims.n,
                self.fixed_dims.b,
                self.fixed_dims.v,
            ),
            BatchSink::Memory(_) => unreachable!(),
        }
    }

    fn fit_many_into(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        sink: &mut BatchSink,
    ) -> Result<(), StglmError> {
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

        let single_len = self.single_beta_len()?;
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

            match fit_problem(&self.problem, labels, &self.y, dims, self.opts) {
                Ok(output) => sink.write_success(
                    permutation_index,
                    beta_start,
                    &output.betas,
                    PermutationFitDiagnostics {
                        invalid_trial_count: output.diagnostics.invalid_trial_count,
                        rank: output.diagnostics.rank,
                        rcond_estimate: output.diagnostics.rcond_estimate,
                        class_count,
                        status: STGLM_STATUS_OK,
                        error: None,
                    },
                )?,
                Err(err) => sink.write_failure(
                    permutation_index,
                    beta_start,
                    PermutationFitDiagnostics {
                        invalid_trial_count: 0,
                        rank: 0,
                        rcond_estimate: f64::NAN,
                        class_count,
                        status: status_code_for_error(&err),
                        error: Some(err.to_string()),
                    },
                )?,
            }
        }

        Ok(())
    }

    fn single_beta_len(&self) -> Result<usize, StglmError> {
        self.fixed_dims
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

enum BatchSink {
    Memory(MemoryBatchSink),
    Npy(NpyBatchSink),
}

impl BatchSink {
    fn write_success(
        &mut self,
        permutation_index: usize,
        beta_start: usize,
        betas: &[f64],
        diag: PermutationFitDiagnostics,
    ) -> Result<(), StglmError> {
        match self {
            Self::Memory(sink) => {
                sink.write_success(beta_start, betas, diag);
                Ok(())
            }
            Self::Npy(sink) => sink.write_success(permutation_index, beta_start, betas, diag),
        }
    }

    fn write_failure(
        &mut self,
        permutation_index: usize,
        beta_start: usize,
        diag: PermutationFitDiagnostics,
    ) -> Result<(), StglmError> {
        match self {
            Self::Memory(sink) => {
                sink.write_failure(diag);
                Ok(())
            }
            Self::Npy(sink) => sink.write_failure(permutation_index, beta_start, diag),
        }
    }
}

struct MemoryBatchSink {
    betas: Vec<f64>,
    diagnostics: Vec<PermutationFitDiagnostics>,
}

impl MemoryBatchSink {
    fn new(permutation_count: usize, single_len: usize) -> Result<Self, StglmError> {
        let total_len =
            single_len
                .checked_mul(permutation_count)
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "betas",
                    expected: "non-overflowing permutation_count * n * b * v".to_string(),
                    actual: format!("{permutation_count} * {single_len} overflows"),
                })?;
        Ok(Self {
            betas: vec![f64::NAN; total_len],
            diagnostics: Vec::with_capacity(permutation_count),
        })
    }

    fn write_success(&mut self, beta_start: usize, betas: &[f64], diag: PermutationFitDiagnostics) {
        let beta_end = beta_start + betas.len();
        self.betas[beta_start..beta_end].copy_from_slice(betas);
        self.diagnostics.push(diag);
    }

    fn write_failure(&mut self, diag: PermutationFitDiagnostics) {
        self.diagnostics.push(diag);
    }

    fn finish(
        self,
        permutation_count: usize,
        trial_count: usize,
        basis_count: usize,
        voxel_count: usize,
    ) -> PermutationBatchOutput {
        PermutationBatchOutput {
            betas: self.betas,
            diagnostics: self.diagnostics,
            permutation_count,
            trial_count,
            basis_count,
            voxel_count,
        }
    }
}

struct NpyBatchSink {
    path: PathBuf,
    diagnostics_path: PathBuf,
    beta_writer: NpyWriter,
    diagnostics_writer: NpyWriter,
    nan_slab: Option<Vec<f64>>,
    single_len: usize,
}

impl NpyBatchSink {
    fn new(
        path: &Path,
        permutation_count: usize,
        voxel_count: usize,
        basis_count: usize,
        trial_count: usize,
        single_len: usize,
    ) -> Result<Self, StglmError> {
        let diagnostics_path = diagnostics_path_for(path);
        let beta_writer = NpyWriter::create_f64(
            path,
            &[permutation_count, voxel_count, basis_count, trial_count],
        )?;
        let diagnostics_writer = NpyWriter::create_f64(&diagnostics_path, &[permutation_count, 5])?;
        Ok(Self {
            path: path.to_path_buf(),
            diagnostics_path,
            beta_writer,
            diagnostics_writer,
            nan_slab: None,
            single_len,
        })
    }

    fn write_success(
        &mut self,
        permutation_index: usize,
        beta_start: usize,
        betas: &[f64],
        diag: PermutationFitDiagnostics,
    ) -> Result<(), StglmError> {
        self.beta_writer.write_f64_values(beta_start, betas)?;
        self.write_diag_row(permutation_index, &diag)
    }

    fn write_failure(
        &mut self,
        permutation_index: usize,
        beta_start: usize,
        diag: PermutationFitDiagnostics,
    ) -> Result<(), StglmError> {
        let Self {
            beta_writer,
            nan_slab,
            single_len,
            ..
        } = self;
        let nan_slab = nan_slab.get_or_insert_with(|| vec![f64::NAN; *single_len]);
        beta_writer.write_f64_values(beta_start, nan_slab)?;
        self.write_diag_row(permutation_index, &diag)
    }

    fn finish(
        &mut self,
        permutation_count: usize,
        trial_count: usize,
        basis_count: usize,
        voxel_count: usize,
    ) -> Result<PermutationNpyOutput, StglmError> {
        self.beta_writer.flush()?;
        self.diagnostics_writer.flush()?;
        Ok(PermutationNpyOutput {
            path: self.path.clone(),
            diagnostics_path: self.diagnostics_path.clone(),
            permutation_count,
            trial_count,
            basis_count,
            voxel_count,
            dtype: "float64",
            fortran_order: false,
        })
    }

    fn cleanup(self) {
        let Self {
            path,
            diagnostics_path,
            beta_writer,
            diagnostics_writer,
            ..
        } = self;
        drop(beta_writer);
        drop(diagnostics_writer);
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_file(diagnostics_path);
    }

    fn write_diag_row(
        &mut self,
        permutation_index: usize,
        diag: &PermutationFitDiagnostics,
    ) -> Result<(), StglmError> {
        let row = [
            diag.status as f64,
            diag.invalid_trial_count as f64,
            diag.rank as f64,
            diag.rcond_estimate,
            diag.class_count as f64,
        ];
        self.diagnostics_writer
            .write_f64_values(permutation_index * row.len(), &row)
    }
}

fn diagnostics_path_for(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "permutation_output.npy".to_string());
    let diagnostics_name = if let Some(stem) = file_name.strip_suffix(".npy") {
        format!("{stem}.status.npy")
    } else {
        format!("{file_name}.status.npy")
    };
    match path.parent() {
        Some(parent) => parent.join(diagnostics_name),
        None => PathBuf::from(diagnostics_name),
    }
}

fn status_code_for_error(err: &StglmError) -> i32 {
    match err {
        StglmError::ShapeMismatch { .. } => STGLM_STATUS_SHAPE_MISMATCH,
        StglmError::InvalidLabel { .. } => STGLM_STATUS_INVALID_LABEL,
        StglmError::NonFinite { .. } => STGLM_STATUS_NONFINITE_INPUT,
        StglmError::InvalidOption { .. } => STGLM_STATUS_INVALID_OPTION,
        StglmError::Io { .. } => STGLM_STATUS_INVALID_INPUT,
        StglmError::Scaffolding => STGLM_STATUS_INTERNAL_ERROR,
    }
}
