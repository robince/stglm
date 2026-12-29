use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

use crate::apply::apply_workspace_reduced_into_with_scratch;
use crate::error::StglmError;
use crate::input::{derive_class_count, validate_fixed_problem_inputs, FixedProblemDims};
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::npy::NpyWriter;
use crate::scratch::FitScratch;
use crate::segmented_c::build_reduced_cache_matrices;
use crate::setup::{build_workspace_for_problem_in_scratch, PermutationProducts};
use crate::types::{
    FitOptions, PermutationBatchOptions, PermutationBatchOutput, PermutationFitDiagnostics,
    PermutationNpyOutput, ProblemDims, STGLM_STATUS_INTERNAL_ERROR, STGLM_STATUS_INVALID_INPUT,
    STGLM_STATUS_INVALID_LABEL, STGLM_STATUS_INVALID_OPTION, STGLM_STATUS_NONFINITE_INPUT,
    STGLM_STATUS_OK, STGLM_STATUS_SHAPE_MISMATCH,
};
use crate::workspace::PreparedProblemData;

static OPENBLAS_THREAD_GUARD: Mutex<()> = Mutex::new(());

#[cfg(stglm_has_openblas)]
unsafe extern "C" {
    fn openblas_get_num_threads() -> c_int;
    fn openblas_set_num_threads(num_threads: c_int);
}

#[derive(Debug)]
pub struct PreparedPermutationProblem<'a> {
    problem: PreparedProblemData<'a>,
    products: Option<PermutationProducts>,
    xty: ColMajorMatrix,
    cty: ColMajorMatrix,
    fixed_dims: FixedProblemDims,
    opts: FitOptions,
    scratch: Mutex<FitScratch>,
}

#[derive(Clone, Copy, Debug)]
struct ResolvedBatchOptions {
    num_threads: usize,
    block_size: usize,
}

#[derive(Clone, Copy, Debug)]
struct PermutationRange {
    start: usize,
    end: usize,
}

struct OpenBlasGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    #[cfg_attr(not(stglm_has_openblas), allow(dead_code))]
    previous: c_int,
}

impl OpenBlasGuard {
    fn acquire(num_threads: usize) -> Result<Option<Self>, StglmError> {
        if num_threads <= 1 {
            return Ok(None);
        }

        let lock = OPENBLAS_THREAD_GUARD
            .lock()
            .map_err(|_| StglmError::InvalidOption {
                name: "num_threads",
                reason: "OpenBLAS thread guard is poisoned".to_string(),
            })?;
        #[cfg(stglm_has_openblas)]
        let previous = unsafe { openblas_get_num_threads() };
        #[cfg(not(stglm_has_openblas))]
        let previous = 1;
        #[cfg(stglm_has_openblas)]
        unsafe {
            openblas_set_num_threads(1);
        }
        Ok(Some(Self {
            _lock: lock,
            previous,
        }))
    }
}

impl Drop for OpenBlasGuard {
    fn drop(&mut self) {
        #[cfg(stglm_has_openblas)]
        unsafe {
            openblas_set_num_threads(self.previous);
        }
    }
}

impl<'a> PreparedPermutationProblem<'a> {
    pub fn new(
        x: impl Into<ColMajorMatrixRef<'a>>,
        c: impl Into<ColMajorTensor3Ref<'a>>,
        y: impl Into<ColMajorMatrixRef<'a>>,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        let x = x.into();
        let c = c.into();
        let y = y.into();
        let fixed_dims = validate_fixed_problem_inputs(x, c, y, opts)?;
        let problem = PreparedProblemData::new(x, c)?;
        let (xty, cty) = build_reduced_cache_matrices(&problem, y, opts.voxel_chunk_size)?;
        let products = PermutationProducts::prepare(x, c, &xty, &cty, opts)?;
        Ok(Self {
            products,
            problem,
            xty,
            cty,
            fixed_dims,
            opts,
            scratch: Mutex::new(FitScratch::default()),
        })
    }

    pub fn fit(&self, labels: &[i32]) -> Result<crate::types::FitOutput, StglmError> {
        let dims = crate::input::derive_problem_dims(self.fixed_dims, labels)?;
        let mut betas = vec![f64::NAN; self.single_beta_len()?];
        let mut scratch = self.scratch.lock().map_err(|_| StglmError::InvalidOption {
            name: "prepared_permutation_problem",
            reason: "scratch workspace mutex is poisoned".to_string(),
        })?;
        let diagnostics = self.fit_reduced_into(labels, dims, &mut scratch, &mut betas)?;
        Ok(crate::types::FitOutput {
            betas,
            dims,
            diagnostics,
        })
    }

    pub fn fit_into(
        &self,
        labels: &[i32],
        out_betas: &mut [f64],
    ) -> Result<crate::types::FitDiagnostics, StglmError> {
        let dims = crate::input::derive_problem_dims(self.fixed_dims, labels)?;
        let mut scratch = self.scratch.lock().map_err(|_| StglmError::InvalidOption {
            name: "prepared_permutation_problem",
            reason: "scratch workspace mutex is poisoned".to_string(),
        })?;
        self.fit_reduced_into(labels, dims, &mut scratch, out_betas)
    }

    pub fn fit_many(
        &self,
        labelings: &[i32],
        permutation_count: usize,
    ) -> Result<PermutationBatchOutput, StglmError> {
        self.fit_many_with_options(
            labelings,
            permutation_count,
            PermutationBatchOptions::default(),
        )
    }

    pub fn fit_many_with_options(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        options: PermutationBatchOptions,
    ) -> Result<PermutationBatchOutput, StglmError> {
        let batch = self.prepare_batch(labelings, permutation_count, options)?;
        let total_len = batch
            .single_len
            .checked_mul(permutation_count)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "betas",
                expected: "non-overflowing permutation_count * n * b * v".to_string(),
                actual: format!("{permutation_count} * {} overflows", batch.single_len),
            })?;
        // Successful fits write every slot, including NaNs for invalid trials.
        // Failed fits fill their whole slot with NaNs in fit_one.
        let mut betas = vec![0.0; total_len];
        let mut diagnostics = vec![PermutationFitDiagnostics::default(); permutation_count];
        self.fit_memory_batch(&batch, &mut betas, &mut diagnostics)?;

        Ok(PermutationBatchOutput {
            betas,
            diagnostics,
            permutation_count,
            trial_count: self.fixed_dims.n,
            basis_count: self.fixed_dims.b,
            voxel_count: self.fixed_dims.v,
        })
    }

    pub fn fit_many_into_with_options(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        out_betas: &mut [f64],
        out_diags: &mut [PermutationFitDiagnostics],
        options: PermutationBatchOptions,
    ) -> Result<(), StglmError> {
        let batch = self.prepare_batch(labelings, permutation_count, options)?;
        let expected_len = batch
            .single_len
            .checked_mul(permutation_count)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "betas",
                expected: "non-overflowing single_len * permutation_count".to_string(),
                actual: format!("{} * {} overflows", batch.single_len, permutation_count),
            })?;
        if out_betas.len() != expected_len {
            return Err(StglmError::ShapeMismatch {
                name: "betas",
                expected: format!("{expected_len} values"),
                actual: format!("{} values", out_betas.len()),
            });
        }
        if out_diags.len() != permutation_count {
            return Err(StglmError::ShapeMismatch {
                name: "diagnostics",
                expected: format!("{permutation_count} values"),
                actual: format!("{} values", out_diags.len()),
            });
        }
        self.fit_memory_batch(&batch, out_betas, out_diags)
    }

    fn fit_memory_batch(
        &self,
        batch: &PreparedBatch<'_>,
        out_betas: &mut [f64],
        out_diags: &mut [PermutationFitDiagnostics],
    ) -> Result<(), StglmError> {
        if batch.options.num_threads == 1 {
            self.fit_memory_range(batch, 0, out_betas, out_diags);
            return Ok(());
        }
        let chunk_len = batch
            .single_len
            .checked_mul(batch.options.block_size)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "betas",
                expected: "non-overflowing single_len * block_size".to_string(),
                actual: format!(
                    "{} * {} overflows",
                    batch.single_len, batch.options.block_size
                ),
            })?;

        self.run_with_options(batch.options, || {
            out_betas
                .par_chunks_mut(chunk_len.max(1))
                .zip(out_diags.par_chunks_mut(batch.options.block_size.max(1)))
                .enumerate()
                .for_each(|(chunk_index, (beta_chunk, diag_chunk))| {
                    let start = chunk_index * batch.options.block_size;
                    self.fit_memory_range(batch, start, beta_chunk, diag_chunk);
                });
            Ok(())
        })
    }

    pub fn fit_many_to_npy<P: AsRef<Path>>(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        path: P,
    ) -> Result<PermutationNpyOutput, StglmError> {
        self.fit_many_to_npy_with_options(
            labelings,
            permutation_count,
            path,
            PermutationBatchOptions::default(),
        )
    }

    pub fn fit_many_to_npy_with_options<P: AsRef<Path>>(
        &self,
        labelings: &[i32],
        permutation_count: usize,
        path: P,
        options: PermutationBatchOptions,
    ) -> Result<PermutationNpyOutput, StglmError> {
        let batch = self.prepare_batch(labelings, permutation_count, options)?;
        let sink = NpyBatchSink::new(
            path.as_ref(),
            permutation_count,
            self.fixed_dims.v,
            self.fixed_dims.b,
            self.fixed_dims.n,
        )?;

        let result = self.run_with_options(batch.options, || {
            let ranges = build_ranges(permutation_count, batch.options.block_size);
            if batch.options.num_threads == 1 {
                for range in ranges {
                    sink.write_range(self, &batch, range)?;
                }
                return Ok(());
            }

            ranges
                .into_par_iter()
                .try_for_each(|range| sink.write_range(self, &batch, range))
        });

        match result {
            Ok(()) => sink.finish(
                permutation_count,
                self.fixed_dims.n,
                self.fixed_dims.b,
                self.fixed_dims.v,
            ),
            Err(err) => {
                sink.cleanup_temporary();
                Err(err)
            }
        }
    }

    fn prepare_batch<'b>(
        &self,
        labelings: &'b [i32],
        permutation_count: usize,
        options: PermutationBatchOptions,
    ) -> Result<PreparedBatch<'b>, StglmError> {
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
        let resolved = resolve_batch_options(options, permutation_count, single_len)?;
        let class_counts = collect_class_counts(labelings, permutation_count, self.fixed_dims.n)?;
        Ok(PreparedBatch {
            labelings,
            class_counts,
            permutation_count,
            trial_count: self.fixed_dims.n,
            single_len,
            options: resolved,
        })
    }

    fn run_with_options<F>(&self, options: ResolvedBatchOptions, work: F) -> Result<(), StglmError>
    where
        F: FnOnce() -> Result<(), StglmError> + Send,
    {
        let _blas_guard = OpenBlasGuard::acquire(options.num_threads)?;
        if options.num_threads == 1 {
            return work();
        }

        let pool = ThreadPoolBuilder::new()
            .num_threads(options.num_threads)
            .build()
            .map_err(|err| StglmError::InvalidOption {
                name: "num_threads",
                reason: format!("failed to build thread pool: {err}"),
            })?;
        pool.install(work)
    }

    fn fit_memory_range(
        &self,
        batch: &PreparedBatch<'_>,
        start: usize,
        beta_chunk: &mut [f64],
        diag_chunk: &mut [PermutationFitDiagnostics],
    ) {
        let mut scratch = FitScratch::default();
        for (local_index, diag_slot) in diag_chunk.iter_mut().enumerate() {
            let permutation_index = start + local_index;
            if permutation_index >= batch.permutation_count {
                break;
            }
            let beta_start = local_index * batch.single_len;
            let beta_end = beta_start + batch.single_len;
            let beta_out = &mut beta_chunk[beta_start..beta_end];
            *diag_slot = self.fit_one(
                batch.labels(permutation_index),
                batch.class_counts[permutation_index],
                &mut scratch,
                beta_out,
            );
        }
    }

    fn fit_one(
        &self,
        labels: &[i32],
        class_count: usize,
        scratch: &mut FitScratch,
        out_betas: &mut [f64],
    ) -> PermutationFitDiagnostics {
        let dims = ProblemDims {
            t: self.fixed_dims.t,
            p: self.fixed_dims.p,
            n: self.fixed_dims.n,
            b: self.fixed_dims.b,
            k: class_count,
            v: self.fixed_dims.v,
        };

        match self.fit_batch_item(labels, dims, scratch, out_betas) {
            Ok(diagnostics) => PermutationFitDiagnostics {
                invalid_trial_count: diagnostics.invalid_trial_count,
                rank: diagnostics.rank,
                rcond_estimate: diagnostics.rcond_estimate,
                class_count,
                status: STGLM_STATUS_OK,
                error: None,
            },
            Err(err) => {
                // The caller's buffer may hold stale or partially written
                // values, so a failed permutation overwrites its whole slot.
                out_betas.fill(f64::NAN);
                PermutationFitDiagnostics {
                    invalid_trial_count: 0,
                    rank: 0,
                    rcond_estimate: f64::NAN,
                    class_count,
                    status: status_code_for_error(&err),
                    error: Some(err.to_string()),
                }
            }
        }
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

    fn fit_batch_item(
        &self,
        labels: &[i32],
        dims: ProblemDims,
        scratch: &mut FitScratch,
        out_betas: &mut [f64],
    ) -> Result<crate::types::FitDiagnostics, StglmError> {
        if let Some(products) = &self.products {
            if let Some(workspace) =
                products.workspace(labels, dims, self.opts, &mut scratch.setup)?
            {
                return apply_workspace_reduced_into_with_scratch(
                    &workspace,
                    &products.empty_xty,
                    &products.cross,
                    ProblemDims { p: 0, ..dims },
                    self.opts.voxel_chunk_size,
                    &mut scratch.apply,
                    out_betas,
                );
            }
        }
        self.fit_reduced_into(labels, dims, scratch, out_betas)
    }

    fn fit_reduced_into(
        &self,
        labels: &[i32],
        dims: ProblemDims,
        scratch: &mut FitScratch,
        out_betas: &mut [f64],
    ) -> Result<crate::types::FitDiagnostics, StglmError> {
        let mut setup_opts = self.opts;
        setup_opts.use_reduced_apply = true;
        let workspace = build_workspace_for_problem_in_scratch(
            &self.problem,
            labels,
            dims,
            setup_opts,
            &mut scratch.setup,
        )?;
        apply_workspace_reduced_into_with_scratch(
            &workspace,
            &self.xty,
            &self.cty,
            dims,
            self.opts.voxel_chunk_size,
            &mut scratch.apply,
            out_betas,
        )
    }
}

struct PreparedBatch<'a> {
    labelings: &'a [i32],
    class_counts: Vec<usize>,
    permutation_count: usize,
    trial_count: usize,
    single_len: usize,
    options: ResolvedBatchOptions,
}

impl PreparedBatch<'_> {
    fn labels(&self, permutation_index: usize) -> &[i32] {
        let start = permutation_index * self.trial_count;
        &self.labelings[start..start + self.trial_count]
    }
}

struct NpyBatchSink {
    path: PathBuf,
    diagnostics_path: PathBuf,
    temp_path: PathBuf,
    temp_diagnostics_path: PathBuf,
    beta_payload_offset: u64,
    diagnostics_payload_offset: u64,
}

const _: fn() = || {
    fn assert_sync<T: Sync>() {}
    assert_sync::<NpyBatchSink>();
};

impl NpyBatchSink {
    fn new(
        path: &Path,
        permutation_count: usize,
        voxel_count: usize,
        basis_count: usize,
        trial_count: usize,
    ) -> Result<Self, StglmError> {
        let diagnostics_path = diagnostics_path_for(path);
        let temp_path = temporary_output_path(path);
        let temp_diagnostics_path = temporary_output_path(&diagnostics_path);

        let beta_writer = NpyWriter::create_f64(
            &temp_path,
            &[permutation_count, voxel_count, basis_count, trial_count],
        )?;
        let beta_payload_offset = beta_writer.payload_offset();
        drop(beta_writer);

        let diagnostics_writer =
            match NpyWriter::create_f64(&temp_diagnostics_path, &[permutation_count, 5]) {
                Ok(writer) => writer,
                Err(err) => {
                    let _ = std::fs::remove_file(&temp_path);
                    return Err(err);
                }
            };
        let diagnostics_payload_offset = diagnostics_writer.payload_offset();
        drop(diagnostics_writer);

        Ok(Self {
            path: path.to_path_buf(),
            diagnostics_path,
            temp_path,
            temp_diagnostics_path,
            beta_payload_offset,
            diagnostics_payload_offset,
        })
    }

    fn write_range(
        &self,
        prepared: &PreparedPermutationProblem,
        batch: &PreparedBatch<'_>,
        range: PermutationRange,
    ) -> Result<(), StglmError> {
        // Each worker opens independent file descriptors and only writes its
        // assigned contiguous range, so no two workers share a file offset or
        // target byte range.
        let mut beta_writer = NpyWriter::reopen(&self.temp_path, self.beta_payload_offset)?;
        let mut diagnostics_writer =
            NpyWriter::reopen(&self.temp_diagnostics_path, self.diagnostics_payload_offset)?;
        let mut betas = vec![f64::NAN; batch.single_len];
        let mut nan_slab: Option<Vec<f64>> = None;
        let mut scratch = FitScratch::default();

        for permutation_index in range.start..range.end {
            let labels = batch.labels(permutation_index);
            let beta_offset = permutation_index
                .checked_mul(batch.single_len)
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "npy write",
                    expected: "non-overflowing permutation_index * single_len".to_string(),
                    actual: format!("{permutation_index} * {} overflows", batch.single_len),
                })?;
            let diag = prepared.fit_one(
                labels,
                batch.class_counts[permutation_index],
                &mut scratch,
                &mut betas,
            );
            if diag.status == STGLM_STATUS_OK {
                beta_writer.write_f64_values(beta_offset, &betas)?;
                write_diag_row(&mut diagnostics_writer, permutation_index, &diag)?;
            } else {
                let nan_slab = nan_slab.get_or_insert_with(|| vec![f64::NAN; batch.single_len]);
                beta_writer.write_f64_values(beta_offset, nan_slab)?;
                write_diag_row(&mut diagnostics_writer, permutation_index, &diag)?;
            }
        }

        beta_writer.flush()?;
        diagnostics_writer.flush()?;
        Ok(())
    }

    fn finish(
        &self,
        permutation_count: usize,
        trial_count: usize,
        basis_count: usize,
        voxel_count: usize,
    ) -> Result<PermutationNpyOutput, StglmError> {
        replace_file(&self.temp_path, &self.path)?;
        if let Err(err) = replace_file(&self.temp_diagnostics_path, &self.diagnostics_path) {
            let _ = std::fs::remove_file(&self.path);
            let _ = std::fs::remove_file(&self.diagnostics_path);
            return Err(err);
        }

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

    fn cleanup_temporary(&self) {
        let _ = std::fs::remove_file(&self.temp_path);
        let _ = std::fs::remove_file(&self.temp_diagnostics_path);
    }
}

fn collect_class_counts(
    labelings: &[i32],
    permutation_count: usize,
    trial_count: usize,
) -> Result<Vec<usize>, StglmError> {
    let mut class_counts = Vec::with_capacity(permutation_count);
    for permutation_index in 0..permutation_count {
        let start = permutation_index * trial_count;
        let end = start + trial_count;
        class_counts.push(derive_class_count(&labelings[start..end])?);
    }
    Ok(class_counts)
}

fn resolve_batch_options(
    options: PermutationBatchOptions,
    permutation_count: usize,
    single_len: usize,
) -> Result<ResolvedBatchOptions, StglmError> {
    let max_threads = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1);
    let num_threads = match options.num_threads {
        Some(0) => {
            return Err(StglmError::InvalidOption {
                name: "num_threads",
                reason: "expected value > 0, got 0".to_string(),
            })
        }
        Some(value) => value,
        None => max_threads,
    }
    .min(permutation_count.max(1));

    let block_size = match options.block_size {
        Some(0) => {
            return Err(StglmError::InvalidOption {
                name: "block_size",
                reason: "expected value > 0, got 0".to_string(),
            })
        }
        Some(value) => value.min(permutation_count.max(1)),
        None => auto_block_size(permutation_count, num_threads, single_len),
    };

    Ok(ResolvedBatchOptions {
        num_threads,
        block_size,
    })
}

fn auto_block_size(permutation_count: usize, num_threads: usize, single_len: usize) -> usize {
    if permutation_count == 0 {
        return 1;
    }

    let target_blocks = (4 * num_threads).max(1);
    let base_block_size = permutation_count.div_ceil(target_blocks);
    let beta_bytes_per_perm = 8usize.saturating_mul(single_len);
    // These v1 constants match the batch-plan heuristic: keep blocks larger
    // when each permutation writes little data, and smaller when each
    // permutation writes medium or large slabs.
    let tuned_block_size = if beta_bytes_per_perm <= 256 * 1024 {
        base_block_size.max(64)
    } else if beta_bytes_per_perm <= 4 * 1024 * 1024 {
        base_block_size.max(16)
    } else {
        base_block_size.max(4)
    };
    tuned_block_size.clamp(1, permutation_count.min(64))
}

fn build_ranges(permutation_count: usize, block_size: usize) -> Vec<PermutationRange> {
    if permutation_count == 0 {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let mut start = 0;
    while start < permutation_count {
        let end = (start + block_size).min(permutation_count);
        ranges.push(PermutationRange { start, end });
        start = end;
    }
    ranges
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::PreparedPermutationProblem;
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::segmented_c::{with_test_reduced_cty_strategy, ReducedCtyStrategy};
    use crate::types::FitOptions;

    #[test]
    fn cached_workspace_falls_back_for_dependent_class_sums() {
        let x = ColMajorMatrix::from_vec(8, 1, vec![1.0; 8]).unwrap();
        let mut c = ColMajorTensor3::zeros(8, 4, 1).unwrap();
        for (trial, row) in [0, 1, 0, 1].into_iter().enumerate() {
            c.as_mut_slice()[trial * 8 + row] = 1.0;
        }
        let prepared = PreparedPermutationProblem::new(&x, &c, &x, FitOptions::default()).unwrap();
        let products = prepared.products.as_ref().unwrap();
        let mut scratch = crate::scratch::SetupScratch::default();
        for (labels, cached) in [([0, 1, 0, 1], true), ([0, 0, 1, 1], false)] {
            let dims = crate::input::derive_problem_dims(prepared.fixed_dims, &labels).unwrap();
            let workspace = products
                .workspace(&labels, dims, prepared.opts, &mut scratch)
                .unwrap();
            assert_eq!(workspace.is_some(), cached);
        }
    }

    #[test]
    fn segmented_prepare_matches_dense_prepare() {
        let x = ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]).unwrap();
        let c = ColMajorTensor3::from_vec(
            6,
            4,
            1,
            vec![
                1.0, 0.2, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.3, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.2, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.1, 0.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            6,
            2,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, //
                1.0, 0.9, 0.8, 0.7, 0.6, 0.5,
            ],
        )
        .unwrap();
        let labels = [0, 1, 0, 1];

        let dense = with_test_reduced_cty_strategy(ReducedCtyStrategy::Dense, || {
            PreparedPermutationProblem::new(&x, &c, &y, FitOptions::default())
        })
        .unwrap();
        let segmented = with_test_reduced_cty_strategy(ReducedCtyStrategy::Segmented, || {
            PreparedPermutationProblem::new(&x, &c, &y, FitOptions::default())
        })
        .unwrap();

        let dense_fit = dense.fit(&labels).unwrap();
        let segmented_fit = segmented.fit(&labels).unwrap();

        assert_eq!(dense_fit.dims, segmented_fit.dims);
        assert_eq!(dense_fit.diagnostics, segmented_fit.diagnostics);
        for (lhs, rhs) in dense_fit.betas.iter().zip(segmented_fit.betas.iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
        }
    }
}

fn write_diag_row(
    writer: &mut NpyWriter,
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
    writer.write_f64_values(permutation_index * row.len(), &row)
}

fn temporary_output_path(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|value| value.to_string_lossy().into_owned())
        .unwrap_or_else(|| "permutation_output.npy".to_string());
    match path.parent() {
        Some(parent) => parent.join(format!("{file_name}.tmp")),
        None => PathBuf::from(format!("{file_name}.tmp")),
    }
}

fn replace_file(source: &Path, target: &Path) -> Result<(), StglmError> {
    if std::fs::rename(source, target).is_ok() {
        return Ok(());
    }
    if target.exists() {
        std::fs::remove_file(target).map_err(|err| StglmError::Io {
            path: target.display().to_string(),
            reason: err.to_string(),
        })?;
    }
    std::fs::rename(source, target).map_err(|err| StglmError::Io {
        path: target.display().to_string(),
        reason: err.to_string(),
    })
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
