pub use crate::input::FitInputRef;

use crate::apply::{apply_workspace_into, apply_workspace_reduced_into_with_scratch};
use crate::error::StglmError;
use crate::matrix::{ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::scalar::{fit_scalar, fit_scalar_into};
use crate::scratch::ApplyScratch;
use crate::segmented_c::build_reduced_cache_matrices;
use crate::setup::build_workspace_for_problem;
use crate::timing::{enabled as timing_enabled, stglm_debug, TimingGuard};
use crate::types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
use crate::workspace::{ProblemData, WorkspaceProblem};

pub fn fit_class_lss<'a>(
    x: impl Into<ColMajorMatrixRef<'a>>,
    c: impl Into<ColMajorTensor3Ref<'a>>,
    labels: &[i32],
    y: impl Into<ColMajorMatrixRef<'a>>,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    let x = x.into();
    let c = c.into();
    let y = y.into();
    stglm_debug!(
        "fit_class_lss ENTRY  T={} P={} N={} B={} K={} V={} rank_tol={:.2e} chunk={}",
        dims.t,
        dims.p,
        dims.n,
        dims.b,
        dims.k,
        dims.v,
        opts.rank_tol,
        opts.voxel_chunk_size
    );
    stglm_debug!("  validating inputs...");
    let input = FitInputRef::new(x, c, labels, y, dims, opts)?;
    stglm_debug!("  input validation OK");
    stglm_debug!("  building ProblemData (flatten C)...");
    let problem = ProblemData::new(input.x(), input.c())?;
    stglm_debug!(
        "  ProblemData OK  c_flat={}x{}",
        problem.c_flat().rows(),
        problem.c_flat().cols()
    );
    fit_problem(
        &problem,
        input.labels(),
        input.y(),
        input.dims(),
        input.opts(),
    )
}

pub fn fit_class_lss_into<'a>(
    x: impl Into<ColMajorMatrixRef<'a>>,
    c: impl Into<ColMajorTensor3Ref<'a>>,
    labels: &'a [i32],
    y: impl Into<ColMajorMatrixRef<'a>>,
    dims: ProblemDims,
    opts: FitOptions,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    let input = FitInputRef::new(x, c, labels, y, dims, opts)?;
    let problem = ProblemData::new(input.x(), input.c())?;
    fit_problem_into(
        &problem,
        input.labels(),
        input.y(),
        input.dims(),
        input.opts(),
        out_betas,
    )
}

pub(crate) fn fit_problem<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    if dims.b == 1 {
        stglm_debug!("fit_problem: B=1 → scalar dispatch");
        return fit_scalar(problem, labels, y, dims, opts);
    }
    stglm_debug!(
        "fit_problem: B={} → block dispatch, allocating {} betas",
        dims.b,
        dims.n * dims.b * dims.v
    );
    let mut betas = vec![f64::NAN; dims.n * dims.b * dims.v];
    let diagnostics = fit_problem_into(problem, labels, y, dims, opts, &mut betas)?;
    Ok(FitOutput {
        betas,
        dims,
        diagnostics,
    })
}

pub(crate) fn fit_problem_into<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    opts: FitOptions,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    if dims.b == 1 {
        return fit_scalar_into(problem, labels, y, dims, opts, out_betas);
    }
    let total_timer = TimingGuard::start();
    let setup_timer = TimingGuard::start();
    let workspace = build_workspace_for_problem(problem, labels, dims, opts)?;
    if timing_enabled() {
        setup_timer.log(
            "setup",
            format!(
                "T={} N={} B={} K={} V={} voxel_chunk_size={} reduced={}",
                dims.t,
                dims.n,
                dims.b,
                dims.k,
                dims.v,
                opts.voxel_chunk_size,
                opts.use_reduced_apply
            ),
        );
    }
    let apply_timer = TimingGuard::start();
    let diagnostics = if opts.use_reduced_apply {
        let (xty, cty) = build_reduced_cache_matrices(problem, y, opts.voxel_chunk_size)?;
        let mut scratch = ApplyScratch::default();
        apply_workspace_reduced_into_with_scratch(
            &workspace,
            &xty,
            &cty,
            dims,
            opts.voxel_chunk_size,
            &mut scratch,
            out_betas,
        )?
    } else {
        apply_workspace_into(&workspace, y, dims, opts.voxel_chunk_size, out_betas)?
    };
    if timing_enabled() {
        apply_timer.log(
            "apply",
            format!(
                "voxel_count={} chunk_size={} reduced={}",
                dims.v, opts.voxel_chunk_size, opts.use_reduced_apply
            ),
        );
        total_timer.log(
            "total",
            format!("invalid_trial_count={}", diagnostics.invalid_trial_count),
        );
    }
    Ok(diagnostics)
}

#[cfg(test)]
mod tests {
    use super::fit_class_lss;
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::scalar::test_hooks::{
        reset_scalar_dispatch_count, scalar_dispatch_count, scalar_dispatch_lock,
    };
    use crate::segmented_c::{with_test_reduced_cty_strategy, ReducedCtyStrategy};
    use crate::types::{FitOptions, ProblemDims};

    #[test]
    fn dispatches_basis_one_inputs_to_scalar_path() {
        let _lock = scalar_dispatch_lock().lock().unwrap();
        reset_scalar_dispatch_count();

        let dims = ProblemDims {
            t: 3,
            p: 1,
            n: 2,
            b: 1,
            k: 1,
            v: 1,
        };
        let x = ColMajorMatrix::from_vec(3, 1, vec![1.0, 1.0, 1.0]).unwrap();
        let c = ColMajorTensor3::from_vec(3, 2, 1, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).unwrap();
        let y = ColMajorMatrix::from_vec(3, 1, vec![0.25, 0.5, 0.75]).unwrap();

        fit_class_lss(&x, &c, &[0, 0], &y, dims, FitOptions::default()).unwrap();

        assert_eq!(scalar_dispatch_count(), 1);
    }

    #[test]
    fn segmented_reduced_cache_matches_dense_block_fit() {
        let dims = ProblemDims {
            t: 8,
            p: 1,
            n: 4,
            b: 2,
            k: 2,
            v: 2,
        };
        let x = ColMajorMatrix::from_vec(8, 1, vec![1.0; 8]).unwrap();
        let c = ColMajorTensor3::from_vec(
            8,
            4,
            2,
            vec![
                1.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.4, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, //
                0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, //
                0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            8,
            2,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, //
                1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4,
            ],
        )
        .unwrap();
        let labels = [0, 1, 0, 1];
        let mut opts = FitOptions::default();
        opts.use_reduced_apply = true;

        let dense = with_test_reduced_cty_strategy(ReducedCtyStrategy::Dense, || {
            fit_class_lss(&x, &c, &labels, &y, dims, opts)
        })
        .unwrap();
        let segmented = with_test_reduced_cty_strategy(ReducedCtyStrategy::Segmented, || {
            fit_class_lss(&x, &c, &labels, &y, dims, opts)
        })
        .unwrap();

        assert_eq!(dense.diagnostics, segmented.diagnostics);
        for (lhs, rhs) in dense.betas.iter().zip(segmented.betas.iter()) {
            assert!((lhs - rhs).abs() <= 1e-8, "{lhs} != {rhs}");
        }
    }
}
