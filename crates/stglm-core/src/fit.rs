pub use crate::input::FitInputRef;

use crate::apply::{apply_workspace_into, apply_workspace_into_with_scratch};
use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::scalar::{fit_scalar, fit_scalar_into};
use crate::scratch::FitScratch;
use crate::setup::{build_workspace_for_problem, build_workspace_for_problem_in_scratch};
use crate::timing::{enabled as timing_enabled, stglm_debug, TimingGuard};
use crate::types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
use crate::workspace::{ProblemData, WorkspaceProblem};

pub fn fit_class_lss(
    x: &ColMajorMatrix,
    c: &ColMajorTensor3,
    labels: &[i32],
    y: &ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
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

pub(crate) fn fit_problem<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: &ColMajorMatrix,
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
    y: &ColMajorMatrix,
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
                "T={} N={} B={} K={} V={} voxel_chunk_size={}",
                dims.t, dims.n, dims.b, dims.k, dims.v, opts.voxel_chunk_size
            ),
        );
    }
    let apply_timer = TimingGuard::start();
    let diagnostics = apply_workspace_into(&workspace, y, dims, opts.voxel_chunk_size, out_betas)?;
    if timing_enabled() {
        apply_timer.log(
            "apply",
            format!(
                "voxel_count={} chunk_size={}",
                dims.v, opts.voxel_chunk_size
            ),
        );
        total_timer.log(
            "total",
            format!("invalid_trial_count={}", diagnostics.invalid_trial_count),
        );
    }
    Ok(diagnostics)
}

pub(crate) fn fit_problem_into_with_scratch<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: &ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
    scratch: &mut FitScratch,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    let total_timer = TimingGuard::start();
    let setup_timer = TimingGuard::start();
    let workspace =
        build_workspace_for_problem_in_scratch(problem, labels, dims, opts, &mut scratch.setup)?;
    if timing_enabled() {
        setup_timer.log(
            "setup",
            format!(
                "T={} N={} B={} K={} V={} voxel_chunk_size={}",
                dims.t, dims.n, dims.b, dims.k, dims.v, opts.voxel_chunk_size
            ),
        );
    }
    let apply_timer = TimingGuard::start();
    let diagnostics = apply_workspace_into_with_scratch(
        &workspace,
        y,
        dims,
        opts.voxel_chunk_size,
        &mut scratch.apply,
        out_betas,
    )?;
    if timing_enabled() {
        apply_timer.log(
            "apply",
            format!(
                "voxel_count={} chunk_size={}",
                dims.v, opts.voxel_chunk_size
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
    use crate::scalar::test_hooks::{reset_scalar_dispatch_count, scalar_dispatch_count};
    use crate::types::{FitOptions, ProblemDims};

    #[test]
    fn dispatches_basis_one_inputs_to_scalar_path() {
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
}
