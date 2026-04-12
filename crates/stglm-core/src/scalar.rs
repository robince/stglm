use crate::error::StglmError;
use crate::matrix::ColMajorMatrixRef;
use crate::scratch::ApplyScratch;
use crate::setup::build_workspace_for_problem;
use crate::timing::{enabled as timing_enabled, stglm_debug, TimingGuard};
use crate::types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
use crate::workspace::WorkspaceProblem;

/// Scalar (B=1) dispatch entry point. Currently delegates to the general block
/// path — no B=1-specific optimization yet. This exists as a structural
/// placeholder so that scalar-specific fast paths (e.g. scalar division instead
/// of BxB matrix inversion) can be added without changing the dispatch layer.
pub(crate) fn fit_scalar<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    let mut betas = vec![f64::NAN; dims.n * dims.b * dims.v];
    let diagnostics = fit_scalar_into(problem, labels, y, dims, opts, &mut betas)?;
    Ok(FitOutput {
        betas,
        dims,
        diagnostics,
    })
}

pub(crate) fn fit_scalar_into<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    opts: FitOptions,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    #[cfg(test)]
    test_hooks::record_scalar_dispatch();

    stglm_debug!(
        "fit_scalar_into ENTRY  T={} N={} B={} K={} V={}",
        dims.t,
        dims.n,
        dims.b,
        dims.k,
        dims.v
    );
    let total_timer = TimingGuard::start();
    let setup_timer = TimingGuard::start();
    let workspace = build_workspace_for_problem(problem, labels, dims, opts)?;
    if timing_enabled() {
        setup_timer.log(
            "setup",
            format!(
                "scalar path T={} N={} B={} K={} V={} voxel_chunk_size={} reduced={}",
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
        let xty = problem.x().transpose_gemm(&y)?;
        let cty = problem.c_flat().transpose_gemm(&y)?;
        let mut scratch = ApplyScratch::default();
        crate::apply::apply_workspace_reduced_into_with_scratch(
            &workspace,
            &xty,
            &cty,
            dims,
            opts.voxel_chunk_size,
            &mut scratch,
            out_betas,
        )?
    } else {
        crate::apply::apply_workspace_into(&workspace, y, dims, opts.voxel_chunk_size, out_betas)?
    };
    if timing_enabled() {
        apply_timer.log(
            "apply",
            format!(
                "scalar path voxel_count={} chunk_size={} reduced={}",
                dims.v, opts.voxel_chunk_size, opts.use_reduced_apply
            ),
        );
        total_timer.log(
            "total",
            format!(
                "scalar path invalid_trial_count={}",
                diagnostics.invalid_trial_count
            ),
        );
    }
    Ok(diagnostics)
}

#[cfg(test)]
pub(crate) mod test_hooks {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SCALAR_DISPATCH_COUNT: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn record_scalar_dispatch() {
        SCALAR_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn reset_scalar_dispatch_count() {
        SCALAR_DISPATCH_COUNT.store(0, Ordering::Relaxed);
    }

    pub(crate) fn scalar_dispatch_count() -> usize {
        SCALAR_DISPATCH_COUNT.load(Ordering::Relaxed)
    }
}
