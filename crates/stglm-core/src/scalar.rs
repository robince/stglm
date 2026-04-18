use crate::error::StglmError;
use crate::matrix::ColMajorMatrixRef;
use crate::scratch::ApplyScratch;
use crate::segmented_c::build_reduced_cache_matrices;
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
        let (xty, cty) = build_reduced_cache_matrices(problem, y, opts.voxel_chunk_size)?;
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
    use std::sync::Mutex;

    static SCALAR_DISPATCH_COUNT: AtomicUsize = AtomicUsize::new(0);
    static SCALAR_DISPATCH_LOCK: Mutex<()> = Mutex::new(());

    pub(crate) fn record_scalar_dispatch() {
        SCALAR_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn reset_scalar_dispatch_count() {
        SCALAR_DISPATCH_COUNT.store(0, Ordering::Relaxed);
    }

    pub(crate) fn scalar_dispatch_count() -> usize {
        SCALAR_DISPATCH_COUNT.load(Ordering::Relaxed)
    }

    pub(crate) fn scalar_dispatch_lock() -> &'static Mutex<()> {
        &SCALAR_DISPATCH_LOCK
    }
}

#[cfg(test)]
mod tests {
    use super::fit_scalar_into;
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::scalar::test_hooks::scalar_dispatch_lock;
    use crate::segmented_c::{with_test_reduced_cty_strategy, ReducedCtyStrategy};
    use crate::types::{FitOptions, ProblemDims};
    use crate::workspace::ProblemData;

    #[test]
    fn segmented_reduced_cache_matches_dense_scalar_fit() {
        let _lock = scalar_dispatch_lock().lock().unwrap();
        let dims = ProblemDims {
            t: 8,
            p: 1,
            n: 4,
            b: 1,
            k: 2,
            v: 2,
        };
        let x = ColMajorMatrix::from_vec(8, 1, vec![1.0; 8]).unwrap();
        let c = ColMajorTensor3::from_vec(
            8,
            4,
            1,
            vec![
                1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, 0.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            8,
            2,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, //
                1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.0,
            ],
        )
        .unwrap();
        let problem = ProblemData::new(x.as_ref(), c.as_ref()).unwrap();
        let labels = [0, 1, 0, 1];
        let mut opts = FitOptions::default();
        opts.use_reduced_apply = true;
        let mut dense_out = vec![f64::NAN; dims.n * dims.b * dims.v];
        let mut segmented_out = vec![f64::NAN; dims.n * dims.b * dims.v];

        let dense_diag = with_test_reduced_cty_strategy(ReducedCtyStrategy::Dense, || {
            fit_scalar_into(&problem, &labels, y.as_ref(), dims, opts, &mut dense_out)
        })
        .unwrap();
        let segmented_diag = with_test_reduced_cty_strategy(ReducedCtyStrategy::Segmented, || {
            fit_scalar_into(
                &problem,
                &labels,
                y.as_ref(),
                dims,
                opts,
                &mut segmented_out,
            )
        })
        .unwrap();

        assert_eq!(dense_diag, segmented_diag);
        for (lhs, rhs) in dense_out.iter().zip(segmented_out.iter()) {
            if lhs.is_nan() && rhs.is_nan() {
                continue;
            }
            assert!((lhs - rhs).abs() <= 1e-8, "{lhs} != {rhs}");
        }
    }
}
