mod permutation_products;
pub(crate) use permutation_products::PermutationProducts;

use crate::error::StglmError;
use crate::linalg::{Decomposition, PivotedQr};
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::scratch::SetupScratch;
use crate::timing::{enabled as timing_enabled, stglm_debug, TimingGuard};
use crate::types::{FitDiagnostics, FitOptions, ProblemDims};
use crate::workspace::WorkspaceProblem;

pub(crate) struct SetupWorkspace {
    basis: usize,
    labels: Vec<usize>,
    active_class_blocks: Vec<Option<usize>>,
    ata_inv: ColMajorMatrix,
    xc: ColMajorMatrix,
    u_flat: ColMajorMatrix,
    v_flat: ColMajorMatrix,
    r_blocks: Vec<f64>,
    valid: Vec<bool>,
    diagnostics: FitDiagnostics,
}

pub(crate) struct SetupWorkspaceRef<'a> {
    basis: usize,
    labels: &'a [usize],
    active_class_positions: &'a [usize],
    ata_inv: &'a ColMajorMatrix,
    xc: &'a ColMajorMatrix,
    u_flat: &'a ColMajorMatrix,
    v_flat: &'a ColMajorMatrix,
    r_blocks: &'a [f64],
    valid: &'a [bool],
    diagnostics: FitDiagnostics,
}

pub(crate) trait WorkspaceAccess {
    fn class(&self, trial: usize) -> usize;
    fn active_class_block(&self, class: usize) -> Option<usize>;
    fn ata_inv(&self) -> &ColMajorMatrix;
    fn xc(&self) -> &ColMajorMatrix;
    fn u_flat(&self) -> &ColMajorMatrix;
    fn v_flat(&self) -> &ColMajorMatrix;
    fn r_block_slice(&self, trial: usize) -> &[f64];
    fn diagnostics(&self) -> &FitDiagnostics;
    fn valid(&self) -> &[bool];
}

impl WorkspaceAccess for SetupWorkspace {
    fn class(&self, trial: usize) -> usize {
        self.labels[trial]
    }

    fn active_class_block(&self, class: usize) -> Option<usize> {
        self.active_class_blocks[class]
    }

    fn ata_inv(&self) -> &ColMajorMatrix {
        &self.ata_inv
    }

    fn xc(&self) -> &ColMajorMatrix {
        &self.xc
    }

    fn u_flat(&self) -> &ColMajorMatrix {
        &self.u_flat
    }

    fn v_flat(&self) -> &ColMajorMatrix {
        &self.v_flat
    }

    fn r_block_slice(&self, trial: usize) -> &[f64] {
        let block_len = self.basis * self.basis;
        let offset = trial * block_len;
        &self.r_blocks[offset..offset + block_len]
    }

    fn diagnostics(&self) -> &FitDiagnostics {
        &self.diagnostics
    }

    fn valid(&self) -> &[bool] {
        &self.valid
    }
}

impl WorkspaceAccess for SetupWorkspaceRef<'_> {
    fn class(&self, trial: usize) -> usize {
        self.labels[trial]
    }

    fn active_class_block(&self, class: usize) -> Option<usize> {
        self.active_class_positions
            .get(class)
            .copied()
            .filter(|&block| block != usize::MAX)
    }

    fn ata_inv(&self) -> &ColMajorMatrix {
        self.ata_inv
    }

    fn xc(&self) -> &ColMajorMatrix {
        self.xc
    }

    fn u_flat(&self) -> &ColMajorMatrix {
        self.u_flat
    }

    fn v_flat(&self) -> &ColMajorMatrix {
        self.v_flat
    }

    fn r_block_slice(&self, trial: usize) -> &[f64] {
        let block_len = self.basis * self.basis;
        let offset = trial * block_len;
        &self.r_blocks[offset..offset + block_len]
    }

    fn diagnostics(&self) -> &FitDiagnostics {
        &self.diagnostics
    }

    fn valid(&self) -> &[bool] {
        self.valid
    }
}

pub(crate) fn build_workspace_for_problem<P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<SetupWorkspace, StglmError> {
    debug_assert_eq!(problem.c().rows(), problem.c_flat().rows());
    stglm_debug!(
        "build_workspace ENTRY  T={} N={} B={} K={} P={}",
        dims.t,
        dims.n,
        dims.b,
        dims.k,
        dims.p
    );

    let class_sum_timer = TimingGuard::start();
    stglm_debug!("  step 1/5: build_class_sums...");
    let active_class_blocks = active_class_blocks(labels, dims.k);
    let mut s_flat = ColMajorMatrix::zeros(0, 0)?;
    build_class_sums_into(problem.c(), labels, dims, &active_class_blocks, &mut s_flat)?;
    stglm_debug!(
        "  step 1/5: build_class_sums DONE  S_flat={}x{}",
        s_flat.rows(),
        s_flat.cols()
    );
    if timing_enabled() {
        class_sum_timer.log(
            "setup.class_sums",
            format!("active_classes={}", s_flat.cols()),
        );
    }

    let qr_timer = TimingGuard::start();
    stglm_debug!("  step 2/5: QR factorize...");
    let mut a = ColMajorMatrix::zeros(0, 0)?;
    concat_x_and_s_into(problem.x(), &s_flat, &mut a)?;
    stglm_debug!("    A=[X|S] = {}x{}", a.rows(), a.cols());
    stglm_debug!("    calling dgeqp3...");
    let qr = PivotedQr::factorize(&a, opts.rank_tol)?;
    stglm_debug!(
        "  step 2/5: QR DONE  rank={} rcond={:.3e}",
        qr.rank(),
        qr.rcond_estimate()
    );
    if timing_enabled() {
        qr_timer.log(
            "setup.qr_factorize",
            format!("A={}x{} rank={}", a.rows(), a.cols(), qr.rank()),
        );
    }

    let residual_timer = TimingGuard::start();
    stglm_debug!("  step 3/5: solve/project C...");
    stglm_debug!(
        "    qr.solve_many(C_flat {}x{})...",
        problem.c_flat().rows(),
        problem.c_flat().cols()
    );
    let xc = qr.solve_many(&problem.c_flat())?;
    stglm_debug!("    solve_many DONE  xc={}x{}", xc.rows(), xc.cols());
    let mut v_flat = ColMajorMatrix::zeros(0, 0)?;
    let ata = if dims.b == 1 && opts.use_reduced_apply {
        stglm_debug!("    scalar reduced path: computing A^T A and skipping V_flat");
        Some(a.transpose_gemm(&a)?)
    } else {
        stglm_debug!(
            "    A.gemm(xc): A={}x{} * xc={}x{}...",
            a.rows(),
            a.cols(),
            xc.rows(),
            xc.cols()
        );
        v_flat.reset(problem.c_flat().rows(), problem.c_flat().cols())?;
        a.gemm_into(&xc, &mut v_flat)?;
        stglm_debug!("    gemm DONE  fitted={}x{}", v_flat.rows(), v_flat.cols());
        stglm_debug!("    subtract in place...");
        v_flat.subtract_from_in_place(&problem.c_flat())?;
        stglm_debug!(
            "  step 3/5: residualize DONE  V_flat={}x{}",
            v_flat.rows(),
            v_flat.cols()
        );
        None
    };
    if timing_enabled() {
        residual_timer.log(
            "setup.residualize_c",
            format!(
                "C_flat={}x{} skip_v={}",
                problem.c_flat().rows(),
                problem.c_flat().cols(),
                dims.b == 1 && opts.use_reduced_apply
            ),
        );
    }

    let u_timer = TimingGuard::start();
    stglm_debug!(
        "  step 4/5: selected_solution_rows offset={} count={}...",
        0,
        a.cols()
    );
    let a_pinv = qr.selected_solution_rows(0, a.cols())?;
    stglm_debug!("    a_pinv={}x{}", a_pinv.rows(), a_pinv.cols());
    let ata_inv = pinv_times_pinv_transpose(&a_pinv)?;
    let u_active = a_pinv.block(problem.class_sum_offset(), s_flat.cols());
    let mut u_flat = ColMajorMatrix::zeros(0, 0)?;
    expand_class_solution_rows_into(dims, &active_class_blocks, &u_active, &mut u_flat)?;
    stglm_debug!(
        "  step 4/5: u_rows DONE  u_flat={}x{}",
        u_flat.rows(),
        u_flat.cols()
    );
    if timing_enabled() {
        u_timer.log(
            "setup.u_rows",
            format!("u_flat={}x{}", u_flat.rows(), u_flat.cols()),
        );
    }

    let correction_timer = TimingGuard::start();
    stglm_debug!("  step 5/5: build_trial_corrections N={}...", dims.n);
    let mut r_blocks = Vec::new();
    let mut valid = Vec::new();
    r_blocks.resize(dims.n * dims.b * dims.b, 0.0);
    r_blocks.fill(0.0);
    valid.resize(dims.n, false);
    valid.fill(false);
    if dims.b == 1 && opts.use_reduced_apply {
        build_trial_corrections_scalar_from_projection(
            problem.c(),
            labels,
            dims,
            opts,
            &u_flat,
            &xc,
            ata.as_ref().expect("scalar reduced path computes A^T A"),
            &mut r_blocks,
            &mut valid,
        )?;
    } else {
        build_trial_corrections_into(
            problem.c(),
            labels,
            dims,
            opts,
            &u_flat,
            &v_flat,
            &mut r_blocks,
            &mut valid,
        )?;
    }
    stglm_debug!(
        "  step 5/5: corrections DONE  valid={}/{}",
        valid.iter().filter(|&&ok| ok).count(),
        dims.n
    );
    if timing_enabled() {
        correction_timer.log(
            "setup.trial_corrections",
            format!("valid_trials={}", valid.iter().filter(|&&ok| ok).count()),
        );
    }
    let diagnostics = FitDiagnostics {
        invalid_trial_count: valid.iter().filter(|&&ok| !ok).count(),
        rank: qr.rank(),
        rcond_estimate: qr.rcond_estimate(),
    };
    let mut labels_usize = Vec::with_capacity(labels.len());
    labels_to_usize(labels, &mut labels_usize);

    Ok(SetupWorkspace {
        basis: dims.b,
        labels: labels_usize,
        active_class_blocks,
        ata_inv,
        xc,
        u_flat,
        v_flat,
        r_blocks,
        valid,
        diagnostics,
    })
}

pub(crate) fn build_workspace_for_problem_in_scratch<'a, P: WorkspaceProblem>(
    problem: &P,
    labels: &[i32],
    dims: ProblemDims,
    opts: FitOptions,
    scratch: &'a mut SetupScratch,
) -> Result<SetupWorkspaceRef<'a>, StglmError> {
    debug_assert_eq!(problem.c().rows(), problem.c_flat().rows());
    stglm_debug!(
        "build_workspace ENTRY  T={} N={} B={} K={} P={}",
        dims.t,
        dims.n,
        dims.b,
        dims.k,
        dims.p
    );

    let class_sum_timer = TimingGuard::start();
    stglm_debug!("  step 1/5: build_class_sums...");
    let active_class_blocks = active_class_blocks(labels, dims.k);
    scratch.active_class_positions.clear();
    scratch.active_class_positions.extend(
        active_class_blocks
            .iter()
            .map(|block| block.unwrap_or(usize::MAX)),
    );
    build_class_sums_into(
        problem.c(),
        labels,
        dims,
        &active_class_blocks,
        &mut scratch.s_flat,
    )?;
    stglm_debug!(
        "  step 1/5: build_class_sums DONE  S_flat={}x{}",
        scratch.s_flat.rows(),
        scratch.s_flat.cols()
    );
    if timing_enabled() {
        class_sum_timer.log(
            "setup.class_sums",
            format!("active_classes={}", scratch.s_flat.cols()),
        );
    }

    let qr_timer = TimingGuard::start();
    stglm_debug!("  step 2/5: QR factorize...");
    concat_x_and_s_into(problem.x(), &scratch.s_flat, &mut scratch.a)?;
    stglm_debug!("    A=[X|S] = {}x{}", scratch.a.rows(), scratch.a.cols());
    stglm_debug!("    calling dgeqp3...");
    let qr = PivotedQr::factorize(&scratch.a, opts.rank_tol)?;
    stglm_debug!(
        "  step 2/5: QR DONE  rank={} rcond={:.3e}",
        qr.rank(),
        qr.rcond_estimate()
    );
    if timing_enabled() {
        qr_timer.log(
            "setup.qr_factorize",
            format!(
                "A={}x{} rank={}",
                scratch.a.rows(),
                scratch.a.cols(),
                qr.rank()
            ),
        );
    }

    let residual_timer = TimingGuard::start();
    stglm_debug!("  step 3/5: solve/project C...");
    stglm_debug!(
        "    qr.solve_many(C_flat {}x{})...",
        problem.c_flat().rows(),
        problem.c_flat().cols()
    );
    scratch.xc = qr.solve_many(&problem.c_flat())?;
    stglm_debug!(
        "    solve_many DONE  xc={}x{}",
        scratch.xc.rows(),
        scratch.xc.cols()
    );
    let ata = if dims.b == 1 && opts.use_reduced_apply {
        stglm_debug!("    scalar reduced path: computing A^T A and skipping V_flat");
        scratch.v_flat.reset(0, 0)?;
        Some(scratch.a.transpose_gemm(&scratch.a)?)
    } else {
        stglm_debug!(
            "    A.gemm(xc): A={}x{} * xc={}x{}...",
            scratch.a.rows(),
            scratch.a.cols(),
            scratch.xc.rows(),
            scratch.xc.cols()
        );
        scratch
            .v_flat
            .reset(problem.c_flat().rows(), problem.c_flat().cols())?;
        scratch.a.gemm_into(&scratch.xc, &mut scratch.v_flat)?;
        stglm_debug!(
            "    gemm DONE  fitted={}x{}",
            scratch.v_flat.rows(),
            scratch.v_flat.cols()
        );
        stglm_debug!("    subtract in place...");
        scratch.v_flat.subtract_from_in_place(&problem.c_flat())?;
        stglm_debug!(
            "  step 3/5: residualize DONE  V_flat={}x{}",
            scratch.v_flat.rows(),
            scratch.v_flat.cols()
        );
        None
    };
    if timing_enabled() {
        residual_timer.log(
            "setup.residualize_c",
            format!(
                "C_flat={}x{} skip_v={}",
                problem.c_flat().rows(),
                problem.c_flat().cols(),
                dims.b == 1 && opts.use_reduced_apply
            ),
        );
    }

    let u_timer = TimingGuard::start();
    stglm_debug!(
        "  step 4/5: selected_solution_rows offset={} count={}...",
        0,
        scratch.a.cols()
    );
    let a_pinv = qr.selected_solution_rows(0, scratch.a.cols())?;
    stglm_debug!("    a_pinv={}x{}", a_pinv.rows(), a_pinv.cols());
    scratch.ata_inv = pinv_times_pinv_transpose(&a_pinv)?;
    let u_active = a_pinv.block(problem.class_sum_offset(), scratch.s_flat.cols());
    expand_class_solution_rows_into(dims, &active_class_blocks, &u_active, &mut scratch.u_flat)?;
    stglm_debug!(
        "  step 4/5: u_rows DONE  u_flat={}x{}",
        scratch.u_flat.rows(),
        scratch.u_flat.cols()
    );
    if timing_enabled() {
        u_timer.log(
            "setup.u_rows",
            format!("u_flat={}x{}", scratch.u_flat.rows(), scratch.u_flat.cols()),
        );
    }

    let correction_timer = TimingGuard::start();
    stglm_debug!("  step 5/5: build_trial_corrections N={}...", dims.n);
    scratch.r_blocks.resize(dims.n * dims.b * dims.b, 0.0);
    scratch.r_blocks.fill(0.0);
    scratch.valid.resize(dims.n, false);
    scratch.valid.fill(false);
    if dims.b == 1 && opts.use_reduced_apply {
        build_trial_corrections_scalar_from_projection(
            problem.c(),
            labels,
            dims,
            opts,
            &scratch.u_flat,
            &scratch.xc,
            ata.as_ref().expect("scalar reduced path computes A^T A"),
            &mut scratch.r_blocks,
            &mut scratch.valid,
        )?;
    } else {
        build_trial_corrections_into(
            problem.c(),
            labels,
            dims,
            opts,
            &scratch.u_flat,
            &scratch.v_flat,
            &mut scratch.r_blocks,
            &mut scratch.valid,
        )?;
    }
    stglm_debug!(
        "  step 5/5: corrections DONE  valid={}/{}",
        scratch.valid.iter().filter(|&&ok| ok).count(),
        dims.n
    );
    if timing_enabled() {
        correction_timer.log(
            "setup.trial_corrections",
            format!(
                "valid_trials={}",
                scratch.valid.iter().filter(|&&ok| ok).count()
            ),
        );
    }

    labels_to_usize(labels, &mut scratch.labels);
    let diagnostics = FitDiagnostics {
        invalid_trial_count: scratch.valid.iter().filter(|&&ok| !ok).count(),
        rank: qr.rank(),
        rcond_estimate: qr.rcond_estimate(),
    };

    Ok(SetupWorkspaceRef {
        basis: dims.b,
        labels: &scratch.labels,
        active_class_positions: &scratch.active_class_positions,
        ata_inv: &scratch.ata_inv,
        xc: &scratch.xc,
        u_flat: &scratch.u_flat,
        v_flat: &scratch.v_flat,
        r_blocks: &scratch.r_blocks,
        valid: &scratch.valid,
        diagnostics,
    })
}

fn active_class_blocks(labels: &[i32], class_count: usize) -> Vec<Option<usize>> {
    let mut present = vec![false; class_count];
    for &label in labels {
        present[label as usize] = true;
    }

    let mut next_block = 0;
    present
        .into_iter()
        .map(|is_present| {
            if is_present {
                let block = next_block;
                next_block += 1;
                Some(block)
            } else {
                None
            }
        })
        .collect()
}

fn build_class_sums_into(
    c: ColMajorTensor3Ref<'_>,
    labels: &[i32],
    dims: ProblemDims,
    active_class_blocks: &[Option<usize>],
    out: &mut ColMajorMatrix,
) -> Result<(), StglmError> {
    let active_class_count = active_class_blocks.iter().flatten().count();
    out.reset(dims.t, active_class_count * dims.b)?;
    for (trial, &label) in labels.iter().enumerate().take(dims.n) {
        let class = label as usize;
        let active_block = active_class_blocks[class].expect("labeled classes are active");
        for basis in 0..dims.b {
            out.add_column_in_place(active_block * dims.b + basis, c.column(trial, basis));
        }
    }
    Ok(())
}

fn expand_class_solution_rows_into(
    dims: crate::types::ProblemDims,
    active_class_blocks: &[Option<usize>],
    u_active: &ColMajorMatrix,
    u_flat: &mut ColMajorMatrix,
) -> Result<(), StglmError> {
    u_flat.reset(dims.k * dims.b, u_active.cols())?;

    // Empty classes stay zeroed; active classes are copied back into their original slots.
    for (class, active_block) in active_class_blocks.iter().enumerate() {
        let Some(active_block) = active_block else {
            continue;
        };

        for basis in 0..dims.b {
            let src_row = active_block * dims.b + basis;
            let dst_row = class * dims.b + basis;
            for col in 0..u_active.cols() {
                let src_index = col * u_active.rows() + src_row;
                let dst_index = col * u_flat.rows() + dst_row;
                u_flat.as_mut_slice()[dst_index] = u_active.as_slice()[src_index];
            }
        }
    }

    Ok(())
}

fn concat_x_and_s_into(
    x: ColMajorMatrixRef<'_>,
    s_flat: &ColMajorMatrix,
    out: &mut ColMajorMatrix,
) -> Result<(), StglmError> {
    assert_eq!(x.rows(), s_flat.rows());

    let rows = x.rows();
    out.reset(rows, x.cols() + s_flat.cols())?;
    if let Some(x_data) = x.as_slice_memory_order() {
        for col in 0..x.cols() {
            let src_offset = col * rows;
            let dst_offset = col * rows;
            out.as_mut_slice()[dst_offset..dst_offset + rows]
                .copy_from_slice(&x_data[src_offset..src_offset + rows]);
        }
    } else {
        for col in 0..x.cols() {
            let dst_offset = col * rows;
            for row in 0..rows {
                out.as_mut_slice()[dst_offset + row] = x.value(row, col);
            }
        }
    }
    for col in 0..s_flat.cols() {
        let src_offset = col * rows;
        let dst_col = x.cols() + col;
        let dst_offset = dst_col * rows;
        out.as_mut_slice()[dst_offset..dst_offset + rows]
            .copy_from_slice(&s_flat.as_slice()[src_offset..src_offset + rows]);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_trial_corrections_into(
    c: ColMajorTensor3Ref<'_>,
    labels: &[i32],
    dims: ProblemDims,
    opts: FitOptions,
    u_flat: &ColMajorMatrix,
    v_flat: &ColMajorMatrix,
    r_blocks: &mut Vec<f64>,
    valid: &mut Vec<bool>,
) -> Result<(), StglmError> {
    r_blocks.resize(dims.n * dims.b * dims.b, 0.0);
    r_blocks.fill(0.0);
    valid.resize(dims.n, false);
    valid.fill(false);

    if dims.b == 1 {
        return build_trial_corrections_scalar(
            c, labels, dims, opts, u_flat, v_flat, r_blocks, valid,
        );
    }

    for (trial, valid_trial) in valid.iter_mut().enumerate() {
        if trial % 50 == 0 {
            stglm_debug!("    trial_corrections: trial {}/{}", trial, dims.n);
        }
        let class = labels[trial] as usize;
        let u_class = u_flat.block_view(class * dims.b, dims.b);
        let c_trial = c.trial_view(trial);
        let v_trial = v_flat.column_block_view(trial * dims.b, dims.b);
        let uc = u_class.gemm(&c_trial)?;
        // The spec defines G_i = C_i^T V_i, but V_i = Q C_i where Q is the
        // symmetric idempotent projector, so V_i^T V_i = C_i^T Q^T Q C_i
        // = C_i^T Q C_i = G_i. Computing V_i^T V_i avoids forming C_i
        // separately.
        let gram = v_trial.transpose_gemm(&v_trial)?;

        let c_norms_sq: Vec<f64> = (0..dims.b)
            .map(|basis| dot_column_self(&c_trial.column_block_view(basis, 1)))
            .collect();

        if let Some(gram_inv) = invert_residual_gram(&gram, &c_norms_sq, opts.rank_tol)? {
            // The spec defines R_i = G_i^{-1}(I - M_i) and applies R_i^T P_i.
            // We store (I - M_i) G_i^{-1} instead and apply R * P directly,
            // which yields the same result: ((I-M) G^{-1}) P = R_spec^T P.
            let r_block = identity_minus(&uc).gemm(&gram_inv)?;
            let block_len = dims.b * dims.b;
            let offset = trial * block_len;
            r_blocks[offset..offset + block_len].copy_from_slice(r_block.as_slice());
            *valid_trial = true;
        }
    }
    stglm_debug!("    trial_corrections: all {} trials done", dims.n);

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_trial_corrections_scalar(
    c: ColMajorTensor3Ref<'_>,
    labels: &[i32],
    dims: ProblemDims,
    opts: FitOptions,
    u_flat: &ColMajorMatrix,
    v_flat: &ColMajorMatrix,
    r_blocks: &mut [f64],
    valid: &mut [bool],
) -> Result<(), StglmError> {
    for (trial, valid_trial) in valid.iter_mut().enumerate() {
        if trial % 50 == 0 {
            stglm_debug!("    trial_corrections(B=1): trial {}/{}", trial, dims.n);
        }

        let class = labels[trial] as usize;
        let u_class = u_flat.block_view(class, 1);
        let c_trial = c.trial_view(trial);
        let v_trial = v_flat.column_block_view(trial, 1);
        let gram = dot_column_self(&v_trial);
        let c_norm_sq = dot_column_self(&c_trial);
        if !residual_gram_is_valid(gram, c_norm_sq, opts.rank_tol) {
            continue;
        }

        let uc = dot_row_col(&u_class, &c_trial);
        r_blocks[trial] = (1.0 - uc) / gram;
        *valid_trial = true;
    }
    stglm_debug!("    trial_corrections(B=1): all {} trials done", dims.n);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_trial_corrections_scalar_from_projection(
    c: ColMajorTensor3Ref<'_>,
    labels: &[i32],
    dims: ProblemDims,
    opts: FitOptions,
    u_flat: &ColMajorMatrix,
    xc: &ColMajorMatrix,
    ata: &ColMajorMatrix,
    r_blocks: &mut [f64],
    valid: &mut [bool],
) -> Result<(), StglmError> {
    debug_assert_eq!(dims.b, 1);
    debug_assert_eq!(xc.cols(), dims.n);
    debug_assert_eq!(ata.rows(), xc.rows());
    debug_assert_eq!(ata.cols(), xc.rows());

    for (trial, valid_trial) in valid.iter_mut().enumerate() {
        if trial % 50 == 0 {
            stglm_debug!(
                "    trial_corrections(B=1,reduced): trial {}/{}",
                trial,
                dims.n
            );
        }

        let class = labels[trial] as usize;
        let u_class = u_flat.block_view(class, 1);
        let c_trial = c.trial_view(trial);
        let coeff_trial = xc.column_block_view(trial, 1);
        let c_norm_sq = dot_column_self(&c_trial);
        let fitted_norm_sq = quadratic_form(ata, &coeff_trial);
        let gram = (c_norm_sq - fitted_norm_sq).max(0.0);
        if !residual_gram_is_valid(gram, c_norm_sq, opts.rank_tol) {
            continue;
        }

        let uc = dot_row_col(&u_class, &c_trial);
        r_blocks[trial] = (1.0 - uc) / gram;
        *valid_trial = true;
    }
    stglm_debug!(
        "    trial_corrections(B=1,reduced): all {} trials done",
        dims.n
    );
    Ok(())
}

fn labels_to_usize(labels: &[i32], out: &mut Vec<usize>) {
    out.clear();
    out.reserve(labels.len().saturating_sub(out.capacity()));
    out.extend(labels.iter().map(|&label| label as usize));
}

fn dot_row_col(
    row_matrix: &crate::matrix::ColMajorMatrixRef<'_>,
    col_matrix: &crate::matrix::ColMajorMatrixRef<'_>,
) -> f64 {
    debug_assert_eq!(row_matrix.rows(), 1);
    debug_assert_eq!(col_matrix.cols(), 1);
    debug_assert_eq!(row_matrix.cols(), col_matrix.rows());

    let mut acc = 0.0;
    for idx in 0..col_matrix.rows() {
        acc += row_matrix.value(0, idx) * col_matrix.value(idx, 0);
    }
    acc
}

fn dot_column_self(column_matrix: &crate::matrix::ColMajorMatrixRef<'_>) -> f64 {
    debug_assert_eq!(column_matrix.cols(), 1);

    let mut acc = 0.0;
    for idx in 0..column_matrix.rows() {
        let value = column_matrix.value(idx, 0);
        acc += value * value;
    }
    acc
}

fn quadratic_form(
    matrix: &ColMajorMatrix,
    column_vector: &crate::matrix::ColMajorMatrixRef<'_>,
) -> f64 {
    debug_assert_eq!(matrix.rows(), matrix.cols());
    debug_assert_eq!(column_vector.cols(), 1);
    debug_assert_eq!(matrix.cols(), column_vector.rows());

    let mut acc = 0.0;
    for row in 0..matrix.rows() {
        let x_row = column_vector.value(row, 0);
        if x_row == 0.0 {
            continue;
        }
        for col in 0..matrix.cols() {
            acc +=
                x_row * matrix.as_slice()[col * matrix.rows() + row] * column_vector.value(col, 0);
        }
    }
    acc
}

fn pinv_times_pinv_transpose(a_pinv: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError> {
    let rows = a_pinv.rows();
    let cols = a_pinv.cols();
    let mut out = ColMajorMatrix::zeros(rows, rows)?;
    for left in 0..rows {
        for right in 0..rows {
            let mut acc = 0.0;
            for col in 0..cols {
                let offset = col * rows;
                acc += a_pinv.as_slice()[offset + left] * a_pinv.as_slice()[offset + right];
            }
            out.as_mut_slice()[right * rows + left] = acc;
        }
    }
    Ok(out)
}

/// Smallest fraction of a trial regressor's squared norm that must remain after
/// projecting out the base design for the trial to count as estimable.
///
/// The reduced scalar path computes the residual Gram as a difference of two
/// numbers of size `||C_i||^2`, so it carries rounding error of a modest
/// multiple of machine epsilon times `||C_i||^2`. The floor keeps that error
/// from passing as signal when the caller asks for a very small `rank_tol`.
fn relative_gram_floor(rank_tol: f64) -> f64 {
    const ROUNDING_FLOOR: f64 = 64.0 * f64::EPSILON;
    rank_tol.max(ROUNDING_FLOOR)
}

/// Judges the residual Gram against the trial's own squared norm, so the result
/// does not depend on the units of `C`. An all-zero regressor is invalid.
fn residual_gram_is_valid(gram: f64, c_norm_sq: f64, rank_tol: f64) -> bool {
    gram > relative_gram_floor(rank_tol) * c_norm_sq
}

fn identity_minus(matrix: &ColMajorMatrix) -> ColMajorMatrix {
    assert_eq!(matrix.rows(), matrix.cols());

    let size = matrix.rows();
    let mut out = ColMajorMatrix::zeros(size, size).expect("validated square matrix shape");
    for col in 0..size {
        for row in 0..size {
            let idx = col * size + row;
            out.as_mut_slice()[idx] = if row == col { 1.0 } else { 0.0 } - matrix.as_slice()[idx];
        }
    }
    out
}

/// Inverts the symmetric positive semidefinite residual Gram of one trial, or
/// returns `None` if the trial's basis columns are not separately estimable.
///
/// Row and column `b` are first divided by the norm of the original regressor
/// column `b`. Each pivot is then the fraction of that column's squared norm
/// left after removing the base design and the basis columns already
/// eliminated, which is the B > 1 form of `residual_gram_is_valid` and does not
/// depend on the units of any column.
///
/// Pivots are taken from the diagonal, largest first. Swapping rows only could
/// pick an off-diagonal entry, which is of the order of the square root of the
/// diagonal one and would hide a nearly degenerate column.
fn invert_residual_gram(
    gram: &ColMajorMatrix,
    c_norms_sq: &[f64],
    rank_tol: f64,
) -> Result<Option<ColMajorMatrix>, StglmError> {
    Ok(invert_gram_with_pivots(gram, c_norms_sq, rank_tol)?.map(|(inverse, _, _)| inverse))
}

// Diagonal pivoting gives the squared QR pivot lengths of the scaled design.
fn invert_gram_with_pivots(
    gram: &ColMajorMatrix,
    c_norms_sq: &[f64],
    rank_tol: f64,
) -> Result<Option<(ColMajorMatrix, f64, f64)>, StglmError> {
    let mut min_pivot = f64::INFINITY;
    let mut max_pivot = 0.0_f64;
    let n = gram.rows();
    if n != gram.cols() || n != c_norms_sq.len() {
        return Err(StglmError::ShapeMismatch {
            name: "residual Gram inverse",
            expected: format!("{0}x{0}", c_norms_sq.len()),
            actual: format!("{}x{}", gram.rows(), gram.cols()),
        });
    }
    if c_norms_sq.iter().any(|&norm_sq| norm_sq <= 0.0) {
        return Ok(None);
    }
    let norms: Vec<f64> = c_norms_sq.iter().map(|norm_sq| norm_sq.sqrt()).collect();

    // Row-major [scaled Gram | I], reduced in place to [I | scaled inverse].
    let width = 2 * n;
    let mut aug = vec![0.0; n * width];
    for row in 0..n {
        for col in 0..n {
            aug[row * width + col] = gram.as_slice()[col * n + row] / norms[row] / norms[col];
        }
        aug[row * width + n + row] = 1.0;
    }

    let pivot_floor = relative_gram_floor(rank_tol);
    let mut eliminated = vec![false; n];
    for _ in 0..n {
        let mut pivot = None;
        let mut diag = pivot_floor;
        for candidate in 0..n {
            let value = aug[candidate * width + candidate];
            if !eliminated[candidate] && value > diag {
                pivot = Some(candidate);
                diag = value;
            }
        }
        let Some(pivot) = pivot else {
            return Ok(None);
        };
        min_pivot = min_pivot.min(diag);
        max_pivot = max_pivot.max(diag);
        eliminated[pivot] = true;

        for col in 0..width {
            aug[pivot * width + col] /= diag;
        }
        for row in 0..n {
            if row == pivot {
                continue;
            }
            let factor = aug[row * width + pivot];
            if factor == 0.0 {
                continue;
            }
            for col in 0..width {
                aug[row * width + col] -= factor * aug[pivot * width + col];
            }
        }
    }

    let mut inverse = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            inverse[col * n + row] = aug[row * width + n + col] / norms[row] / norms[col];
        }
    }

    Ok(Some((
        ColMajorMatrix::from_vec(n, n, inverse)?,
        min_pivot,
        max_pivot,
    )))
}

#[cfg(test)]
mod tests {
    use super::{build_workspace_for_problem, invert_residual_gram, residual_gram_is_valid};
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::types::{FitOptions, ProblemDims};
    use crate::workspace::ProblemData;

    #[test]
    fn workspace_exposes_shared_u_v_and_small_r_blocks() {
        let x = ColMajorMatrix::from_vec(8, 1, vec![1.0; 8]).unwrap();
        let c = ColMajorTensor3::from_vec(
            8,
            3,
            2,
            vec![
                1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, //
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.4,
            ],
        )
        .unwrap();
        let _y = ColMajorMatrix::from_vec(
            8,
            2,
            vec![
                0.2, 0.4, 0.8, 1.1, 0.5, 0.7, 0.6, 0.9, //
                1.0, 1.2, 1.4, 1.6, 0.9, 1.1, 1.3, 1.5,
            ],
        )
        .unwrap();
        let dims = ProblemDims {
            t: 8,
            p: 1,
            n: 3,
            b: 2,
            k: 2,
            v: 2,
        };
        let problem = ProblemData::new(&x, &c).unwrap();
        let workspace =
            build_workspace_for_problem(&problem, &[0, 1, 0], dims, FitOptions::default()).unwrap();

        assert_eq!(workspace.u_flat.rows(), dims.k * dims.b);
        assert_eq!(workspace.u_flat.cols(), dims.t);
        assert_eq!(workspace.v_flat.rows(), dims.t);
        assert_eq!(workspace.v_flat.cols(), dims.n * dims.b);
        assert_eq!(workspace.r_blocks.len(), dims.n * dims.b * dims.b);
        assert_eq!(workspace.valid.len(), dims.n);
        assert_eq!(
            workspace.valid.iter().filter(|&&ok| !ok).count(),
            workspace.diagnostics.invalid_trial_count
        );
    }

    #[test]
    fn residual_gram_validity_is_relative_to_the_regressor() {
        for norm_sq in [1e-12, 1.0, 1e12] {
            assert!(residual_gram_is_valid(1e-3 * norm_sq, norm_sq, 1e-10));
            assert!(!residual_gram_is_valid(1e-11 * norm_sq, norm_sq, 1e-10));
            // Rounding error stays invalid even for a tolerance below it.
            assert!(!residual_gram_is_valid(
                f64::EPSILON * norm_sq,
                norm_sq,
                1e-30
            ));
        }
        assert!(!residual_gram_is_valid(0.0, 0.0, 1e-10));
    }

    #[test]
    fn residual_gram_inverse_is_equivariant_to_basis_units() {
        let gram = [0.5, 0.2, 0.2, 0.4];
        let reference = {
            let matrix = ColMajorMatrix::from_vec(2, 2, gram.to_vec()).unwrap();
            invert_residual_gram(&matrix, &[1.0, 1.0], 1e-10)
                .unwrap()
                .unwrap()
        };
        let units = [1e-6, 1e6];
        let mut scaled = gram.to_vec();
        for col in 0..2 {
            for row in 0..2 {
                scaled[col * 2 + row] *= units[row] * units[col];
            }
        }
        let scaled = ColMajorMatrix::from_vec(2, 2, scaled).unwrap();
        let inverse = invert_residual_gram(&scaled, &[1e-12, 1e12], 1e-10)
            .unwrap()
            .unwrap();
        for col in 0..2 {
            for row in 0..2 {
                let idx = col * 2 + row;
                let expected = reference.as_slice()[idx] / units[row] / units[col];
                let actual = inverse.as_slice()[idx];
                assert!((actual - expected).abs() <= 1e-12 * expected.abs());
            }
        }
    }

    #[test]
    fn residual_gram_inverse_rejects_one_degenerate_basis_column() {
        // Column 0 keeps 1e-12 of its norm. Its off-diagonal entry of 1e-7 is
        // above the tolerance and must not be used as a pivot.
        let gram = ColMajorMatrix::from_vec(2, 2, vec![1e-12, 1e-7, 1e-7, 1.0]).unwrap();
        assert!(invert_residual_gram(&gram, &[1.0, 1.0], 1e-10)
            .unwrap()
            .is_none());
    }
}
