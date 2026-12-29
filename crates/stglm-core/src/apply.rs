use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRead, ColMajorMatrixRef};
use crate::scratch::ApplyScratch;
use crate::setup::{SetupWorkspace, WorkspaceAccess};
use crate::timing::stglm_debug;
use crate::types::{FitDiagnostics, ProblemDims};

pub(crate) fn apply_workspace_into(
    workspace: &SetupWorkspace,
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    let max_chunk_cols = dims.v.min(voxel_chunk_size);
    let mut u_proj = ColMajorMatrix::zeros(workspace.u_flat().rows(), max_chunk_cols)?;
    let mut p_flat = ColMajorMatrix::zeros(workspace.v_flat().cols(), max_chunk_cols)?;
    apply_workspace_with_buffers(
        workspace,
        y,
        dims,
        voxel_chunk_size,
        &mut u_proj,
        &mut p_flat,
        out_betas,
    )
}

pub(crate) fn apply_workspace_reduced_into_with_scratch<W: WorkspaceAccess>(
    workspace: &W,
    xty: &ColMajorMatrix,
    cty: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    scratch: &mut ApplyScratch,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    validate_beta_len(dims, out_betas)?;
    validate_reduced_cache_shapes(workspace, xty, cty, dims)?;
    if dims.b == 1 && dims.p == 0 {
        return apply_cached_scalar(workspace, cty, voxel_chunk_size, scratch, out_betas);
    }

    stglm_debug!(
        "apply(reduced) ENTRY  N={} B={} V={} chunk_size={} ata_inv={}x{} xc={}x{}",
        dims.n,
        dims.b,
        dims.v,
        voxel_chunk_size,
        workspace.ata_inv().rows(),
        workspace.ata_inv().cols(),
        workspace.xc().rows(),
        workspace.xc().cols()
    );
    let n_chunks = dims.v.div_ceil(voxel_chunk_size);
    if workspace.valid().iter().any(|&ok| !ok) {
        out_betas.fill(f64::NAN);
    }

    for (chunk_index, (xty_chunk, cty_chunk)) in xty
        .column_chunk_views(voxel_chunk_size)
        .zip(cty.column_chunk_views(voxel_chunk_size))
        .enumerate()
    {
        stglm_debug!(
            "  apply(reduced) chunk {}/{}: xty_chunk={}x{}, building A'Y...",
            chunk_index + 1,
            n_chunks,
            xty_chunk.rows(),
            xty_chunk.cols()
        );
        scratch.aty.reset(workspace.xc().rows(), xty_chunk.cols())?;
        fill_ata_rhs(&mut scratch.aty, &cty_chunk, &xty_chunk, workspace, dims);
        scratch
            .coeff_y
            .reset(workspace.ata_inv().rows(), scratch.aty.cols())?;
        workspace
            .ata_inv()
            .gemm_into(&scratch.aty, &mut scratch.coeff_y)?;
        scratch
            .u_proj
            .reset(dims.k * dims.b, scratch.coeff_y.cols())?;
        fill_class_projection_from_coeffs(&mut scratch.u_proj, &scratch.coeff_y, workspace, dims)?;
        scratch.p_flat.reset(cty_chunk.rows(), cty_chunk.cols())?;
        workspace
            .xc()
            .transpose_gemm_into(&scratch.aty, &mut scratch.p_flat)?;
        scratch.p_flat.subtract_from_in_place(&cty_chunk)?;
        stglm_debug!(
            "    reduced correction DONE  aty={}x{} p_flat={}x{}",
            scratch.aty.rows(),
            scratch.aty.cols(),
            scratch.p_flat.rows(),
            scratch.p_flat.cols()
        );

        let u_proj_rows = scratch.u_proj.rows();
        let p_flat_rows = scratch.p_flat.rows();
        let u_proj_data = scratch.u_proj.as_slice();
        let p_flat_data = scratch.p_flat.as_slice();

        for trial in 0..dims.n {
            if !workspace.valid()[trial] {
                continue;
            }
            let class_row_offset = workspace.class(trial) * dims.b;
            let trial_row_offset = trial * dims.b;
            let r_block = workspace.r_block_slice(trial);
            accumulate_trial_chunk(
                out_betas,
                dims,
                chunk_index,
                voxel_chunk_size,
                trial,
                class_row_offset,
                trial_row_offset,
                u_proj_rows,
                p_flat_rows,
                u_proj_data,
                p_flat_data,
                r_block,
            );
        }
    }

    stglm_debug!("apply(reduced) DONE  all chunks processed");
    Ok(FitDiagnostics {
        invalid_trial_count: workspace.valid().iter().filter(|&&ok| !ok).count(),
        rank: workspace.diagnostics().rank,
        rcond_estimate: workspace.diagnostics().rcond_estimate,
    })
}

// With nuisance effects removed, only active class sums enter the solve.
// Each voxel's trials are contiguous in both the cache and the scalar output.
fn apply_cached_scalar<W: WorkspaceAccess>(
    workspace: &W,
    cross: &ColMajorMatrix,
    chunk_size: usize,
    scratch: &mut ApplyScratch,
    out: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    let n = cross.rows();
    let classes = workspace.xc().rows();
    let blocks: Vec<_> = (0..n)
        .map(|i| {
            workspace
                .active_class_block(workspace.class(i))
                .expect("labeled classes are active")
        })
        .collect();
    let corrections: Vec<_> = (0..n)
        .map(|i| {
            if workspace.valid()[i] {
                workspace.r_block_slice(i)[0]
            } else {
                f64::NAN
            }
        })
        .collect();

    for (chunk, dst) in cross
        .column_chunk_views(chunk_size)
        .zip(out.chunks_mut(n * chunk_size.min(cross.cols())))
    {
        let data = chunk
            .as_slice_memory_order()
            .expect("whole columns are contiguous");
        scratch.aty.reset(classes, chunk.cols())?;
        for (values, sums) in data
            .chunks_exact(n)
            .zip(scratch.aty.as_mut_slice().chunks_exact_mut(classes))
        {
            for (&value, &block) in values.iter().zip(&blocks) {
                sums[block] += value;
            }
        }
        scratch.coeff_y.reset(classes, chunk.cols())?;
        workspace
            .ata_inv()
            .gemm_into(&scratch.aty, &mut scratch.coeff_y)?;
        scratch.p_flat.reset(n, chunk.cols())?;
        workspace
            .xc()
            .transpose_gemm_into(&scratch.aty, &mut scratch.p_flat)?;

        // Fuse the residual subtraction, trial correction and class mean
        // into one linear pass over each voxel.
        for (((betas, values), fitted), means) in dst
            .chunks_exact_mut(n)
            .zip(data.chunks_exact(n))
            .zip(scratch.p_flat.as_slice().chunks_exact(n))
            .zip(scratch.coeff_y.as_slice().chunks_exact(classes))
        {
            for i in 0..n {
                betas[i] = means[blocks[i]] + corrections[i] * (values[i] - fitted[i]);
            }
        }
    }
    Ok(workspace.diagnostics().clone())
}

fn apply_workspace_with_buffers<W: WorkspaceAccess>(
    workspace: &W,
    y: ColMajorMatrixRef<'_>,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    u_proj: &mut ColMajorMatrix,
    p_flat: &mut ColMajorMatrix,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    validate_beta_len(dims, out_betas)?;

    stglm_debug!(
        "apply ENTRY  N={} B={} V={} chunk_size={} u_flat={}x{} v_flat={}x{}",
        dims.n,
        dims.b,
        dims.v,
        voxel_chunk_size,
        workspace.u_flat().rows(),
        workspace.u_flat().cols(),
        workspace.v_flat().rows(),
        workspace.v_flat().cols()
    );
    let n_chunks = dims.v.div_ceil(voxel_chunk_size);
    if workspace.valid().iter().any(|&ok| !ok) {
        out_betas.fill(f64::NAN);
    }

    for (chunk_index, y_chunk) in y.column_chunk_views(voxel_chunk_size).enumerate() {
        stglm_debug!(
            "  apply chunk {}/{}: y_chunk={}x{}, u_flat.gemm...",
            chunk_index + 1,
            n_chunks,
            y_chunk.rows(),
            y_chunk.cols()
        );
        u_proj.reset(workspace.u_flat().rows(), y_chunk.cols())?;
        workspace.u_flat().gemm_into(&y_chunk, u_proj)?;
        stglm_debug!(
            "    u_proj DONE {}x{}, v_flat.transpose_gemm...",
            u_proj.rows(),
            u_proj.cols()
        );
        p_flat.reset(workspace.v_flat().cols(), y_chunk.cols())?;
        workspace.v_flat().transpose_gemm_into(&y_chunk, p_flat)?;
        stglm_debug!(
            "    p_flat DONE {}x{}, accumulating trials...",
            p_flat.rows(),
            p_flat.cols()
        );
        let u_proj_rows = u_proj.rows();
        let p_flat_rows = p_flat.rows();
        let u_proj_data = u_proj.as_slice();
        let p_flat_data = p_flat.as_slice();

        for trial in 0..dims.n {
            if !workspace.valid()[trial] {
                continue;
            }
            let class_row_offset = workspace.class(trial) * dims.b;
            let trial_row_offset = trial * dims.b;
            let r_block = workspace.r_block_slice(trial);
            accumulate_trial_chunk(
                out_betas,
                dims,
                chunk_index,
                voxel_chunk_size,
                trial,
                class_row_offset,
                trial_row_offset,
                u_proj_rows,
                p_flat_rows,
                u_proj_data,
                p_flat_data,
                r_block,
            );
        }
    }

    stglm_debug!("apply DONE  all chunks processed");
    Ok(FitDiagnostics {
        invalid_trial_count: workspace.valid().iter().filter(|&&ok| !ok).count(),
        rank: workspace.diagnostics().rank,
        rcond_estimate: workspace.diagnostics().rcond_estimate,
    })
}

fn validate_beta_len(dims: ProblemDims, out_betas: &[f64]) -> Result<(), StglmError> {
    let expected_len = dims
        .n
        .checked_mul(dims.b)
        .and_then(|value| value.checked_mul(dims.v))
        .ok_or_else(|| StglmError::ShapeMismatch {
            name: "betas",
            expected: "non-overflowing n * b * v".to_string(),
            actual: format!("{} * {} * {} overflows", dims.n, dims.b, dims.v),
        })?;
    if out_betas.len() != expected_len {
        return Err(StglmError::ShapeMismatch {
            name: "betas",
            expected: format!("{expected_len} values"),
            actual: format!("{} values", out_betas.len()),
        });
    }
    Ok(())
}

fn validate_reduced_cache_shapes<W: WorkspaceAccess>(
    workspace: &W,
    xty: &ColMajorMatrix,
    cty: &ColMajorMatrix,
    dims: ProblemDims,
) -> Result<(), StglmError> {
    if xty.rows() != dims.p || xty.cols() != dims.v {
        return Err(StglmError::ShapeMismatch {
            name: "xty",
            expected: format!("{}x{}", dims.p, dims.v),
            actual: format!("{}x{}", xty.rows(), xty.cols()),
        });
    }
    let c_rows = dims
        .n
        .checked_mul(dims.b)
        .ok_or_else(|| StglmError::ShapeMismatch {
            name: "cty",
            expected: "non-overflowing n * b row count".to_string(),
            actual: format!("{} * {} overflows", dims.n, dims.b),
        })?;
    if cty.rows() != c_rows || cty.cols() != dims.v {
        return Err(StglmError::ShapeMismatch {
            name: "cty",
            expected: format!("{}x{}", c_rows, dims.v),
            actual: format!("{}x{}", cty.rows(), cty.cols()),
        });
    }
    if workspace.xc().cols() != c_rows {
        return Err(StglmError::ShapeMismatch {
            name: "xc",
            expected: format!("{} columns", c_rows),
            actual: format!("{} columns", workspace.xc().cols()),
        });
    }
    if workspace.ata_inv().rows() != workspace.xc().rows()
        || workspace.ata_inv().cols() != workspace.xc().rows()
    {
        return Err(StglmError::ShapeMismatch {
            name: "ata_inv",
            expected: format!("{}x{}", workspace.xc().rows(), workspace.xc().rows()),
            actual: format!(
                "{}x{}",
                workspace.ata_inv().rows(),
                workspace.ata_inv().cols()
            ),
        });
    }
    Ok(())
}

fn fill_ata_rhs<W: WorkspaceAccess>(
    aty: &mut ColMajorMatrix,
    cty_chunk: &impl ColMajorMatrixRead,
    xty_chunk: &impl ColMajorMatrixRead,
    workspace: &W,
    dims: ProblemDims,
) {
    debug_assert_eq!(xty_chunk.rows(), dims.p);
    debug_assert_eq!(xty_chunk.cols(), cty_chunk.cols());
    debug_assert_eq!(cty_chunk.rows(), dims.n * dims.b);
    debug_assert_eq!(aty.rows(), workspace.xc().rows());

    let aty_rows = aty.rows();
    let aty_data = aty.as_mut_slice();

    for col in 0..xty_chunk.cols() {
        let aty_col_offset = col * aty_rows;
        for row in 0..dims.p {
            aty_data[aty_col_offset + row] = xty_chunk.value(row, col);
        }
    }

    for trial in 0..dims.n {
        let class = workspace.class(trial);
        let active_block = workspace
            .active_class_block(class)
            .expect("workspace labels must map to active classes");
        for basis in 0..dims.b {
            let src_row = trial * dims.b + basis;
            let dst_row = dims.p + active_block * dims.b + basis;
            for col in 0..cty_chunk.cols() {
                let idx = col * aty_rows + dst_row;
                aty_data[idx] += cty_chunk.value(src_row, col);
            }
        }
    }
}

fn fill_class_projection_from_coeffs<W: WorkspaceAccess>(
    u_proj: &mut ColMajorMatrix,
    coeff_y: &ColMajorMatrix,
    workspace: &W,
    dims: ProblemDims,
) -> Result<(), StglmError> {
    u_proj.reset(dims.k * dims.b, coeff_y.cols())?;
    for class in 0..dims.k {
        let Some(active_block) = workspace.active_class_block(class) else {
            continue;
        };
        for basis in 0..dims.b {
            let src_row = dims.p + active_block * dims.b + basis;
            let dst_row = class * dims.b + basis;
            for col in 0..coeff_y.cols() {
                let src_index = col * coeff_y.rows() + src_row;
                let dst_index = col * u_proj.rows() + dst_row;
                u_proj.as_mut_slice()[dst_index] = coeff_y.as_slice()[src_index];
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn accumulate_trial_chunk(
    out: &mut [f64],
    dims: ProblemDims,
    chunk_index: usize,
    voxel_chunk_size: usize,
    trial: usize,
    class_row_offset: usize,
    trial_row_offset: usize,
    u_proj_rows: usize,
    p_flat_rows: usize,
    u_proj: &[f64],
    p_flat: &[f64],
    r_block: &[f64],
) {
    let voxel_start = chunk_index * voxel_chunk_size;
    let chunk_voxels = u_proj.len() / u_proj_rows;

    for chunk_voxel in 0..chunk_voxels {
        let voxel = voxel_start + chunk_voxel;
        for basis in 0..dims.b {
            let alpha = u_proj[chunk_voxel * u_proj_rows + class_row_offset + basis];
            let mut correction = 0.0;
            for inner in 0..dims.b {
                let r = r_block[inner * dims.b + basis];
                let p = p_flat[chunk_voxel * p_flat_rows + trial_row_offset + inner];
                correction += r * p;
            }
            let out_index = trial + dims.n * (basis + dims.b * voxel);
            out[out_index] = alpha + correction;
        }
    }
}
