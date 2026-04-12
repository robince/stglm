use crate::error::StglmError;
use crate::matrix::ColMajorMatrix;
use crate::scratch::ApplyScratch;
use crate::setup::{SetupWorkspace, WorkspaceAccess};
use crate::timing::stglm_debug;
use crate::types::{FitDiagnostics, ProblemDims};

pub(crate) fn apply_workspace_into(
    workspace: &SetupWorkspace,
    y: &ColMajorMatrix,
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

pub(crate) fn apply_workspace_into_with_scratch<W: WorkspaceAccess>(
    workspace: &W,
    y: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    scratch: &mut ApplyScratch,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
    apply_workspace_with_buffers(
        workspace,
        y,
        dims,
        voxel_chunk_size,
        &mut scratch.u_proj,
        &mut scratch.p_flat,
        out_betas,
    )
}

fn apply_workspace_with_buffers<W: WorkspaceAccess>(
    workspace: &W,
    y: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
    u_proj: &mut ColMajorMatrix,
    p_flat: &mut ColMajorMatrix,
    out_betas: &mut [f64],
) -> Result<FitDiagnostics, StglmError> {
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
    let n_chunks = (dims.v + voxel_chunk_size - 1) / voxel_chunk_size;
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
