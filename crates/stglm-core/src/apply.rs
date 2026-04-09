use crate::error::StglmError;
use crate::matrix::ColMajorMatrix;
use crate::setup::SetupWorkspace;
use crate::types::{FitDiagnostics, FitOutput, ProblemDims};

pub(crate) fn apply_workspace(
    workspace: &SetupWorkspace<'_>,
    y: &ColMajorMatrix,
    dims: ProblemDims,
    voxel_chunk_size: usize,
) -> Result<FitOutput, StglmError> {
    debug_assert_eq!(dims, workspace.problem().dims());

    let mut betas = vec![0.0; dims.n * dims.b * dims.v];
    for (chunk_index, y_chunk) in y.column_chunks(voxel_chunk_size).into_iter().enumerate() {
        let u_proj = workspace.u_flat().gemm(&y_chunk)?;
        let p_flat = workspace.v_flat().transpose_gemm(&y_chunk)?;
        for trial in 0..dims.n {
            let alpha = u_proj.block(workspace.class(trial) * dims.b, dims.b);
            let p_i = p_flat.block(trial * dims.b, dims.b);
            let correction = workspace.r_block(trial, dims.b).gemm(&p_i)?;
            let values = alpha.add(&correction)?;
            store_trial_chunk(
                &mut betas,
                dims,
                chunk_index,
                voxel_chunk_size,
                trial,
                &values,
            );
        }
    }

    Ok(FitOutput {
        betas,
        dims,
        diagnostics: FitDiagnostics {
            invalid_trial_count: workspace.valid().iter().filter(|&&ok| !ok).count(),
            rank: workspace.diagnostics().rank,
            rcond_estimate: workspace.diagnostics().rcond_estimate,
        },
    })
}

fn store_trial_chunk(
    out: &mut [f64],
    dims: ProblemDims,
    chunk_index: usize,
    voxel_chunk_size: usize,
    trial: usize,
    values: &ColMajorMatrix,
) {
    assert_eq!(values.rows(), dims.b);

    let voxel_start = chunk_index * voxel_chunk_size;
    for chunk_voxel in 0..values.cols() {
        let voxel = voxel_start + chunk_voxel;
        for basis in 0..dims.b {
            let out_index = trial + dims.n * (basis + dims.b * voxel);
            out[out_index] = values.as_slice()[chunk_voxel * values.rows() + basis];
        }
    }
}
