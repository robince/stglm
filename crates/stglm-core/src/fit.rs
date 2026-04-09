pub use crate::input::FitInputRef;

use crate::apply::apply_workspace;
use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::setup::build_workspace;
use crate::types::{FitOptions, FitOutput, ProblemDims};

pub fn fit_class_lss(
    x: &ColMajorMatrix,
    c: &ColMajorTensor3,
    labels: &[i32],
    y: &ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
) -> Result<FitOutput, StglmError> {
    let input = FitInputRef::new(x, c, labels, y, dims, opts)?;
    let workspace = build_workspace(&input)?;
    apply_workspace(&workspace, y, dims, opts.voxel_chunk_size)
}
