pub(crate) mod apply;
pub mod error;
pub mod fit;
pub mod input;
pub mod linalg;
pub mod matrix;
mod npy;
pub mod permutation;
pub(crate) mod scalar;
pub(crate) mod scratch;
pub(crate) mod segmented_c;
pub(crate) mod setup;
pub(crate) mod timing;
pub mod types;
pub(crate) mod workspace;

pub use error::StglmError;
pub use fit::FitInputRef;
pub use fit::{fit_class_lss, fit_class_lss_into};
pub use matrix::{ColMajorMatrix, ColMajorMatrixRef, ColMajorTensor3, ColMajorTensor3Ref};
pub use permutation::PreparedPermutationProblem;
pub use types::{
    FitDiagnostics, FitOptions, FitOutput, PermutationBatchOptions, PermutationBatchOutput,
    PermutationFitDiagnostics, PermutationNpyOutput, ProblemDims, STGLM_STATUS_INTERNAL_ERROR,
    STGLM_STATUS_INVALID_INPUT, STGLM_STATUS_INVALID_LABEL, STGLM_STATUS_INVALID_OPTION,
    STGLM_STATUS_NONFINITE_INPUT, STGLM_STATUS_OK, STGLM_STATUS_SHAPE_MISMATCH,
};
