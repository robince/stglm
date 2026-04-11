pub(crate) mod apply;
pub mod error;
pub mod fit;
pub mod input;
pub mod linalg;
pub mod matrix;
pub mod permutation;
pub(crate) mod scalar;
pub(crate) mod setup;
pub mod types;
pub(crate) mod workspace;

pub use error::StglmError;
pub use fit::fit_class_lss;
pub use fit::FitInputRef;
pub use matrix::{ColMajorMatrix, ColMajorTensor3};
pub use permutation::PreparedPermutationProblem;
pub use types::{
    FitDiagnostics, FitOptions, FitOutput, PermutationBatchOutput, PermutationFitDiagnostics,
    ProblemDims,
};
