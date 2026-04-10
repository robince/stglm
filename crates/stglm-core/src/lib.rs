pub mod error;
pub mod input;
pub mod linalg;
pub mod matrix;
pub mod types;
pub(crate) mod workspace;
pub(crate) mod setup;
pub(crate) mod apply;
pub(crate) mod scalar;
pub mod fit;

pub use error::StglmError;
pub use fit::fit_class_lss;
pub use fit::FitInputRef;
pub use matrix::{ColMajorMatrix, ColMajorTensor3};
pub use types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
