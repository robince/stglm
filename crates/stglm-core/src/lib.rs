pub mod error;
pub mod input;
pub mod linalg;
pub mod matrix;
pub mod types;
pub mod setup {}
pub mod apply {}
pub mod scalar {}

pub mod fit {
    pub use crate::input::FitInputRef;

    use crate::error::StglmError;
    use crate::types::{FitOptions, FitOutput, ProblemDims};

    pub fn fit_class_lss(
        _dims: ProblemDims,
        _options: FitOptions,
    ) -> Result<FitOutput, StglmError> {
        Err(StglmError::Scaffolding)
    }
}

pub use error::StglmError;
pub use fit::fit_class_lss;
pub use fit::FitInputRef;
pub use matrix::{ColMajorMatrix, ColMajorTensor3};
pub use types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
