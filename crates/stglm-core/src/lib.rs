pub mod error {
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum CoreError {
        Scaffolding,
    }
}

pub mod types {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    pub struct ProblemDims {
        pub t: usize,
        pub p: usize,
        pub n: usize,
        pub b: usize,
        pub v: usize,
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct FitOptions {
        pub chunk_voxels: usize,
    }

    impl Default for FitOptions {
        fn default() -> Self {
            Self { chunk_voxels: 1 }
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct FitDiagnostics {
        pub rank: usize,
    }

    impl Default for FitDiagnostics {
        fn default() -> Self {
            Self { rank: 0 }
        }
    }

    #[derive(Debug, Clone, PartialEq)]
    pub struct FitOutput {
        pub betas: Vec<f64>,
        pub diagnostics: FitDiagnostics,
    }

    impl Default for FitOutput {
        fn default() -> Self {
            Self {
                betas: Vec::new(),
                diagnostics: FitDiagnostics::default(),
            }
        }
    }
}

pub mod matrix {}
pub mod input {}
pub mod linalg {}
pub mod setup {}
pub mod apply {}
pub mod scalar {}

pub mod fit {
    use super::error::CoreError;
    use super::types::{FitOptions, FitOutput, ProblemDims};

    pub fn fit_class_lss(_dims: ProblemDims, _options: FitOptions) -> Result<FitOutput, CoreError> {
        Ok(FitOutput::default())
    }
}

pub use fit::fit_class_lss;
pub use types::{FitDiagnostics, FitOptions, FitOutput, ProblemDims};
