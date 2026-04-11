use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum StglmError {
    #[error("shape mismatch for {name}: expected {expected}, got {actual}")]
    ShapeMismatch {
        name: &'static str,
        expected: String,
        actual: String,
    },
    #[error("label {value} at index {index} is outside 0..{n_classes}")]
    InvalidLabel {
        index: usize,
        value: i32,
        n_classes: usize,
    },
    #[error("input contains non-finite values in {name}")]
    NonFinite { name: &'static str },
    #[error("invalid option {name}: {reason}")]
    InvalidOption { name: &'static str, reason: String },
    #[error("I/O error at {path}: {reason}")]
    Io { path: String, reason: String },
    #[error("structured LSS scaffold is not implemented yet")]
    Scaffolding,
}
