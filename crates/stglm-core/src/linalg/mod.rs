use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRead};

pub trait Decomposition {
    // Returns a least-squares coefficient matrix. The current pivoted-QR backend does not
    // guarantee Moore-Penrose minimum-norm coefficients once rank < cols.
    fn solve_many<R: ColMajorMatrixRead>(&self, rhs: &R) -> Result<ColMajorMatrix, StglmError>;
    // Applies (I - A A^+) to each rhs column, returning residual columns.
    fn project_many<R: ColMajorMatrixRead>(&self, rhs: &R) -> Result<ColMajorMatrix, StglmError>;
    fn rank(&self) -> usize;
    fn rcond_estimate(&self) -> f64;
}

pub use pivoted_qr::PivotedQr;

mod pivoted_qr;
