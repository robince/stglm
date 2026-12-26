use crate::error::StglmError;
use crate::linalg::Decomposition;
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRead};
use crate::timing::stglm_debug;

// ---------------------------------------------------------------------------
// Fortran LAPACK externs (used when stglm_matlab_blas is set, i.e. linking
// against MATLAB's libmwlapack instead of OpenBLAS's LAPACKE).
//
// MATLAB R2021b+ uses ILP64: all integer arguments are mwSignedIndex
// (ptrdiff_t = 64-bit on 64-bit platforms), NOT 32-bit int.
// ---------------------------------------------------------------------------
#[cfg(stglm_matlab_blas)]
type MwSignedIndex = isize;

#[cfg(stglm_matlab_blas)]
unsafe extern "C" {
    fn dgeqp3_(
        m: *const MwSignedIndex,
        n: *const MwSignedIndex,
        a: *mut f64,
        lda: *const MwSignedIndex,
        jpvt: *mut MwSignedIndex,
        tau: *mut f64,
        work: *mut f64,
        lwork: *const MwSignedIndex,
        info: *mut MwSignedIndex,
    );
    fn dormqr_(
        side: *const u8,
        trans: *const u8,
        m: *const MwSignedIndex,
        n: *const MwSignedIndex,
        k: *const MwSignedIndex,
        a: *const f64,
        lda: *const MwSignedIndex,
        tau: *const f64,
        c: *mut f64,
        ldc: *const MwSignedIndex,
        work: *mut f64,
        lwork: *const MwSignedIndex,
        info: *mut MwSignedIndex,
    );
    fn dorgqr_(
        m: *const MwSignedIndex,
        n: *const MwSignedIndex,
        k: *const MwSignedIndex,
        a: *mut f64,
        lda: *const MwSignedIndex,
        tau: *const f64,
        work: *mut f64,
        lwork: *const MwSignedIndex,
        info: *mut MwSignedIndex,
    );
}

pub struct PivotedQr {
    original: ColMajorMatrix,
    qr_factors: ColMajorMatrix,
    jpvt: Vec<i32>,
    tau: Vec<f64>,
    rank: usize,
    rcond_estimate: f64,
}

impl PivotedQr {
    pub fn factorize<A: ColMajorMatrixRead>(a: &A, rank_tol: f64) -> Result<Self, StglmError> {
        if a.has_non_finite() {
            return Err(StglmError::NonFinite { name: "A" });
        }
        if !rank_tol.is_finite() || rank_tol <= 0.0 {
            return Err(StglmError::InvalidOption {
                name: "rank_tol",
                reason: "must be finite and positive".to_string(),
            });
        }

        let rows = as_lapack_int(a.rows(), "A rows")?;
        let cols = as_lapack_int(a.cols(), "A cols")?;
        let lda = rows;

        let mut original = ColMajorMatrix::zeros(a.rows(), a.cols())?;
        for col in 0..a.cols() {
            let dst_offset = col * a.rows();
            for row in 0..a.rows() {
                original.as_mut_slice()[dst_offset + row] = a.value(row, col);
            }
        }
        let mut qr_factors = original.clone();
        let mut jpvt = vec![0_i32; a.cols()];
        let mut tau = vec![0.0; a.rows().min(a.cols())];
        stglm_debug!(
            "    PivotedQr::factorize calling dgeqp3 {}x{}...",
            rows,
            cols
        );
        let info = call_dgeqp3(
            rows,
            cols,
            qr_factors.as_mut_slice(),
            lda,
            &mut jpvt,
            &mut tau,
        );
        stglm_debug!("    dgeqp3 returned info={}", info);
        if info != 0 {
            return Err(StglmError::ShapeMismatch {
                name: "A factorization",
                expected: "LAPACK dgeqp3 info == 0".to_string(),
                actual: format!("info={info}"),
            });
        }

        let diag = qr_factors.r_diagonal_abs(a.cols());
        let max_diag = diag.iter().copied().fold(0.0_f64, f64::max);
        let threshold = (rank_tol * max_diag).max(f64::EPSILON);
        let rank = diag.iter().filter(|&&value| value > threshold).count();
        let min_diag = diag
            .iter()
            .copied()
            .filter(|&value| value > threshold)
            .fold(f64::INFINITY, f64::min);
        let rcond_estimate = if min_diag.is_finite() && max_diag > 0.0 {
            min_diag / max_diag
        } else {
            0.0
        };

        Ok(Self {
            original,
            qr_factors,
            jpvt,
            tau,
            rank,
            rcond_estimate,
        })
    }

    // For full column rank, orthogonal factors and column permutations
    // preserve the Frobenius norm, so ||X⁺||_F = ||R⁻¹||_F.
    pub(crate) fn inverse_frobenius_norm(&self) -> Result<f64, StglmError> {
        debug_assert_eq!(self.rank, self.original.cols());
        let mut inverse = ColMajorMatrix::zeros(self.rank, self.rank)?;
        for i in 0..self.rank {
            inverse.as_mut_slice()[i * self.rank + i] = 1.0;
        }
        inverse.solve_upper_triangular_in_place(&self.qr_factors, self.rank)?;
        Ok(inverse.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt())
    }

    pub fn selected_solution_rows(
        &self,
        row_offset: usize,
        row_count: usize,
    ) -> Result<ColMajorMatrix, StglmError> {
        stglm_debug!(
            "    selected_solution_rows ENTRY  offset={} count={} rank={} cols={}",
            row_offset,
            row_count,
            self.rank,
            self.original.cols()
        );
        if self.rank < self.original.cols() {
            return Err(StglmError::ShapeMismatch {
                name: "selected solution rows",
                expected: format!(
                    "full column rank factorization (rank {} for {} columns)",
                    self.original.cols(),
                    self.original.cols()
                ),
                actual: format!("rank {}", self.rank),
            });
        }

        let end = row_offset
            .checked_add(row_count)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "selected solution rows",
                expected: "non-overflowing row range".to_string(),
                actual: format!("{row_offset} + {row_count} overflowed"),
            })?;
        if end > self.original.cols() {
            return Err(StglmError::ShapeMismatch {
                name: "selected solution rows",
                expected: format!("row range within 0..{}", self.original.cols()),
                actual: format!("{row_offset}..{end}"),
            });
        }
        if row_count == 0 {
            return ColMajorMatrix::zeros(0, self.original.rows());
        }

        let q = self.explicit_q()?;
        let r = leading_square(&self.qr_factors, self.original.cols());
        let mut out = ColMajorMatrix::zeros(row_count, self.original.rows())?;
        for output_row in 0..row_count {
            let original_row = row_offset + output_row;
            let pivoted_row = pivoted_position(&self.jpvt, original_row)?;
            let weights = solve_r_transpose_unit_rhs(&r, pivoted_row)?;
            for timepoint in 0..self.original.rows() {
                let mut acc = 0.0;
                for (col, weight) in weights.iter().enumerate().take(self.original.cols()) {
                    acc += q.as_slice()[col * q.rows() + timepoint] * weight;
                }
                out.as_mut_slice()[timepoint * row_count + output_row] = acc;
            }
        }
        Ok(out)
    }

    fn apply_qt(&self, rhs: &mut ColMajorMatrix) -> Result<(), StglmError> {
        if rhs.rows() != self.original.rows() {
            return Err(StglmError::ShapeMismatch {
                name: "apply_qt rhs",
                expected: format!("{} rows", self.original.rows()),
                actual: format!("{} rows", rhs.rows()),
            });
        }

        let rhs_rows = as_lapack_int(rhs.rows(), "rhs rows")?;
        let rhs_cols = as_lapack_int(rhs.cols(), "rhs cols")?;
        let qr_rows = as_lapack_int(self.qr_factors.rows(), "qr lda")?;
        let reflector_count = as_lapack_int(self.tau.len(), "reflector count")?;
        stglm_debug!(
            "      calling dormqr (Q^T * rhs) rhs={}x{} reflectors={}...",
            rhs_rows,
            rhs_cols,
            reflector_count
        );
        let info = call_dormqr(
            b'L',
            b'T',
            rhs_rows,
            rhs_cols,
            reflector_count,
            self.qr_factors.as_slice(),
            qr_rows,
            &self.tau,
            rhs.as_mut_slice(),
            rhs_rows,
        );
        stglm_debug!("      dormqr returned info={}", info);
        if info != 0 {
            return Err(StglmError::ShapeMismatch {
                name: "apply_qt",
                expected: "LAPACK dormqr info == 0".to_string(),
                actual: format!("info={info}"),
            });
        }

        Ok(())
    }

    fn explicit_q(&self) -> Result<ColMajorMatrix, StglmError> {
        let mut q = ColMajorMatrix::from_vec(
            self.qr_factors.rows(),
            self.qr_factors.cols(),
            self.qr_factors.as_slice().to_vec(),
        )?;
        let q_rows = as_lapack_int(q.rows(), "Q rows")?;
        let q_cols = as_lapack_int(q.cols(), "Q cols")?;
        let q_lda = q_rows;
        let reflector_count = as_lapack_int(self.tau.len(), "reflector count")?;
        stglm_debug!(
            "      calling dorgqr (explicit Q) {}x{} reflectors={}...",
            q_rows,
            q_cols,
            reflector_count
        );
        let info = call_dorgqr(
            q_rows,
            q_cols,
            reflector_count,
            q.as_mut_slice(),
            q_lda,
            &self.tau,
        );
        stglm_debug!("      dorgqr returned info={}", info);
        if info != 0 {
            return Err(StglmError::ShapeMismatch {
                name: "explicit_q",
                expected: "LAPACK dorgqr info == 0".to_string(),
                actual: format!("info={info}"),
            });
        }
        Ok(q)
    }
}

impl Decomposition for PivotedQr {
    fn solve_many<R: ColMajorMatrixRead>(&self, rhs: &R) -> Result<ColMajorMatrix, StglmError> {
        stglm_debug!(
            "    solve_many ENTRY  rhs={}x{} rank={}",
            rhs.rows(),
            rhs.cols(),
            self.rank
        );
        if rhs.rows() != self.original.rows() {
            return Err(StglmError::ShapeMismatch {
                name: "least squares rhs",
                expected: format!("{} rows", self.original.rows()),
                actual: format!("{} rows", rhs.rows()),
            });
        }
        if rhs.has_non_finite() {
            return Err(StglmError::NonFinite {
                name: "least squares rhs",
            });
        }

        stglm_debug!("      cloning rhs and applying Q^T (dormqr)...");
        let mut qt_rhs = ColMajorMatrix::zeros(rhs.rows(), rhs.cols())?;
        for col in 0..rhs.cols() {
            let dst_offset = col * rhs.rows();
            for row in 0..rhs.rows() {
                qt_rhs.as_mut_slice()[dst_offset + row] = rhs.value(row, col);
            }
        }
        self.apply_qt(&mut qt_rhs)?;
        stglm_debug!("      Q^T applied OK");

        let mut pivoted = ColMajorMatrix::zeros(self.original.cols(), rhs.cols())?;
        if self.rank == 0 {
            stglm_debug!("    solve_many EXIT (rank=0, returning zeros)");
            return Ok(pivoted);
        }

        stglm_debug!("      solve_upper_triangular rank={}...", self.rank);
        let mut coeffs = qt_rhs.top_rows(self.rank);
        coeffs.solve_upper_triangular_in_place(
            &leading_square(&self.qr_factors, self.rank),
            self.rank,
        )?;
        stglm_debug!("      triangular solve DONE, applying permutation...");
        for col in 0..coeffs.cols() {
            let src_offset = col * coeffs.rows();
            let dst_offset = col * pivoted.rows();
            pivoted.as_mut_slice()[dst_offset..dst_offset + self.rank]
                .copy_from_slice(&coeffs.as_slice()[src_offset..src_offset + self.rank]);
        }
        pivoted.apply_inverse_permutation(&self.jpvt);
        stglm_debug!(
            "    solve_many EXIT  result={}x{}",
            pivoted.rows(),
            pivoted.cols()
        );
        Ok(pivoted)
    }

    fn project_many<R: ColMajorMatrixRead>(&self, rhs: &R) -> Result<ColMajorMatrix, StglmError> {
        let coeffs = self.solve_many(rhs)?;
        let mut fitted = self.original.gemm(&coeffs)?;
        fitted.subtract_from_in_place(rhs)?;
        Ok(fitted)
    }

    fn rank(&self) -> usize {
        self.rank
    }

    fn rcond_estimate(&self) -> f64 {
        self.rcond_estimate
    }
}

// ---------------------------------------------------------------------------
// LAPACK dispatch: LAPACKE (OpenBLAS) or Fortran LAPACK (MATLAB)
// ---------------------------------------------------------------------------

#[cfg(not(stglm_matlab_blas))]
fn call_dgeqp3(
    rows: i32,
    cols: i32,
    a: &mut [f64],
    lda: i32,
    jpvt: &mut [i32],
    tau: &mut [f64],
) -> i32 {
    unsafe { lapacke::dgeqp3(lapacke::Layout::ColumnMajor, rows, cols, a, lda, jpvt, tau) }
}

#[cfg(stglm_matlab_blas)]
fn call_dgeqp3(
    rows: i32,
    cols: i32,
    a: &mut [f64],
    lda: i32,
    jpvt: &mut [i32],
    tau: &mut [f64],
) -> i32 {
    let m = rows as MwSignedIndex;
    let n = cols as MwSignedIndex;
    let ld = lda as MwSignedIndex;
    let mut info: MwSignedIndex = 0;

    // jpvt must be MwSignedIndex for ILP64
    let mut jpvt64: Vec<MwSignedIndex> = jpvt.iter().map(|&v| v as MwSignedIndex).collect();

    // Workspace query
    let mut work_size: f64 = 0.0;
    let lwork_query: MwSignedIndex = -1;
    unsafe {
        dgeqp3_(
            &m,
            &n,
            a.as_mut_ptr(),
            &ld,
            jpvt64.as_mut_ptr(),
            tau.as_mut_ptr(),
            &mut work_size as *mut f64,
            &lwork_query,
            &mut info,
        );
    }
    if info != 0 {
        return info as i32;
    }
    let lwork = work_size as MwSignedIndex;
    let mut work = vec![0.0_f64; lwork as usize];
    unsafe {
        dgeqp3_(
            &m,
            &n,
            a.as_mut_ptr(),
            &ld,
            jpvt64.as_mut_ptr(),
            tau.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }

    // Copy back to i32
    for (dst, &src) in jpvt.iter_mut().zip(jpvt64.iter()) {
        *dst = src as i32;
    }
    info as i32
}

#[cfg(not(stglm_matlab_blas))]
#[allow(clippy::too_many_arguments)]
fn call_dormqr(
    side: u8,
    trans: u8,
    m: i32,
    n: i32,
    k: i32,
    a: &[f64],
    lda: i32,
    tau: &[f64],
    c: &mut [f64],
    ldc: i32,
) -> i32 {
    unsafe {
        lapacke::dormqr(
            lapacke::Layout::ColumnMajor,
            side,
            trans,
            m,
            n,
            k,
            a,
            lda,
            tau,
            c,
            ldc,
        )
    }
}

#[cfg(stglm_matlab_blas)]
fn call_dormqr(
    side: u8,
    trans: u8,
    m: i32,
    n: i32,
    k: i32,
    a: &[f64],
    lda: i32,
    tau: &[f64],
    c: &mut [f64],
    ldc: i32,
) -> i32 {
    let m64 = m as MwSignedIndex;
    let n64 = n as MwSignedIndex;
    let k64 = k as MwSignedIndex;
    let lda64 = lda as MwSignedIndex;
    let ldc64 = ldc as MwSignedIndex;
    let mut info: MwSignedIndex = 0;

    // Workspace query
    let mut work_size: f64 = 0.0;
    let lwork_query: MwSignedIndex = -1;
    unsafe {
        dormqr_(
            &side,
            &trans,
            &m64,
            &n64,
            &k64,
            a.as_ptr(),
            &lda64,
            tau.as_ptr(),
            c.as_mut_ptr(),
            &ldc64,
            &mut work_size as *mut f64,
            &lwork_query,
            &mut info,
        );
    }
    if info != 0 {
        return info as i32;
    }
    let lwork = work_size as MwSignedIndex;
    let mut work = vec![0.0_f64; lwork as usize];
    unsafe {
        dormqr_(
            &side,
            &trans,
            &m64,
            &n64,
            &k64,
            a.as_ptr(),
            &lda64,
            tau.as_ptr(),
            c.as_mut_ptr(),
            &ldc64,
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    info as i32
}

#[cfg(not(stglm_matlab_blas))]
fn call_dorgqr(m: i32, n: i32, k: i32, a: &mut [f64], lda: i32, tau: &[f64]) -> i32 {
    unsafe { lapacke::dorgqr(lapacke::Layout::ColumnMajor, m, n, k, a, lda, tau) }
}

#[cfg(stglm_matlab_blas)]
fn call_dorgqr(m: i32, n: i32, k: i32, a: &mut [f64], lda: i32, tau: &[f64]) -> i32 {
    let m64 = m as MwSignedIndex;
    let n64 = n as MwSignedIndex;
    let k64 = k as MwSignedIndex;
    let lda64 = lda as MwSignedIndex;
    let mut info: MwSignedIndex = 0;

    // Workspace query
    let mut work_size: f64 = 0.0;
    let lwork_query: MwSignedIndex = -1;
    unsafe {
        dorgqr_(
            &m64,
            &n64,
            &k64,
            a.as_mut_ptr(),
            &lda64,
            tau.as_ptr(),
            &mut work_size as *mut f64,
            &lwork_query,
            &mut info,
        );
    }
    if info != 0 {
        return info as i32;
    }
    let lwork = work_size as MwSignedIndex;
    let mut work = vec![0.0_f64; lwork as usize];
    unsafe {
        dorgqr_(
            &m64,
            &n64,
            &k64,
            a.as_mut_ptr(),
            &lda64,
            tau.as_ptr(),
            work.as_mut_ptr(),
            &lwork,
            &mut info,
        );
    }
    info as i32
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn leading_square(matrix: &ColMajorMatrix, rank: usize) -> ColMajorMatrix {
    let mut out = ColMajorMatrix::zeros(rank, rank).expect("matrix shape is valid");
    for col in 0..rank {
        let src_offset = col * matrix.rows();
        let dst_offset = col * rank;
        out.as_mut_slice()[dst_offset..dst_offset + rank]
            .copy_from_slice(&matrix.as_slice()[src_offset..src_offset + rank]);
    }
    out
}

fn pivoted_position(jpvt: &[i32], original_row: usize) -> Result<usize, StglmError> {
    let original_index =
        i32::try_from(original_row + 1).map_err(|_| StglmError::ShapeMismatch {
            name: "selected solution rows",
            expected: "original row index <= i32::MAX".to_string(),
            actual: original_row.to_string(),
        })?;
    jpvt.iter()
        .position(|&pivot| pivot == original_index)
        .ok_or_else(|| StglmError::ShapeMismatch {
            name: "selected solution rows",
            expected: "row to exist in pivot permutation".to_string(),
            actual: format!("missing original row {}", original_row),
        })
}

fn solve_r_transpose_unit_rhs(
    r: &ColMajorMatrix,
    pivoted_row: usize,
) -> Result<Vec<f64>, StglmError> {
    if pivoted_row >= r.cols() {
        return Err(StglmError::ShapeMismatch {
            name: "selected solution rows",
            expected: format!("pivoted row within 0..{}", r.cols()),
            actual: pivoted_row.to_string(),
        });
    }

    let mut out = vec![0.0; r.cols()];
    for row in 0..r.cols() {
        let mut acc = if row == pivoted_row { 1.0 } else { 0.0 };
        for (col, previous) in out.iter().copied().enumerate().take(row) {
            acc -= r.as_slice()[row * r.rows() + col] * previous;
        }
        let diag = r.as_slice()[row * r.rows() + row];
        if diag == 0.0 {
            return Err(StglmError::ShapeMismatch {
                name: "selected solution rows",
                expected: "non-zero R diagonal".to_string(),
                actual: format!("zero diagonal at row {}", row),
            });
        }
        out[row] = acc / diag;
    }
    Ok(out)
}

fn as_lapack_int(value: usize, name: &'static str) -> Result<i32, StglmError> {
    i32::try_from(value).map_err(|_| StglmError::ShapeMismatch {
        name,
        expected: "value <= i32::MAX".to_string(),
        actual: value.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorization_prefers_larger_columns_first() {
        let a = ColMajorMatrix::from_vec(
            3,
            2,
            vec![
                1.0e-14, 0.0, 0.0, //
                1.0, 0.0, 1.0,
            ],
        )
        .unwrap();
        let qr = PivotedQr::factorize(&a, 1.0e-16).unwrap();

        assert_eq!(qr.jpvt[0], 2);
    }
}
