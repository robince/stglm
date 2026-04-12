use crate::error::StglmError;

#[cfg(stglm_has_openblas)]
use std::ffi::c_int;

/// MATLAB's libmwblas/libmwlapack use ILP64 (64-bit integers, i.e.
/// `mwSignedIndex` = `ptrdiff_t`).  All Fortran integer arguments must be
/// `isize` when calling into MATLAB's BLAS/LAPACK.
#[cfg(stglm_matlab_blas)]
type MwSignedIndex = isize;

// ---------------------------------------------------------------------------
// CBLAS interface (used with OpenBLAS)
// ---------------------------------------------------------------------------
#[cfg(stglm_has_openblas)]
const CBLAS_COL_MAJOR: c_int = 102;
#[cfg(stglm_has_openblas)]
const CBLAS_NO_TRANS: c_int = 111;
#[cfg(stglm_has_openblas)]
const CBLAS_TRANS: c_int = 112;

#[cfg(stglm_has_openblas)]
unsafe extern "C" {
    fn cblas_dgemm(
        layout: c_int,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f64,
        a: *const f64,
        lda: c_int,
        b: *const f64,
        ldb: c_int,
        beta: f64,
        c: *mut f64,
        ldc: c_int,
    );
}

// ---------------------------------------------------------------------------
// Fortran BLAS interface (used with MATLAB's libmwblas, ILP64)
// ---------------------------------------------------------------------------
#[cfg(stglm_matlab_blas)]
unsafe extern "C" {
    fn dgemm_(
        transa: *const u8,
        transb: *const u8,
        m: *const MwSignedIndex,
        n: *const MwSignedIndex,
        k: *const MwSignedIndex,
        alpha: *const f64,
        a: *const f64,
        lda: *const MwSignedIndex,
        b: *const f64,
        ldb: *const MwSignedIndex,
        beta: *const f64,
        c: *mut f64,
        ldc: *const MwSignedIndex,
    );
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColMajorMatrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl ColMajorMatrix {
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, StglmError> {
        let len = checked_len2("matrix allocation", rows, cols)?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, StglmError> {
        let expected = checked_len2("matrix data", rows, cols)?;
        let actual = data.len();
        if expected != actual {
            return Err(StglmError::ShapeMismatch {
                name: "matrix data",
                expected: format!("{expected} values"),
                actual: format!("{actual} values"),
            });
        }
        Ok(Self { rows, cols, data })
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }

    #[allow(dead_code)]
    pub(crate) fn add_column_in_place(&mut self, col: usize, src: &[f64]) {
        assert!(col < self.cols);
        assert_eq!(src.len(), self.rows);

        let offset = col * self.rows;
        for (dst, value) in self.data[offset..offset + self.rows]
            .iter_mut()
            .zip(src.iter().copied())
        {
            *dst += value;
        }
    }

    pub(crate) fn gemm(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError> {
        if self.cols != rhs.rows {
            return Err(StglmError::ShapeMismatch {
                name: "matrix multiplication",
                expected: format!("{} rows in rhs", self.cols),
                actual: format!("{} rows", rhs.rows),
            });
        }

        let mut out = ColMajorMatrix::zeros(self.rows, rhs.cols)?;
        #[cfg(stglm_has_openblas)]
        {
            gemm_cblas(self, rhs, &mut out, CBLAS_NO_TRANS, CBLAS_NO_TRANS,
                       self.rows, rhs.cols, self.cols)?;
        }
        #[cfg(stglm_matlab_blas)]
        {
            gemm_fortran(self, rhs, &mut out, b'N', b'N',
                         self.rows, rhs.cols, self.cols)?;
        }
        #[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
        {
            gemm_fallback(self, rhs, &mut out);
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub(crate) fn transpose_gemm(
        &self,
        rhs: &ColMajorMatrix,
    ) -> Result<ColMajorMatrix, StglmError> {
        if self.rows != rhs.rows {
            return Err(StglmError::ShapeMismatch {
                name: "matrix transpose multiplication",
                expected: format!("{} rows in rhs", self.rows),
                actual: format!("{} rows", rhs.rows),
            });
        }

        let mut out = ColMajorMatrix::zeros(self.cols, rhs.cols)?;
        #[cfg(stglm_has_openblas)]
        {
            gemm_cblas(self, rhs, &mut out, CBLAS_TRANS, CBLAS_NO_TRANS,
                       self.cols, rhs.cols, self.rows)?;
        }
        #[cfg(stglm_matlab_blas)]
        {
            gemm_fortran(self, rhs, &mut out, b'T', b'N',
                         self.cols, rhs.cols, self.rows)?;
        }
        #[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
        {
            transpose_gemm_fallback(self, rhs, &mut out);
        }
        Ok(out)
    }

    pub(crate) fn subtract(&self, rhs: &ColMajorMatrix) -> Result<ColMajorMatrix, StglmError> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(StglmError::ShapeMismatch {
                name: "matrix subtraction",
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(left, right)| left - right)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    pub(crate) fn top_rows(&self, rows: usize) -> ColMajorMatrix {
        assert!(rows <= self.rows);

        let mut out = ColMajorMatrix::zeros(rows, self.cols).expect("matrix shape is valid");
        for col in 0..self.cols {
            let src_offset = col * self.rows;
            let dst_offset = col * rows;
            out.as_mut_slice()[dst_offset..dst_offset + rows]
                .copy_from_slice(&self.data[src_offset..src_offset + rows]);
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn block(&self, row_offset: usize, rows: usize) -> ColMajorMatrix {
        assert!(row_offset <= self.rows);
        assert!(row_offset + rows <= self.rows);

        let mut out = ColMajorMatrix::zeros(rows, self.cols).expect("matrix shape is valid");
        for col in 0..self.cols {
            let src_offset = col * self.rows + row_offset;
            let dst_offset = col * rows;
            out.as_mut_slice()[dst_offset..dst_offset + rows]
                .copy_from_slice(&self.data[src_offset..src_offset + rows]);
        }
        out
    }

    pub(crate) fn column_block(&self, col_offset: usize, cols: usize) -> ColMajorMatrix {
        assert!(col_offset <= self.cols);
        assert!(col_offset + cols <= self.cols);

        let mut out = ColMajorMatrix::zeros(self.rows, cols).expect("matrix shape is valid");
        for col in 0..cols {
            let src_offset = (col_offset + col) * self.rows;
            let dst_offset = col * self.rows;
            out.as_mut_slice()[dst_offset..dst_offset + self.rows]
                .copy_from_slice(&self.data[src_offset..src_offset + self.rows]);
        }
        out
    }

    #[allow(dead_code)]
    pub(crate) fn column_chunks(&self, chunk_cols: usize) -> Vec<ColMajorMatrix> {
        assert!(chunk_cols > 0);

        let mut chunks = Vec::new();
        let mut start = 0;
        while start < self.cols {
            let cols = (self.cols - start).min(chunk_cols);
            let mut chunk = ColMajorMatrix::zeros(self.rows, cols).expect("matrix shape is valid");
            for col in 0..cols {
                let src_offset = (start + col) * self.rows;
                let dst_offset = col * self.rows;
                chunk.as_mut_slice()[dst_offset..dst_offset + self.rows]
                    .copy_from_slice(&self.data[src_offset..src_offset + self.rows]);
            }
            chunks.push(chunk);
            start += cols;
        }
        chunks
    }

    pub(crate) fn r_diagonal_abs(&self, ncols: usize) -> Vec<f64> {
        let limit = self.rows.min(self.cols).min(ncols);
        let mut diag = Vec::with_capacity(limit);
        for idx in 0..limit {
            diag.push(self.data[idx * self.rows + idx].abs());
        }
        diag
    }

    pub(crate) fn solve_upper_triangular_in_place(
        &mut self,
        r: &ColMajorMatrix,
        rank: usize,
    ) -> Result<(), StglmError> {
        if self.rows < rank || r.rows < rank || r.cols < rank {
            return Err(StglmError::ShapeMismatch {
                name: "upper triangular solve",
                expected: format!("at least {rank} rows/cols"),
                actual: format!("lhs {}x{}, rhs {}x{}", self.rows, self.cols, r.rows, r.cols),
            });
        }

        for rhs_col in 0..self.cols {
            for row in (0..rank).rev() {
                let mut acc = self.data[rhs_col * self.rows + row];
                for col in row + 1..rank {
                    acc -= r.data[col * r.rows + row] * self.data[rhs_col * self.rows + col];
                }
                let diag = r.data[row * r.rows + row];
                if diag == 0.0 {
                    return Err(StglmError::ShapeMismatch {
                        name: "upper triangular solve",
                        expected: "non-zero diagonal".to_string(),
                        actual: format!("zero diagonal at row {row}"),
                    });
                }
                self.data[rhs_col * self.rows + row] = acc / diag;
            }
        }
        Ok(())
    }

    pub(crate) fn apply_inverse_permutation(&mut self, jpvt: &[i32]) {
        assert_eq!(jpvt.len(), self.rows);

        let src = self.data.clone();
        for (pivoted_row, &pivot) in jpvt.iter().enumerate() {
            let target_row = pivot.checked_sub(1).expect("pivot indices are 1-based") as usize;
            assert!(target_row < self.rows);
            for col in 0..self.cols {
                self.data[col * self.rows + target_row] = src[col * self.rows + pivoted_row];
            }
        }
    }
}

#[cfg(stglm_has_openblas)]
fn gemm_cblas(
    lhs: &ColMajorMatrix,
    rhs: &ColMajorMatrix,
    out: &mut ColMajorMatrix,
    transa: c_int,
    transb: c_int,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), StglmError> {
    let m = as_blas_int(m, "matrix multiply m")?;
    let n = as_blas_int(n, "matrix multiply n")?;
    let k = as_blas_int(k, "matrix multiply k")?;
    let lda = as_blas_int(lhs.rows, "matrix multiply lda")?;
    let ldb = as_blas_int(rhs.rows, "matrix multiply ldb")?;
    let ldc = as_blas_int(out.rows, "matrix multiply ldc")?;

    unsafe {
        cblas_dgemm(
            CBLAS_COL_MAJOR, transa, transb,
            m, n, k,
            1.0, lhs.data.as_ptr(), lda,
            rhs.data.as_ptr(), ldb,
            0.0, out.data.as_mut_ptr(), ldc,
        );
    }
    Ok(())
}

#[cfg(stglm_matlab_blas)]
fn gemm_fortran(
    lhs: &ColMajorMatrix,
    rhs: &ColMajorMatrix,
    out: &mut ColMajorMatrix,
    transa: u8,
    transb: u8,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), StglmError> {
    let m = m as MwSignedIndex;
    let n = n as MwSignedIndex;
    let k = k as MwSignedIndex;
    let lda = lhs.rows as MwSignedIndex;
    let ldb = rhs.rows as MwSignedIndex;
    let ldc = out.rows as MwSignedIndex;
    let alpha: f64 = 1.0;
    let beta: f64 = 0.0;

    unsafe {
        dgemm_(
            &transa, &transb,
            &m, &n, &k,
            &alpha, lhs.data.as_ptr(), &lda,
            rhs.data.as_ptr(), &ldb,
            &beta, out.data.as_mut_ptr(), &ldc,
        );
    }
    Ok(())
}

#[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
fn gemm_fallback(lhs: &ColMajorMatrix, rhs: &ColMajorMatrix, out: &mut ColMajorMatrix) {
    let lhs_rows = lhs.rows;
    let rhs_rows = rhs.rows;
    let out_rows = out.rows;
    let lhs_data = &lhs.data;
    let rhs_data = &rhs.data;
    let out_data = &mut out.data;
    for rhs_col in 0..rhs.cols {
        let rhs_offset = rhs_col * rhs_rows;
        let out_offset = rhs_col * out_rows;
        for shared in 0..lhs.cols {
            let scale = rhs_data[rhs_offset + shared];
            if scale == 0.0 {
                continue;
            }
            let lhs_offset = shared * lhs_rows;
            for row in 0..lhs_rows {
                out_data[out_offset + row] += lhs_data[lhs_offset + row] * scale;
            }
        }
    }
}

#[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
fn transpose_gemm_fallback(lhs: &ColMajorMatrix, rhs: &ColMajorMatrix, out: &mut ColMajorMatrix) {
    let lhs_rows = lhs.rows;
    let out_rows = out.rows;
    let lhs_data = &lhs.data;
    let rhs_data = &rhs.data;
    let out_data = &mut out.data;
    for rhs_col in 0..rhs.cols {
        let rhs_offset = rhs_col * rhs.rows;
        for left_col in 0..lhs.cols {
            let mut acc = 0.0;
            let left_offset = left_col * lhs_rows;
            for row in 0..lhs_rows {
                acc += lhs_data[left_offset + row] * rhs_data[rhs_offset + row];
            }
            out_data[rhs_col * out_rows + left_col] = acc;
        }
    }
}

#[cfg(stglm_has_openblas)]
fn as_blas_int(value: usize, name: &'static str) -> Result<c_int, StglmError> {
    i32::try_from(value).map_err(|_| StglmError::ShapeMismatch {
        name,
        expected: "value <= i32::MAX".to_string(),
        actual: value.to_string(),
    })
}

#[derive(Debug, Clone, PartialEq)]
pub struct ColMajorTensor3 {
    rows: usize,
    trials: usize,
    basis: usize,
    data: Vec<f64>,
}

impl ColMajorTensor3 {
    pub fn zeros(rows: usize, trials: usize, basis: usize) -> Result<Self, StglmError> {
        let len = checked_len3("tensor allocation", rows, trials, basis)?;
        Ok(Self {
            rows,
            trials,
            basis,
            data: vec![0.0; len],
        })
    }

    pub fn from_vec(
        rows: usize,
        trials: usize,
        basis: usize,
        data: Vec<f64>,
    ) -> Result<Self, StglmError> {
        let expected = checked_len3("tensor data", rows, trials, basis)?;
        let actual = data.len();
        if expected != actual {
            return Err(StglmError::ShapeMismatch {
                name: "tensor data",
                expected: format!("{expected} values"),
                actual: format!("{actual} values"),
            });
        }
        Ok(Self {
            rows,
            trials,
            basis,
            data,
        })
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn trials(&self) -> usize {
        self.trials
    }

    pub fn basis(&self) -> usize {
        self.basis
    }

    pub fn column(&self, trial: usize, basis_col: usize) -> &[f64] {
        assert!(trial < self.trials);
        assert!(basis_col < self.basis);

        let offset = (trial * self.basis + basis_col) * self.rows;
        &self.data[offset..offset + self.rows]
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }
}

fn checked_len2(name: &'static str, a: usize, b: usize) -> Result<usize, StglmError> {
    a.checked_mul(b).ok_or_else(|| StglmError::ShapeMismatch {
        name,
        expected: "non-overflowing dimensions".to_string(),
        actual: format!("{a} * {b} overflowed"),
    })
}

fn checked_len3(name: &'static str, a: usize, b: usize, c: usize) -> Result<usize, StglmError> {
    let ab = checked_len2(name, a, b)?;
    checked_len2(name, ab, c)
}

#[cfg(test)]
mod tests {
    use super::ColMajorMatrix;

    #[test]
    fn gemm_matches_expected_product() {
        let lhs = ColMajorMatrix::from_vec(2, 3, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]).unwrap();
        let rhs = ColMajorMatrix::from_vec(3, 2, vec![7.0, 9.0, 11.0, 8.0, 10.0, 12.0]).unwrap();

        let out = lhs.gemm(&rhs).unwrap();

        assert_eq!(out.rows(), 2);
        assert_eq!(out.cols(), 2);
        assert_eq!(out.as_slice(), &[58.0, 139.0, 64.0, 154.0]);
    }

    #[test]
    fn transpose_gemm_matches_expected_product() {
        let lhs = ColMajorMatrix::from_vec(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let rhs = ColMajorMatrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();

        let out = lhs.transpose_gemm(&rhs).unwrap();

        assert_eq!(out.rows(), 2);
        assert_eq!(out.cols(), 2);
        assert_eq!(out.as_slice(), &[50.0, 122.0, 68.0, 167.0]);
    }
}
