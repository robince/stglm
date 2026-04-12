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

#[derive(Clone, Copy, Debug)]
pub struct ColMajorMatrixRef<'a> {
    rows: usize,
    cols: usize,
    lda: usize,
    data: &'a [f64],
    offset: usize,
}

pub trait ColMajorMatrixRead {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn lda(&self) -> usize;
    fn as_ptr(&self) -> *const f64;
    fn value(&self, row: usize, col: usize) -> f64;
    fn has_non_finite(&self) -> bool {
        (0..self.cols()).any(|col| (0..self.rows()).any(|row| !self.value(row, col).is_finite()))
    }
}

impl ColMajorMatrixRead for ColMajorMatrix {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn lda(&self) -> usize {
        self.rows
    }

    fn as_ptr(&self) -> *const f64 {
        self.data.as_ptr()
    }

    fn value(&self, row: usize, col: usize) -> f64 {
        self.data[col * self.rows + row]
    }
}

impl ColMajorMatrixRead for ColMajorMatrixRef<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn lda(&self) -> usize {
        self.lda
    }

    fn as_ptr(&self) -> *const f64 {
        // SAFETY: `new_matrix_ref` validates that the referenced window is in-bounds.
        unsafe { self.data.as_ptr().add(self.offset) }
    }

    fn value(&self, row: usize, col: usize) -> f64 {
        self.data[self.offset + col * self.lda + row]
    }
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

    pub fn as_ref(&self) -> ColMajorMatrixRef<'_> {
        new_matrix_ref(&self.data, self.rows, self.cols, self.rows, 0)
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

    pub(crate) fn block_view(&self, row_offset: usize, rows: usize) -> ColMajorMatrixRef<'_> {
        assert!(row_offset <= self.rows);
        assert!(row_offset + rows <= self.rows);
        new_matrix_ref(&self.data, rows, self.cols, self.rows, row_offset)
    }

    pub(crate) fn column_block_view(
        &self,
        col_offset: usize,
        cols: usize,
    ) -> ColMajorMatrixRef<'_> {
        assert!(col_offset <= self.cols);
        assert!(col_offset + cols <= self.cols);
        new_matrix_ref(
            &self.data,
            self.rows,
            cols,
            self.rows,
            col_offset * self.rows,
        )
    }

    pub(crate) fn column_chunk_views(&self, chunk_cols: usize) -> ColumnChunkIter<'_> {
        assert!(chunk_cols > 0);
        ColumnChunkIter {
            matrix: self,
            chunk_cols,
            start: 0,
        }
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

    pub(crate) fn gemm<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
    ) -> Result<ColMajorMatrix, StglmError> {
        gemm_owned(self, rhs, false)
    }

    pub(crate) fn gemm_into<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
        out: &mut ColMajorMatrix,
    ) -> Result<(), StglmError> {
        gemm_into_impl(self, rhs, out, false)
    }

    #[allow(dead_code)]
    pub(crate) fn transpose_gemm<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
    ) -> Result<ColMajorMatrix, StglmError> {
        gemm_owned(self, rhs, true)
    }

    pub(crate) fn transpose_gemm_into<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
        out: &mut ColMajorMatrix,
    ) -> Result<(), StglmError> {
        gemm_into_impl(self, rhs, out, true)
    }

    #[allow(dead_code)]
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

    pub(crate) fn subtract_from_in_place<L: ColMajorMatrixRead>(
        &mut self,
        lhs: &L,
    ) -> Result<(), StglmError> {
        if self.rows != lhs.rows() || self.cols != lhs.cols() {
            return Err(StglmError::ShapeMismatch {
                name: "matrix subtraction",
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", lhs.rows(), lhs.cols()),
            });
        }

        for col in 0..self.cols {
            let dst_offset = col * self.rows;
            for row in 0..self.rows {
                let idx = dst_offset + row;
                self.data[idx] = lhs.value(row, col) - self.data[idx];
            }
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, rows: usize, cols: usize) -> Result<(), StglmError> {
        let len = checked_len2("matrix allocation", rows, cols)?;
        self.rows = rows;
        self.cols = cols;
        self.data.resize(len, 0.0);
        self.data.fill(0.0);
        Ok(())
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

    #[allow(dead_code)]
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

impl<'a> From<&'a ColMajorMatrix> for ColMajorMatrixRef<'a> {
    fn from(value: &'a ColMajorMatrix) -> Self {
        value.as_ref()
    }
}

impl<'a> ColMajorMatrixRef<'a> {
    pub fn from_slice(rows: usize, cols: usize, data: &'a [f64]) -> Result<Self, StglmError> {
        let expected = checked_len2("matrix data", rows, cols)?;
        let actual = data.len();
        if expected != actual {
            return Err(StglmError::ShapeMismatch {
                name: "matrix data",
                expected: format!("{expected} values"),
                actual: format!("{actual} values"),
            });
        }
        Ok(new_matrix_ref(data, rows, cols, rows, 0))
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn as_slice_memory_order(&self) -> Option<&[f64]> {
        if self.lda != self.rows {
            return None;
        }
        let len = self.rows.checked_mul(self.cols)?;
        self.data.get(self.offset..self.offset + len)
    }

    pub fn has_non_finite(&self) -> bool {
        if let Some(data) = self.as_slice_memory_order() {
            return data.iter().any(|value| !value.is_finite());
        }
        (0..self.cols).any(|col| (0..self.rows).any(|row| !self.value(row, col).is_finite()))
    }

    pub(crate) fn column_block_view(
        &self,
        col_offset: usize,
        cols: usize,
    ) -> ColMajorMatrixRef<'a> {
        assert!(col_offset <= self.cols);
        assert!(col_offset + cols <= self.cols);
        new_matrix_ref(
            self.data,
            self.rows,
            cols,
            self.lda,
            self.offset + col_offset * self.lda,
        )
    }

    pub(crate) fn column_chunk_views(&self, chunk_cols: usize) -> MatrixRefColumnChunkIter<'a> {
        assert!(chunk_cols > 0);
        MatrixRefColumnChunkIter {
            matrix: *self,
            chunk_cols,
            start: 0,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn value(&self, row: usize, col: usize) -> f64 {
        ColMajorMatrixRead::value(self, row, col)
    }

    pub(crate) fn gemm<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
    ) -> Result<ColMajorMatrix, StglmError> {
        gemm_owned(self, rhs, false)
    }

    pub(crate) fn transpose_gemm<R: ColMajorMatrixRead>(
        &self,
        rhs: &R,
    ) -> Result<ColMajorMatrix, StglmError> {
        gemm_owned(self, rhs, true)
    }
}

pub(crate) struct ColumnChunkIter<'a> {
    matrix: &'a ColMajorMatrix,
    chunk_cols: usize,
    start: usize,
}

impl<'a> Iterator for ColumnChunkIter<'a> {
    type Item = ColMajorMatrixRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.matrix.cols {
            return None;
        }

        let cols = (self.matrix.cols - self.start).min(self.chunk_cols);
        let chunk = self.matrix.column_block_view(self.start, cols);
        self.start += cols;
        Some(chunk)
    }
}

pub(crate) struct MatrixRefColumnChunkIter<'a> {
    matrix: ColMajorMatrixRef<'a>,
    chunk_cols: usize,
    start: usize,
}

impl<'a> Iterator for MatrixRefColumnChunkIter<'a> {
    type Item = ColMajorMatrixRef<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.matrix.cols {
            return None;
        }

        let cols = (self.matrix.cols - self.start).min(self.chunk_cols);
        let chunk = self.matrix.column_block_view(self.start, cols);
        self.start += cols;
        Some(chunk)
    }
}

#[cfg(stglm_has_openblas)]
#[allow(clippy::too_many_arguments)]
fn gemm_cblas<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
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
    let lda = as_blas_int(lhs.lda(), "matrix multiply lda")?;
    let ldb = as_blas_int(rhs.lda(), "matrix multiply ldb")?;
    let ldc = as_blas_int(out.rows, "matrix multiply ldc")?;

    unsafe {
        cblas_dgemm(
            CBLAS_COL_MAJOR,
            transa,
            transb,
            m,
            n,
            k,
            1.0,
            lhs.as_ptr(),
            lda,
            rhs.as_ptr(),
            ldb,
            0.0,
            out.data.as_mut_ptr(),
            ldc,
        );
    }
    Ok(())
}

#[cfg(stglm_matlab_blas)]
fn gemm_fortran<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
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
    let lda = lhs.lda() as MwSignedIndex;
    let ldb = rhs.lda() as MwSignedIndex;
    let ldc = out.rows as MwSignedIndex;
    let alpha: f64 = 1.0;
    let beta: f64 = 0.0;

    unsafe {
        dgemm_(
            &transa,
            &transb,
            &m,
            &n,
            &k,
            &alpha,
            lhs.as_ptr(),
            &lda,
            rhs.as_ptr(),
            &ldb,
            &beta,
            out.data.as_mut_ptr(),
            &ldc,
        );
    }
    Ok(())
}

#[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
fn gemm_fallback<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
    out: &mut ColMajorMatrix,
) {
    let lhs_rows = lhs.rows();
    let out_rows = out.rows;
    let out_data = &mut out.data;
    for rhs_col in 0..rhs.cols() {
        let out_offset = rhs_col * out_rows;
        for shared in 0..lhs.cols() {
            let scale = rhs.value(shared, rhs_col);
            if scale == 0.0 {
                continue;
            }
            for row in 0..lhs_rows {
                out_data[out_offset + row] += lhs.value(row, shared) * scale;
            }
        }
    }
}

#[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
fn transpose_gemm_fallback<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
    out: &mut ColMajorMatrix,
) {
    let lhs_rows = lhs.rows();
    let out_rows = out.rows;
    let out_data = &mut out.data;
    for rhs_col in 0..rhs.cols() {
        for left_col in 0..lhs.cols() {
            let mut acc = 0.0;
            for row in 0..lhs_rows {
                acc += lhs.value(row, left_col) * rhs.value(row, rhs_col);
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

    pub fn as_ref(&self) -> ColMajorTensor3Ref<'_> {
        ColMajorTensor3Ref {
            rows: self.rows,
            trials: self.trials,
            basis: self.basis,
            data: &self.data,
        }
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

    #[allow(dead_code)]
    pub(crate) fn trial_view(&self, trial: usize) -> ColMajorMatrixRef<'_> {
        assert!(trial < self.trials);
        let offset = trial * self.basis * self.rows;
        new_matrix_ref(&self.data, self.rows, self.basis, self.rows, offset)
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ColMajorTensor3Ref<'a> {
    rows: usize,
    trials: usize,
    basis: usize,
    data: &'a [f64],
}

impl<'a> From<&'a ColMajorTensor3> for ColMajorTensor3Ref<'a> {
    fn from(value: &'a ColMajorTensor3) -> Self {
        value.as_ref()
    }
}

impl<'a> ColMajorTensor3Ref<'a> {
    pub fn from_slice(
        rows: usize,
        trials: usize,
        basis: usize,
        data: &'a [f64],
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

    pub(crate) fn trial_view(&self, trial: usize) -> ColMajorMatrixRef<'_> {
        assert!(trial < self.trials);
        let offset = trial * self.basis * self.rows;
        new_matrix_ref(self.data, self.rows, self.basis, self.rows, offset)
    }

    pub fn flat_view(&self) -> ColMajorMatrixRef<'_> {
        new_matrix_ref(self.data, self.rows, self.trials * self.basis, self.rows, 0)
    }

    pub fn has_non_finite(&self) -> bool {
        self.data.iter().any(|value| !value.is_finite())
    }
}

fn new_matrix_ref(
    data: &[f64],
    rows: usize,
    cols: usize,
    lda: usize,
    offset: usize,
) -> ColMajorMatrixRef<'_> {
    assert!(rows <= lda || cols == 0);
    if cols == 0 || rows == 0 {
        assert!(offset <= data.len());
    } else {
        let span = (cols - 1)
            .checked_mul(lda)
            .and_then(|value| value.checked_add(rows))
            .expect("matrix view span overflow");
        assert!(offset + span <= data.len());
    }
    ColMajorMatrixRef {
        rows,
        cols,
        lda,
        data,
        offset,
    }
}

fn gemm_owned<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
    transpose_lhs: bool,
) -> Result<ColMajorMatrix, StglmError> {
    let out_rows = if transpose_lhs {
        lhs.cols()
    } else {
        lhs.rows()
    };
    let mut out = ColMajorMatrix::zeros(out_rows, rhs.cols())?;
    gemm_into_impl(lhs, rhs, &mut out, transpose_lhs)?;
    Ok(out)
}

fn gemm_into_impl<L: ColMajorMatrixRead, R: ColMajorMatrixRead>(
    lhs: &L,
    rhs: &R,
    out: &mut ColMajorMatrix,
    transpose_lhs: bool,
) -> Result<(), StglmError> {
    let (expected_rhs_rows, expected_out_rows, name) = if transpose_lhs {
        (lhs.rows(), lhs.cols(), "matrix transpose multiplication")
    } else {
        (lhs.cols(), lhs.rows(), "matrix multiplication")
    };
    if expected_rhs_rows != rhs.rows() {
        return Err(StglmError::ShapeMismatch {
            name,
            expected: format!("{expected_rhs_rows} rows in rhs"),
            actual: format!("{} rows", rhs.rows()),
        });
    }
    if out.rows != expected_out_rows || out.cols != rhs.cols() {
        return Err(StglmError::ShapeMismatch {
            name: "matrix multiply output",
            expected: format!("{expected_out_rows}x{}", rhs.cols()),
            actual: format!("{}x{}", out.rows, out.cols),
        });
    }

    out.data.fill(0.0);
    #[cfg(stglm_has_openblas)]
    {
        let transa = if transpose_lhs {
            CBLAS_TRANS
        } else {
            CBLAS_NO_TRANS
        };
        gemm_cblas(
            lhs,
            rhs,
            out,
            transa,
            CBLAS_NO_TRANS,
            out.rows,
            out.cols,
            expected_rhs_rows,
        )?;
    }
    #[cfg(stglm_matlab_blas)]
    {
        let transa = if transpose_lhs { b'T' } else { b'N' };
        gemm_fortran(
            lhs,
            rhs,
            out,
            transa,
            b'N',
            out.rows,
            out.cols,
            expected_rhs_rows,
        )?;
    }
    #[cfg(not(any(stglm_has_openblas, stglm_matlab_blas)))]
    {
        if transpose_lhs {
            transpose_gemm_fallback(lhs, rhs, out);
        } else {
            gemm_fallback(lhs, rhs, out);
        }
    }
    Ok(())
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
    use super::{gemm_into_impl, ColMajorMatrix};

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

    #[test]
    fn column_chunk_views_match_original_columns() {
        let matrix = ColMajorMatrix::from_vec(
            3,
            4,
            vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                7.0, 8.0, 9.0, //
                10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let chunks: Vec<_> = matrix.column_chunk_views(2).collect();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].rows(), 3);
        assert_eq!(chunks[0].cols(), 2);
        assert_eq!(chunks[0].value(0, 0), 1.0);
        assert_eq!(chunks[0].value(2, 1), 6.0);
        assert_eq!(chunks[1].value(0, 0), 7.0);
        assert_eq!(chunks[1].value(2, 1), 12.0);
    }

    #[test]
    fn gemm_into_matches_allocating_gemm_for_views() {
        let lhs = ColMajorMatrix::from_vec(
            3,
            3,
            vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                7.0, 8.0, 9.0,
            ],
        )
        .unwrap();
        let rhs = ColMajorMatrix::from_vec(
            3,
            2,
            vec![
                2.0, 3.0, 4.0, //
                5.0, 6.0, 7.0,
            ],
        )
        .unwrap();
        let lhs_view = lhs.block_view(1, 2);

        let expected = lhs_view.gemm(&rhs).unwrap();
        let mut out = ColMajorMatrix::zeros(2, 2).unwrap();
        gemm_into_impl(&lhs_view, &rhs, &mut out, false).unwrap();
        assert_eq!(out, expected);
    }

    #[test]
    fn subtract_from_in_place_matches_subtract() {
        let lhs = ColMajorMatrix::from_vec(2, 2, vec![10.0, 20.0, 30.0, 40.0]).unwrap();
        let rhs = ColMajorMatrix::from_vec(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();

        let expected = lhs.subtract(&rhs).unwrap();
        let mut actual = rhs.clone();
        actual.subtract_from_in_place(&lhs).unwrap();

        assert_eq!(actual, expected);
    }
}
