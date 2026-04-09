use crate::error::StglmError;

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

    pub fn add_column_in_place(&mut self, col: usize, src: &[f64]) {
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
