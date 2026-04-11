use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::types::{FitOptions, ProblemDims};

#[derive(Debug)]
pub struct FitInputRef<'a> {
    x: &'a ColMajorMatrix,
    c: &'a ColMajorTensor3,
    labels: &'a [i32],
    y: &'a ColMajorMatrix,
    dims: ProblemDims,
    opts: FitOptions,
}

impl<'a> FitInputRef<'a> {
    pub fn new(
        x: &'a ColMajorMatrix,
        c: &'a ColMajorTensor3,
        labels: &'a [i32],
        y: &'a ColMajorMatrix,
        dims: ProblemDims,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        if dims.t == 0 || dims.p == 0 || dims.n == 0 || dims.b == 0 || dims.k == 0 || dims.v == 0 {
            return Err(StglmError::ShapeMismatch {
                name: "dims",
                expected: "all dimensions > 0".to_string(),
                actual: format!(
                    "t={} p={} n={} b={} k={} v={}",
                    dims.t, dims.p, dims.n, dims.b, dims.k, dims.v
                ),
            });
        }

        if x.rows() != dims.t || x.cols() != dims.p {
            return Err(StglmError::ShapeMismatch {
                name: "X",
                expected: format!("{}x{}", dims.t, dims.p),
                actual: format!("{}x{}", x.rows(), x.cols()),
            });
        }

        if c.rows() != dims.t || c.trials() != dims.n || c.basis() != dims.b {
            return Err(StglmError::ShapeMismatch {
                name: "C",
                expected: format!("{}x{}x{}", dims.t, dims.n, dims.b),
                actual: format!("{}x{}x{}", c.rows(), c.trials(), c.basis()),
            });
        }

        if y.rows() != dims.t || y.cols() != dims.v {
            return Err(StglmError::ShapeMismatch {
                name: "Y",
                expected: format!("{}x{}", dims.t, dims.v),
                actual: format!("{}x{}", y.rows(), y.cols()),
            });
        }

        if labels.len() != dims.n {
            return Err(StglmError::ShapeMismatch {
                name: "labels",
                expected: format!("{} labels", dims.n),
                actual: format!("{} labels", labels.len()),
            });
        }

        if !opts.rank_tol.is_finite() || opts.rank_tol <= 0.0 {
            return Err(StglmError::InvalidOption {
                name: "rank_tol",
                reason: format!("expected positive finite value, got {}", opts.rank_tol),
            });
        }

        if opts.voxel_chunk_size == 0 {
            return Err(StglmError::InvalidOption {
                name: "voxel_chunk_size",
                reason: "expected value > 0, got 0".to_string(),
            });
        }

        if x.has_non_finite() || c.has_non_finite() || y.has_non_finite() {
            return Err(StglmError::NonFinite { name: "inputs" });
        }

        let mut active_classes = vec![false; dims.k];
        for (index, &label) in labels.iter().enumerate() {
            if label < 0 || label as usize >= dims.k {
                return Err(StglmError::InvalidLabel {
                    index,
                    value: label,
                    n_classes: dims.k,
                });
            }
            active_classes[label as usize] = true;
        }

        let active_class_count = active_classes
            .into_iter()
            .filter(|present| *present)
            .count();
        let active_class_columns =
            active_class_count
                .checked_mul(dims.b)
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "dims",
                    expected: "non-overflowing active_class_count*B".to_string(),
                    actual: format!(
                        "active_class_count={} * B={} overflows",
                        active_class_count, dims.b
                    ),
                })?;
        let min_columns =
            dims.p
                .checked_add(active_class_columns)
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "dims",
                    expected: "non-overflowing p + active_class_count*B".to_string(),
                    actual: format!(
                        "p={} + active_class_count*B={} overflows",
                        dims.p, active_class_columns
                    ),
                })?;
        if dims.t < min_columns {
            return Err(StglmError::ShapeMismatch {
                name: "dims",
                expected: format!("T >= p + active_class_count*B = {min_columns}"),
                actual: format!("T = {}", dims.t),
            });
        }

        Ok(Self {
            x,
            c,
            labels,
            y,
            dims,
            opts,
        })
    }

    pub fn x(&self) -> &'a ColMajorMatrix {
        self.x
    }

    pub fn c(&self) -> &'a ColMajorTensor3 {
        self.c
    }

    pub fn labels(&self) -> &'a [i32] {
        self.labels
    }

    pub fn y(&self) -> &'a ColMajorMatrix {
        self.y
    }

    pub fn dims(&self) -> ProblemDims {
        self.dims
    }

    pub fn opts(&self) -> FitOptions {
        self.opts
    }
}
