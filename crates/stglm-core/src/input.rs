use crate::error::StglmError;
use crate::matrix::{ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::types::{FitOptions, ProblemDims};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FixedProblemDims {
    pub t: usize,
    pub p: usize,
    pub n: usize,
    pub b: usize,
    pub v: usize,
}

#[derive(Debug)]
pub struct FitInputRef<'a> {
    x: ColMajorMatrixRef<'a>,
    c: ColMajorTensor3Ref<'a>,
    labels: &'a [i32],
    y: ColMajorMatrixRef<'a>,
    dims: ProblemDims,
    opts: FitOptions,
}

impl<'a> FitInputRef<'a> {
    pub fn new(
        x: impl Into<ColMajorMatrixRef<'a>>,
        c: impl Into<ColMajorTensor3Ref<'a>>,
        labels: &'a [i32],
        y: impl Into<ColMajorMatrixRef<'a>>,
        dims: ProblemDims,
        opts: FitOptions,
    ) -> Result<Self, StglmError> {
        let x = x.into();
        let c = c.into();
        let y = y.into();
        let fixed_dims = validate_fixed_problem_inputs(x, c, y, opts)?;
        if dims.t != fixed_dims.t
            || dims.p != fixed_dims.p
            || dims.n != fixed_dims.n
            || dims.b != fixed_dims.b
            || dims.v != fixed_dims.v
        {
            return Err(StglmError::ShapeMismatch {
                name: "dims",
                expected: format!(
                    "t={} p={} n={} b={} v={}",
                    fixed_dims.t, fixed_dims.p, fixed_dims.n, fixed_dims.b, fixed_dims.v
                ),
                actual: format!(
                    "t={} p={} n={} b={} v={}",
                    dims.t, dims.p, dims.n, dims.b, dims.v
                ),
            });
        }
        if labels.len() != dims.n {
            return Err(StglmError::ShapeMismatch {
                name: "labels",
                expected: format!("{} labels", dims.n),
                actual: format!("{} labels", labels.len()),
            });
        }
        validate_label_feasibility(labels, dims)?;

        Ok(Self {
            x,
            c,
            labels,
            y,
            dims,
            opts,
        })
    }

    pub fn x(&self) -> ColMajorMatrixRef<'a> {
        self.x
    }

    pub fn c(&self) -> ColMajorTensor3Ref<'a> {
        self.c
    }

    pub fn labels(&self) -> &'a [i32] {
        self.labels
    }

    pub fn y(&self) -> ColMajorMatrixRef<'a> {
        self.y
    }

    pub fn dims(&self) -> ProblemDims {
        self.dims
    }

    pub fn opts(&self) -> FitOptions {
        self.opts
    }
}

pub(crate) fn validate_fixed_problem_inputs(
    x: ColMajorMatrixRef<'_>,
    c: ColMajorTensor3Ref<'_>,
    y: ColMajorMatrixRef<'_>,
    opts: FitOptions,
) -> Result<FixedProblemDims, StglmError> {
    let dims = FixedProblemDims {
        t: x.rows(),
        p: x.cols(),
        n: c.trials(),
        b: c.basis(),
        v: y.cols(),
    };

    if dims.t == 0 || dims.p == 0 || dims.n == 0 || dims.b == 0 || dims.v == 0 {
        return Err(StglmError::ShapeMismatch {
            name: "dims",
            expected: "all fixed dimensions > 0".to_string(),
            actual: format!(
                "t={} p={} n={} b={} v={}",
                dims.t, dims.p, dims.n, dims.b, dims.v
            ),
        });
    }

    if c.rows() != dims.t {
        return Err(StglmError::ShapeMismatch {
            name: "C",
            expected: format!("{} rows", dims.t),
            actual: format!("{} rows", c.rows()),
        });
    }

    if y.rows() != dims.t {
        return Err(StglmError::ShapeMismatch {
            name: "Y",
            expected: format!("{} rows", dims.t),
            actual: format!("{} rows", y.rows()),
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

    Ok(dims)
}

pub(crate) fn derive_problem_dims(
    fixed_dims: FixedProblemDims,
    labels: &[i32],
) -> Result<ProblemDims, StglmError> {
    if labels.len() != fixed_dims.n {
        return Err(StglmError::ShapeMismatch {
            name: "labels",
            expected: format!("{} labels", fixed_dims.n),
            actual: format!("{} labels", labels.len()),
        });
    }

    let k = derive_class_count(labels)?;
    let dims = ProblemDims {
        t: fixed_dims.t,
        p: fixed_dims.p,
        n: fixed_dims.n,
        b: fixed_dims.b,
        k,
        v: fixed_dims.v,
    };
    validate_label_feasibility(labels, dims)?;
    Ok(dims)
}

pub(crate) fn derive_class_count(labels: &[i32]) -> Result<usize, StglmError> {
    let mut max_label = None;
    for (index, &label) in labels.iter().enumerate() {
        if label < 0 {
            return Err(StglmError::InvalidLabel {
                index,
                value: label,
                n_classes: 0,
            });
        }
        max_label = Some(max_label.map_or(label, |current: i32| current.max(label)));
    }

    max_label
        .map(|value| {
            usize::try_from(value)
                .ok()
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| StglmError::ShapeMismatch {
                    name: "labels",
                    expected: "class labels convertible to a valid usize class count".to_string(),
                    actual: format!("maximum label {value}"),
                })
        })
        .transpose()
        .map(|value| value.unwrap_or(0))
}

pub(crate) fn validate_label_feasibility(
    labels: &[i32],
    dims: ProblemDims,
) -> Result<(), StglmError> {
    if dims.k == 0 {
        return Err(StglmError::ShapeMismatch {
            name: "dims",
            expected: "k > 0".to_string(),
            actual: "k = 0".to_string(),
        });
    }

    let mut active_classes = vec![false; dims.k];
    for (index, &label) in labels.iter().enumerate() {
        let class = usize::try_from(label).map_err(|_| StglmError::InvalidLabel {
            index,
            value: label,
            n_classes: dims.k,
        })?;
        if class >= dims.k {
            return Err(StglmError::InvalidLabel {
                index,
                value: label,
                n_classes: dims.k,
            });
        }
        active_classes[class] = true;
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

    Ok(())
}
