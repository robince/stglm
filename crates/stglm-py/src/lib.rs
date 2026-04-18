use numpy::{
    IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use std::slice;
use stglm_core::{
    fit_class_lss, ColMajorMatrixRef, ColMajorTensor3Ref, FitDiagnostics, FitOptions,
    PermutationBatchOptions, PreparedPermutationProblem as NativePreparedPermutationProblem,
    ProblemDims, StglmError,
};

create_exception!(stglm, StglmErrorPy, PyException);
create_exception!(stglm, StglmInputError, StglmErrorPy);
create_exception!(stglm, StglmSolverError, StglmErrorPy);

type PyFitResult<'py> = PyResult<(
    Bound<'py, PyArray1<f64>>,
    (usize, usize, f64),
    (usize, usize, usize, usize, usize, usize),
)>;

type PyBatchResult<'py> = PyResult<(
    Bound<'py, PyArray1<f64>>,
    Vec<(usize, usize, f64, usize, i32, Option<String>)>,
    (usize, usize, usize, usize),
)>;

type PyNpyResult = PyResult<(String, String, String, bool, (usize, usize, usize, usize))>;

#[derive(Debug, Clone, PartialEq)]
struct NativeFitOutput {
    betas: Vec<f64>,
    diagnostics: FitDiagnostics,
    dims: ProblemDims,
}

#[pyclass(module = "stglm._native")]
struct PreparedPermutationFit {
    inner: NativePreparedPermutationProblem<'static>,
    // Keep the backing NumPy arrays alive for as long as `inner` borrows them.
    _x_owner: Py<PyUntypedArray>,
    _c_owner: Py<PyUntypedArray>,
    _y_owner: Py<PyUntypedArray>,
}

#[pyfunction]
#[pyo3(signature = (x, c, labels, y, *, rank_tol, voxel_chunk_size))]
fn fit_normalized<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    c: PyReadonlyArrayDyn<'py, f64>,
    labels: PyReadonlyArray1<'py, i32>,
    y: PyReadonlyArray2<'py, f64>,
    rank_tol: f64,
    voxel_chunk_size: usize,
) -> PyFitResult<'py> {
    let x_shape = (x.shape()[0], x.shape()[1]);
    let y_shape = (y.shape()[0], y.shape()[1]);
    let c_shape = c.shape().to_vec();

    let x_data = extract_fortran_matrix("X", &x)?;
    let y_data = extract_fortran_matrix("Y", &y)?;
    let c_data = extract_c_tensor("C", &c)?;
    let labels_data = extract_contiguous_labels(&labels)?;

    let output = py
        .allow_threads(move || {
            run_fit_from_slices(
                x_data,
                x_shape,
                c_data,
                c_shape,
                labels_data,
                y_data,
                y_shape,
                rank_tol,
                voxel_chunk_size,
            )
        })
        .map_err(map_solver_error)?;

    let betas = output.betas.into_pyarray(py);
    Ok((
        betas,
        (
            output.diagnostics.invalid_trial_count,
            output.diagnostics.rank,
            output.diagnostics.rcond_estimate,
        ),
        (
            output.dims.t,
            output.dims.p,
            output.dims.n,
            output.dims.b,
            output.dims.k,
            output.dims.v,
        ),
    ))
}

#[pyfunction]
#[pyo3(signature = (x, c, y, *, rank_tol, voxel_chunk_size))]
fn prepare_permutation_fit_normalized(
    x: PyReadonlyArray2<'_, f64>,
    c: PyReadonlyArrayDyn<'_, f64>,
    y: PyReadonlyArray2<'_, f64>,
    rank_tol: f64,
    voxel_chunk_size: usize,
) -> PyResult<PreparedPermutationFit> {
    let x_shape = (x.shape()[0], x.shape()[1]);
    let y_shape = (y.shape()[0], y.shape()[1]);
    let c_shape = c.shape().to_vec();

    let x_data = extract_fortran_matrix("X", &x)?;
    let y_data = extract_fortran_matrix("Y", &y)?;
    let c_data = extract_c_tensor("C", &c)?;
    let x_owner = x.as_untyped().clone().unbind();
    let c_owner = c.as_untyped().clone().unbind();
    let y_owner = y.as_untyped().clone().unbind();

    let inner = prepare_problem_from_slices(
        x_data.as_ptr(),
        x_data.len(),
        x_shape,
        c_data.as_ptr(),
        c_data.len(),
        c_shape,
        y_data.as_ptr(),
        y_data.len(),
        y_shape,
        rank_tol,
        voxel_chunk_size,
    )
    .map_err(map_solver_error)?;

    Ok(PreparedPermutationFit {
        inner,
        _x_owner: x_owner,
        _c_owner: c_owner,
        _y_owner: y_owner,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_fit_from_slices(
    x_data: &[f64],
    x_shape: (usize, usize),
    c_data: &[f64],
    c_shape: Vec<usize>,
    labels: &[i32],
    y_data: &[f64],
    y_shape: (usize, usize),
    rank_tol: f64,
    voxel_chunk_size: usize,
) -> Result<NativeFitOutput, StglmError> {
    let (t, p) = x_shape;
    let (y_t, v) = y_shape;

    let (n, b, c_t) = match c_shape.as_slice() {
        [n, c_t] => (*n, 1, *c_t),
        [n, b, c_t] => (*n, *b, *c_t),
        _ => {
            return Err(StglmError::ShapeMismatch {
                name: "C",
                expected: "2-D or 3-D tensor".to_string(),
                actual: format!("{} dimensions", c_shape.len()),
            })
        }
    };

    let k = derive_class_count(labels)?;
    let dims = ProblemDims { t, p, n, b, k, v };
    let opts = FitOptions {
        rank_tol,
        voxel_chunk_size,
        use_reduced_apply: false,
    };

    let x = ColMajorMatrixRef::from_slice(t, p, x_data)?;
    let c = ColMajorTensor3Ref::from_slice(t, n, b, c_data)?;
    let y = ColMajorMatrixRef::from_slice(t, v, y_data)?;

    let _ = y_t;
    let _ = c_t;

    let output = fit_class_lss(x, c, labels, y, dims, opts)?;
    Ok(NativeFitOutput {
        betas: output.betas,
        diagnostics: output.diagnostics,
        dims: output.dims,
    })
}

#[allow(clippy::too_many_arguments)]
fn prepare_problem_from_slices(
    x_ptr: *const f64,
    x_len: usize,
    x_shape: (usize, usize),
    c_ptr: *const f64,
    c_len: usize,
    c_shape: Vec<usize>,
    y_ptr: *const f64,
    y_len: usize,
    y_shape: (usize, usize),
    rank_tol: f64,
    voxel_chunk_size: usize,
) -> Result<NativePreparedPermutationProblem<'static>, StglmError> {
    let (t, p) = x_shape;
    let (y_t, v) = y_shape;

    let (n, b, c_t) = match c_shape.as_slice() {
        [n, c_t] => (*n, 1, *c_t),
        [n, b, c_t] => (*n, *b, *c_t),
        _ => {
            return Err(StglmError::ShapeMismatch {
                name: "C",
                expected: "2-D or 3-D tensor".to_string(),
                actual: format!("{} dimensions", c_shape.len()),
            })
        }
    };

    let opts = FitOptions {
        rank_tol,
        voxel_chunk_size,
        use_reduced_apply: false,
    };

    let x = ColMajorMatrixRef::from_slice(t, p, unsafe {
        slice::from_raw_parts::<'static, _>(x_ptr, x_len)
    })?;
    let c = ColMajorTensor3Ref::from_slice(c_t, n, b, unsafe {
        slice::from_raw_parts::<'static, _>(c_ptr, c_len)
    })?;
    let y = ColMajorMatrixRef::from_slice(y_t, v, unsafe {
        slice::from_raw_parts::<'static, _>(y_ptr, y_len)
    })?;

    NativePreparedPermutationProblem::new(x, c, y, opts)
}

#[pymethods]
impl PreparedPermutationFit {
    fn fit<'py>(&self, py: Python<'py>, labels: PyReadonlyArray1<'py, i32>) -> PyFitResult<'py> {
        let labels_data = extract_contiguous_labels(&labels)?;
        let output = py
            .allow_threads(move || self.inner.fit(labels_data))
            .map_err(map_solver_error)?;

        let betas = output.betas.into_pyarray(py);
        Ok((
            betas,
            (
                output.diagnostics.invalid_trial_count,
                output.diagnostics.rank,
                output.diagnostics.rcond_estimate,
            ),
            (
                output.dims.t,
                output.dims.p,
                output.dims.n,
                output.dims.b,
                output.dims.k,
                output.dims.v,
            ),
        ))
    }

    #[pyo3(signature = (labelings, *, num_threads=None, block_size=None))]
    fn fit_many<'py>(
        &self,
        py: Python<'py>,
        labelings: PyReadonlyArray2<'py, i32>,
        num_threads: Option<usize>,
        block_size: Option<usize>,
    ) -> PyBatchResult<'py> {
        let permutation_count = labelings.shape()[0];
        let labelings_data = extract_contiguous_labelings(&labelings)?;
        let options = PermutationBatchOptions {
            num_threads,
            block_size,
        };
        let output = py
            .allow_threads(move || {
                self.inner
                    .fit_many_with_options(labelings_data, permutation_count, options)
            })
            .map_err(map_solver_error)?;

        let diagnostics = output
            .diagnostics
            .into_iter()
            .map(|diag| {
                (
                    diag.invalid_trial_count,
                    diag.rank,
                    diag.rcond_estimate,
                    diag.class_count,
                    diag.status,
                    diag.error,
                )
            })
            .collect();

        Ok((
            output.betas.into_pyarray(py),
            diagnostics,
            (
                output.permutation_count,
                output.voxel_count,
                output.basis_count,
                output.trial_count,
            ),
        ))
    }

    #[pyo3(signature = (labelings, path, *, num_threads=None, block_size=None))]
    fn fit_many_npy(
        &self,
        py: Python<'_>,
        labelings: PyReadonlyArray2<'_, i32>,
        path: String,
        num_threads: Option<usize>,
        block_size: Option<usize>,
    ) -> PyNpyResult {
        let permutation_count = labelings.shape()[0];
        let labelings_data = extract_contiguous_labelings(&labelings)?;
        let options = PermutationBatchOptions {
            num_threads,
            block_size,
        };
        let output = py
            .allow_threads(move || {
                self.inner.fit_many_to_npy_with_options(
                    labelings_data,
                    permutation_count,
                    &path,
                    options,
                )
            })
            .map_err(map_solver_error)?;

        Ok((
            output.path.to_string_lossy().into_owned(),
            output.diagnostics_path.to_string_lossy().into_owned(),
            output.dtype.to_string(),
            output.fortran_order,
            (
                output.permutation_count,
                output.voxel_count,
                output.basis_count,
                output.trial_count,
            ),
        ))
    }
}

fn derive_class_count(labels: &[i32]) -> Result<usize, StglmError> {
    for (index, &label) in labels.iter().enumerate() {
        if label < 0 {
            return Err(StglmError::InvalidLabel {
                index,
                value: label,
                n_classes: 0,
            });
        }
    }

    labels
        .iter()
        .copied()
        .max()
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

fn extract_fortran_matrix<'py>(
    name: &'static str,
    array: &'py PyReadonlyArray2<'py, f64>,
) -> PyResult<&'py [f64]> {
    let shape = array.shape();
    let strides = array.as_array().strides().to_vec();
    if shape[0] == 0 || shape[1] == 0 {
        return Err(StglmInputError::new_err(format!(
            "{name} must not be empty"
        )));
    }
    let singleton_axis = shape[0] == 1 || shape[1] == 1;
    let fortran_contiguous = strides[0] == 1 && (singleton_axis || strides[1] == shape[0] as isize);
    if !fortran_contiguous {
        return Err(StglmInputError::new_err(format!(
            "{name} must be Fortran-contiguous before entering Rust"
        )));
    }
    let len = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| StglmInputError::new_err(format!("{name} shape overflows")))?;
    Ok(unsafe { slice::from_raw_parts(array.as_array().as_ptr(), len) })
}

fn extract_c_tensor<'py>(
    name: &'static str,
    array: &'py PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<&'py [f64]> {
    let shape = array.shape();
    let strides = array.as_array().strides().to_vec();
    if shape.contains(&0) {
        return Err(StglmInputError::new_err(format!(
            "{name} must not be empty"
        )));
    }
    let c_contiguous = match shape {
        [_n, t] => strides[0] == *t as isize && strides[1] == 1,
        [_n, b, t] => {
            strides[0] == (*b * *t) as isize && strides[1] == *t as isize && strides[2] == 1
        }
        _ => {
            return Err(StglmInputError::new_err(format!(
                "{name} must be 2-D or 3-D before entering Rust"
            )))
        }
    };
    if !c_contiguous {
        return Err(StglmInputError::new_err(format!(
            "{name} must be C-contiguous before entering Rust"
        )));
    }
    let len = shape
        .iter()
        .try_fold(1usize, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| StglmInputError::new_err(format!("{name} shape overflows")))?;
    Ok(unsafe { slice::from_raw_parts(array.as_array().as_ptr(), len) })
}

fn extract_contiguous_labels<'py>(array: &'py PyReadonlyArray1<'py, i32>) -> PyResult<&'py [i32]> {
    let shape = array.shape();
    if shape[0] == 0 {
        return Err(StglmInputError::new_err("labels must not be empty"));
    }
    if array.as_array().strides()[0] != 1 {
        return Err(StglmInputError::new_err(
            "labels must be contiguous before entering Rust",
        ));
    }
    Ok(unsafe { slice::from_raw_parts(array.as_array().as_ptr(), shape[0]) })
}

fn extract_contiguous_labelings<'py>(
    array: &'py PyReadonlyArray2<'py, i32>,
) -> PyResult<&'py [i32]> {
    if !array.is_c_contiguous() {
        return Err(StglmInputError::new_err(
            "labelings must be C-contiguous before entering Rust",
        ));
    }
    let shape = array.shape();
    let len = shape[0]
        .checked_mul(shape[1])
        .ok_or_else(|| StglmInputError::new_err("labelings shape overflows"))?;
    Ok(unsafe { slice::from_raw_parts(array.as_array().as_ptr(), len) })
}

fn map_solver_error(err: StglmError) -> PyErr {
    match err {
        StglmError::ShapeMismatch { .. }
        | StglmError::InvalidLabel { .. }
        | StglmError::InvalidOption { .. }
        | StglmError::Io { .. } => StglmInputError::new_err(err.to_string()),
        _ => StglmSolverError::new_err(err.to_string()),
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_normalized, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_permutation_fit_normalized, m)?)?;
    m.add_class::<PreparedPermutationFit>()?;
    m.add("StglmError", m.py().get_type::<StglmErrorPy>())?;
    m.add("StglmInputError", m.py().get_type::<StglmInputError>())?;
    m.add("StglmSolverError", m.py().get_type::<StglmSolverError>())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::run_fit_from_slices;
    use stglm_core::error::StglmError;
    use stglm_core::fit_class_lss;
    use stglm_core::types::FitOptions;
    use stglm_core::ProblemDims;

    #[allow(clippy::type_complexity)]
    fn scalar_fixture() -> (
        Vec<f64>,
        (usize, usize),
        Vec<f64>,
        Vec<usize>,
        Vec<i32>,
        Vec<f64>,
        (usize, usize),
    ) {
        let t = 8;
        let p = 1;
        let n = 4;
        let v = 2;

        let x = vec![1.0; t * p];
        let c = vec![
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.0,
        ];
        let labels = vec![0, 1, 0, 1];
        let y = vec![
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4,
        ];

        (x, (t, p), c, vec![n, t], labels, y, (t, v))
    }

    #[test]
    fn scalar_bridge_matches_core_output() {
        let (x, x_shape, c, c_shape, labels, y, y_shape) = scalar_fixture();
        let bridged = run_fit_from_slices(
            &x,
            x_shape,
            &c,
            c_shape.clone(),
            &labels,
            &y,
            y_shape,
            1e-10,
            256,
        )
        .unwrap();

        let dims = ProblemDims {
            t: x_shape.0,
            p: x_shape.1,
            n: c_shape[0],
            b: 1,
            k: 2,
            v: y_shape.1,
        };
        let x_core = stglm_core::ColMajorMatrix::from_vec(dims.t, dims.p, x).unwrap();
        let c_core = stglm_core::ColMajorTensor3::from_vec(dims.t, dims.n, dims.b, c).unwrap();
        let y_core = stglm_core::ColMajorMatrix::from_vec(dims.t, dims.v, y).unwrap();
        let direct = fit_class_lss(
            &x_core,
            &c_core,
            &labels,
            &y_core,
            dims,
            FitOptions::default(),
        )
        .unwrap();

        assert_eq!(bridged.betas, direct.betas);
        assert_eq!(bridged.dims, direct.dims);
        assert_eq!(bridged.diagnostics, direct.diagnostics);
    }

    #[test]
    fn block_shape_sets_basis_dimension() {
        let t = 8;
        let x = vec![1.0; t];
        let c = vec![
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.0, 0.0,
        ];
        let labels = vec![0, 1, 0, 1];
        let y = vec![
            0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4,
        ];

        let bridged = run_fit_from_slices(
            &x,
            (t, 1),
            &c,
            vec![4, 2, t],
            &labels,
            &y,
            (t, 2),
            1e-10,
            256,
        )
        .unwrap();

        assert_eq!(bridged.dims.b, 2);
        assert_eq!(bridged.betas.len(), 4 * 2 * 2);
    }

    #[test]
    fn negative_labels_are_rejected_before_class_count_derivation() {
        let (x, x_shape, c, c_shape, mut labels, y, y_shape) = scalar_fixture();
        labels[1] = -1;

        let err = run_fit_from_slices(&x, x_shape, &c, c_shape, &labels, &y, y_shape, 1e-10, 256)
            .unwrap_err();

        assert_eq!(
            err,
            StglmError::InvalidLabel {
                index: 1,
                value: -1,
                n_classes: 0,
            }
        );
    }
}
