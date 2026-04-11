use approx::assert_relative_eq;
use stglm_core::linalg::{Decomposition, PivotedQr};
use stglm_core::matrix::ColMajorMatrix;

#[test]
fn solve_many_matches_known_least_squares_solution() {
    let a = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0, 0.0, 1.0, //
            0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let rhs = ColMajorMatrix::from_vec(3, 1, vec![1.0, 2.0, 2.5]).unwrap();
    let qr = PivotedQr::factorize(&a, 1e-12).unwrap();
    let x = qr.solve_many(&rhs).unwrap();

    assert_relative_eq!(x.as_slice()[0], 0.833333333333, epsilon = 1e-9);
    assert_relative_eq!(x.as_slice()[1], 1.833333333333, epsilon = 1e-9);
}

#[test]
fn project_many_returns_residual_orthogonal_to_a() {
    let a = ColMajorMatrix::from_vec(
        4,
        2,
        vec![
            1.0, 0.0, 1.0, 0.0, //
            0.0, 1.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    let rhs = ColMajorMatrix::from_vec(4, 1, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let qr = PivotedQr::factorize(&a, 1e-12).unwrap();
    let residual = qr.project_many(&rhs).unwrap();

    let dot0 = residual.as_slice()[0] + residual.as_slice()[2];
    let dot1 = residual.as_slice()[1] + residual.as_slice()[3];
    assert_relative_eq!(dot0, 0.0, epsilon = 1e-9);
    assert_relative_eq!(dot1, 0.0, epsilon = 1e-9);
}

#[test]
fn selected_solution_rows_return_requested_pseudoinverse_rows() {
    let a = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0, 0.0, 1.0, //
            0.0, 1.0, 1.0,
        ],
    )
    .unwrap();
    let qr = PivotedQr::factorize(&a, 1e-12).unwrap();
    let rows = qr.selected_solution_rows(1, 1).unwrap();

    assert_eq!(rows.rows(), 1);
    assert_eq!(rows.cols(), 3);
    assert_relative_eq!(rows.as_slice()[0], -1.0 / 3.0, epsilon = 1e-9);
    assert_relative_eq!(rows.as_slice()[1], 2.0 / 3.0, epsilon = 1e-9);
    assert_relative_eq!(rows.as_slice()[2], 1.0 / 3.0, epsilon = 1e-9);
}

#[test]
fn factorization_handles_widely_scaled_columns() {
    let a = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0e-8, 0.0, 0.0, //
            1.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    let rhs = ColMajorMatrix::from_vec(3, 1, vec![3.0 + 2.0e-8, 0.0, 3.0]).unwrap();
    let qr = PivotedQr::factorize(&a, 1.0e-12).unwrap();
    let x = qr.solve_many(&rhs).unwrap();

    assert_eq!(qr.rank(), 2);
    assert_relative_eq!(x.as_slice()[0], 2.0, epsilon = 1e-8);
    assert_relative_eq!(x.as_slice()[1], 3.0, epsilon = 1e-8);
}

#[test]
fn rank_estimate_scales_with_factorization_magnitude() {
    let a_small = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0, 0.0, 0.0, //
            1.0e-8, 0.0, 0.0,
        ],
    )
    .unwrap();
    let a_large = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0e8, 0.0, 0.0, //
            1.0, 0.0, 0.0,
        ],
    )
    .unwrap();

    let qr_small = PivotedQr::factorize(&a_small, 1.0e-6).unwrap();
    let qr_large = PivotedQr::factorize(&a_large, 1.0e-6).unwrap();

    assert_eq!(qr_small.rank(), 1);
    assert_eq!(qr_large.rank(), 1);
    assert_relative_eq!(
        qr_small.rcond_estimate(),
        qr_large.rcond_estimate(),
        epsilon = 1.0e-12
    );
}

#[test]
fn selected_solution_rows_reject_rank_deficient_factorizations() {
    let a = ColMajorMatrix::from_vec(
        3,
        2,
        vec![
            1.0, 0.0, 1.0, //
            1.0, 0.0, 1.0,
        ],
    )
    .unwrap();
    let qr = PivotedQr::factorize(&a, 1.0e-12).unwrap();
    let err = qr.selected_solution_rows(0, 1).unwrap_err();

    assert!(matches!(err, stglm_core::StglmError::ShapeMismatch { .. }));
}
