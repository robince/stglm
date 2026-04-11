mod support;

use stglm_core::fit::FitInputRef;
use stglm_core::matrix::{ColMajorMatrix, ColMajorTensor3};
use stglm_core::types::{FitOptions, ProblemDims};
use support::{small_scalar_fixture, trialwise_direct_ols};

#[test]
fn rejects_out_of_range_labels() {
    let x = ColMajorMatrix::from_vec(4, 1, vec![1.0, 1.0, 1.0, 1.0]).unwrap();
    let c =
        ColMajorTensor3::from_vec(4, 2, 1, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    let y = ColMajorMatrix::from_vec(4, 1, vec![0.1, 0.2, 0.3, 0.4]).unwrap();
    let dims = ProblemDims {
        t: 4,
        p: 1,
        n: 2,
        b: 1,
        k: 2,
        v: 1,
    };

    let err = FitInputRef::new(&x, &c, &[0, 2], &y, dims, FitOptions::default()).unwrap_err();

    assert!(format!("{err}").contains("label 2 at index 1 is outside 0..2"));
}

#[test]
fn accepts_trial_major_basis_column_order_for_t_b_n_layout() {
    let c = ColMajorTensor3::from_vec(
        3,
        2,
        2,
        vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 9.0, //
            10.0, 11.0, 12.0,
        ],
    )
    .unwrap();

    assert_eq!(c.column(1, 0), &[7.0, 8.0, 9.0]);
    assert_eq!(c.column(1, 1), &[10.0, 11.0, 12.0]);
}

#[test]
fn rejects_non_finite_values_and_shape_mismatches() {
    let x = ColMajorMatrix::from_vec(4, 1, vec![1.0, 1.0, f64::NAN, 1.0]).unwrap();
    let c =
        ColMajorTensor3::from_vec(4, 2, 1, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    let y = ColMajorMatrix::from_vec(4, 1, vec![0.1, 0.2, 0.3, 0.4]).unwrap();
    let dims = ProblemDims {
        t: 4,
        p: 1,
        n: 2,
        b: 1,
        k: 2,
        v: 1,
    };

    let err = FitInputRef::new(&x, &c, &[0, 1], &y, dims, FitOptions::default()).unwrap_err();

    assert!(format!("{err}").contains("non-finite values"));

    let bad_opts = FitOptions {
        voxel_chunk_size: 0,
        ..FitOptions::default()
    };
    let err = FitInputRef::new(
        &ColMajorMatrix::from_vec(4, 1, vec![1.0, 1.0, 1.0, 1.0]).unwrap(),
        &c,
        &[0, 1],
        &y,
        dims,
        bad_opts,
    )
    .unwrap_err();

    assert!(format!("{err}").contains("voxel_chunk_size"));
}

#[test]
fn accepts_label_gaps_when_effective_class_count_fits() {
    let x = ColMajorMatrix::from_vec(3, 1, vec![1.0, 1.0, 1.0]).unwrap();
    let c = ColMajorTensor3::from_vec(3, 2, 1, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
    let y = ColMajorMatrix::from_vec(3, 1, vec![0.1, 0.2, 0.3]).unwrap();
    let dims = ProblemDims {
        t: 3,
        p: 1,
        n: 2,
        b: 1,
        k: 3,
        v: 1,
    };

    let input = FitInputRef::new(&x, &c, &[0, 2], &y, dims, FitOptions::default());

    assert!(input.is_ok());
}

#[test]
fn direct_ols_reference_returns_one_value_per_trial() {
    let fixture = small_scalar_fixture();
    let direct = trialwise_direct_ols(&fixture);

    assert_eq!(
        direct.len(),
        fixture.dims.n * fixture.dims.b * fixture.dims.v
    );
}
