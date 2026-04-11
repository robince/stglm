mod support;

use approx::assert_relative_eq;
use stglm_core::{fit_class_lss, PreparedPermutationProblem};
use support::{small_multibasis_fixture, trialwise_direct_ols};

#[test]
fn repeated_one_shot_fit_matches_direct_ols_under_label_permutations() {
    let mut fixture = small_multibasis_fixture();

    for labels in [vec![0, 1, 0, 1], vec![1, 0, 1, 0], vec![0, 0, 1, 1]] {
        fixture.labels = labels;
        let fit = fit_class_lss(
            &fixture.x,
            &fixture.c,
            &fixture.labels,
            &fixture.y,
            fixture.dims,
            fixture.opts,
        )
        .unwrap();
        let direct = trialwise_direct_ols(&fixture);

        for (lhs, rhs) in fit.betas.iter().zip(direct.iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
        }
    }
}

#[test]
fn prepared_single_fit_matches_repeated_one_shot_fit() {
    let fixture = small_multibasis_fixture();
    let prepared = PreparedPermutationProblem::new(
        fixture.x.clone(),
        fixture.c.clone(),
        fixture.y.clone(),
        fixture.opts,
    )
    .unwrap();
    let labelings = [vec![0, 1, 0, 1], vec![1, 0, 1, 0], vec![0, 0, 1, 1]];

    for labels in labelings {
        let one_shot = fit_class_lss(
            &fixture.x,
            &fixture.c,
            &labels,
            &fixture.y,
            support::dims_from_labels(&fixture, &labels),
            fixture.opts,
        )
        .unwrap();
        let prepared_fit = prepared.fit(&labels).unwrap();

        assert_eq!(one_shot.dims, prepared_fit.dims);
        assert_eq!(one_shot.diagnostics, prepared_fit.diagnostics);
        for (lhs, rhs) in one_shot.betas.iter().zip(prepared_fit.betas.iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
        }
    }
}

#[test]
fn prepared_batch_continues_past_relabel_local_failures() {
    let x = stglm_core::ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]).unwrap();
    let c = stglm_core::ColMajorTensor3::from_vec(
        6,
        4,
        2,
        vec![
            1.0, 0.1, 0.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.2, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.1, 0.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, 0.2, 0.0, //
            0.0, 0.0, 0.0, 0.0, 1.0, 0.1, //
            0.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
            0.5, 0.0, 0.1, 0.0, 0.0, 0.0, //
            0.0, 0.5, 0.0, 0.1, 0.0, 0.0,
        ],
    )
    .unwrap();
    let y = stglm_core::ColMajorMatrix::from_vec(6, 1, vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.2]).unwrap();
    let prepared =
        PreparedPermutationProblem::new(x, c, y, stglm_core::FitOptions::default()).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        0, 1, 2, 3, //
        1, 0, 1, 0,
    ];

    let batch = prepared.fit_many(&labelings, 3).unwrap();

    assert_eq!(batch.permutation_count, 3);
    assert_eq!(batch.diagnostics.len(), 3);
    assert!(batch.diagnostics[0].error.is_none());
    assert!(batch.diagnostics[1].error.is_some());
    assert!(batch.diagnostics[2].error.is_none());

    let single_len = 8;
    assert!(batch.betas[single_len..2 * single_len]
        .iter()
        .all(|value| value.is_nan()));
}
