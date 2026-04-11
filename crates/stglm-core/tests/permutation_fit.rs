mod support;

use approx::assert_relative_eq;
use stglm_core::fit_class_lss;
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
