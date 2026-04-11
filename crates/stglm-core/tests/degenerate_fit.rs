mod support;

use stglm_core::fit_class_lss;
use support::{degenerate_trial_fixture, empty_class_fixture, singleton_class_fixture};

#[test]
fn empty_class_does_not_crash_fit() {
    let fixture = empty_class_fixture();
    let result = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    );

    assert!(result.is_ok());
}

#[test]
fn singleton_class_returns_output_for_all_trials() {
    let fixture = singleton_class_fixture();
    let result = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    assert_eq!(
        result.betas.len(),
        fixture.dims.n * fixture.dims.b * fixture.dims.v
    );
}

#[test]
fn degenerate_trial_produces_nan_betas() {
    let fixture = degenerate_trial_fixture();
    let result = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    // Trial 1 is the sole member of class 1, so G_1 is singular.
    assert!(result.diagnostics.invalid_trial_count > 0);

    // Invalid trial's betas must be NaN.
    let trial = 1;
    for voxel in 0..fixture.dims.v {
        for basis in 0..fixture.dims.b {
            let idx = trial + fixture.dims.n * (basis + fixture.dims.b * voxel);
            assert!(
                result.betas[idx].is_nan(),
                "expected NaN for invalid trial 1"
            );
        }
    }

    // Valid trials must not be NaN.
    for trial in [0, 2] {
        for voxel in 0..fixture.dims.v {
            for basis in 0..fixture.dims.b {
                let idx = trial + fixture.dims.n * (basis + fixture.dims.b * voxel);
                assert!(
                    result.betas[idx].is_finite(),
                    "expected finite for valid trial {trial}"
                );
            }
        }
    }
}
