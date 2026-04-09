mod support;

use stglm_core::fit_class_lss;
use support::{empty_class_fixture, singleton_class_fixture};

#[test]
fn empty_class_does_not_crash_fit() {
    let fixture = empty_class_fixture();
    let result =
        fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts);

    assert!(result.is_ok());
}

#[test]
fn singleton_class_returns_output_for_all_trials() {
    let fixture = singleton_class_fixture();
    let result =
        fit_class_lss(&fixture.x, &fixture.c, &fixture.labels, &fixture.y, fixture.dims, fixture.opts)
            .unwrap();

    assert_eq!(result.betas.len(), fixture.dims.n * fixture.dims.b * fixture.dims.v);
}
