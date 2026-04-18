mod support;

use approx::assert_relative_eq;
use stglm_core::fit_class_lss;
use support::{small_scalar_fixture, trialwise_direct_ols};

#[test]
fn scalar_fast_path_matches_direct_ols() {
    let fixture = small_scalar_fixture();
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

#[test]
fn scalar_chunked_apply_matches_unchunked_apply() {
    let mut fixture = small_scalar_fixture();
    fixture.opts.voxel_chunk_size = 1;
    let chunked = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    fixture.opts.voxel_chunk_size = 64;
    let full = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    for (lhs, rhs) in chunked.betas.iter().zip(full.betas.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
    }
}

#[test]
fn scalar_reduced_apply_matches_default_apply() {
    let fixture = small_scalar_fixture();

    let default_fit = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    let mut reduced_opts = fixture.opts;
    reduced_opts.use_reduced_apply = true;
    let reduced_fit = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        reduced_opts,
    )
    .unwrap();

    assert_eq!(default_fit.diagnostics, reduced_fit.diagnostics);
    for (lhs, rhs) in default_fit.betas.iter().zip(reduced_fit.betas.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-8);
    }
}

#[test]
fn one_class_case_matches_block_dispatch() {
    let mut fixture = small_scalar_fixture();
    fixture.labels = vec![0, 0, 0, 0];
    fixture.dims.k = 1;

    let fit = fit_class_lss(
        &fixture.x,
        &fixture.c,
        &fixture.labels,
        &fixture.y,
        fixture.dims,
        fixture.opts,
    )
    .unwrap();

    assert_eq!(fit.betas.len(), fixture.dims.n * fixture.dims.v);
}
