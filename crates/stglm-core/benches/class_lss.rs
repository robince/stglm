#[path = "../tests/support/mod.rs"]
mod support;

use criterion::{criterion_group, criterion_main, Criterion};
use stglm_core::fit_class_lss;
use support::{benchmark_fixture_b1, benchmark_fixture_b2, benchmark_fixture_b3};
use support::{long_t_fixture_b1, long_t_fixture_b1_small_v};

fn bench_scalar(c: &mut Criterion) {
    let fixture = benchmark_fixture_b1();
    c.bench_function("scalar_b1", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                fixture.opts,
            )
            .unwrap();
        })
    });
}

fn bench_hrf_derivative(c: &mut Criterion) {
    let fixture = benchmark_fixture_b2();
    c.bench_function("block_b2", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                fixture.opts,
            )
            .unwrap();
        })
    });
}

fn bench_triple_basis(c: &mut Criterion) {
    let fixture = benchmark_fixture_b3();
    c.bench_function("block_b3", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                fixture.opts,
            )
            .unwrap();
        })
    });
}

fn bench_long_t_fit(c: &mut Criterion) {
    let fixture = long_t_fixture_b1_small_v();
    c.bench_function("long_t_fit_b1_v64", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                fixture.opts,
            )
            .unwrap();
        })
    });
}

fn bench_long_t_fit_setup_dominant(c: &mut Criterion) {
    let fixture = long_t_fixture_b1();
    let mut opts = fixture.opts;
    opts.voxel_chunk_size = 1;

    c.bench_function("long_t_fit_b1_v512_setup_dominant", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                opts,
            )
            .unwrap();
        })
    });
}

fn bench_long_t_fit_apply_heavy(c: &mut Criterion) {
    let fixture = long_t_fixture_b1();

    c.bench_function("long_t_fit_b1_v512_apply_heavy", |b| {
        b.iter(|| {
            fit_class_lss(
                &fixture.x,
                &fixture.c,
                &fixture.labels,
                &fixture.y,
                fixture.dims,
                fixture.opts,
            )
            .unwrap();
        })
    });
}

criterion_group!(
    benches,
    bench_scalar,
    bench_hrf_derivative,
    bench_triple_basis,
    bench_long_t_fit,
    bench_long_t_fit_setup_dominant,
    bench_long_t_fit_apply_heavy
);
criterion_main!(benches);
