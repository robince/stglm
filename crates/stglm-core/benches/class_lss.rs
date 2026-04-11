#[path = "../tests/support/mod.rs"]
mod support;

use criterion::{criterion_group, criterion_main, Criterion};
use stglm_core::fit_class_lss;
use support::{benchmark_fixture_b1, benchmark_fixture_b2, benchmark_fixture_b3};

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

criterion_group!(
    benches,
    bench_scalar,
    bench_hrf_derivative,
    bench_triple_basis
);
criterion_main!(benches);
