mod support;

use stglm_core::{
    fit_class_lss, ColMajorMatrix, ColMajorTensor3, FitOptions, FitOutput,
    PreparedPermutationProblem, ProblemDims,
};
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

const T: usize = 400;
const N: usize = 30;
const V: usize = 2;
const EVENT_LEN: usize = 15;
const SCALES: [f64; 7] = [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6];

/// Small deterministic generator, so the tests need no extra dependency.
struct Lcg(u64);

impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Randomly timed events with an intercept and linear drift. Basis 0 is a half
/// sine and basis 1 its derivative; column `b` is multiplied by
/// `basis_scales[b]`. With `duplicate`, trials 0 and 1 are identical and form
/// the whole of class 0, so neither can be estimated.
struct EventDesign {
    x: ColMajorMatrix,
    c: ColMajorTensor3,
    y: ColMajorMatrix,
    labels: Vec<i32>,
    dims: ProblemDims,
}

fn event_design(seed: u64, basis_scales: &[f64], duplicate: bool) -> EventDesign {
    let mut rng = Lcg(seed);
    let basis = basis_scales.len();

    let mut x = vec![1.0; T];
    x.extend((0..T).map(|t| 2.0 * t as f64 / (T - 1) as f64 - 1.0));

    // Distinct onsets, so that only the requested duplicate is degenerate.
    let mut onsets: Vec<usize> = Vec::with_capacity(N);
    while onsets.len() < N {
        let onset = (rng.uniform() * (T - EVENT_LEN) as f64) as usize;
        if !onsets.contains(&onset) {
            onsets.push(onset);
        }
    }
    if duplicate {
        onsets[1] = onsets[0];
    }
    let mut c = vec![0.0; T * N * basis];
    for (b, &scale) in basis_scales.iter().enumerate() {
        for (trial, &onset) in onsets.iter().enumerate() {
            for sample in 0..EVENT_LEN {
                let phase = std::f64::consts::PI * (sample + 1) as f64 / (EVENT_LEN + 1) as f64;
                let value = if b == 0 { phase.sin() } else { phase.cos() };
                c[(trial * basis + b) * T + onset + sample] = scale * value;
            }
        }
    }

    let y = (0..T * V).map(|_| rng.uniform() - 0.5).collect();
    let labels = (0..N)
        .map(|trial| if trial < 2 { 0 } else { 1 + (trial % 2) as i32 })
        .collect();

    EventDesign {
        x: ColMajorMatrix::from_vec(T, 2, x).unwrap(),
        c: ColMajorTensor3::from_vec(T, N, basis, c).unwrap(),
        y: ColMajorMatrix::from_vec(T, V, y).unwrap(),
        labels,
        dims: ProblemDims {
            t: T,
            p: 2,
            n: N,
            b: basis,
            k: 3,
            v: V,
        },
    }
}

/// Fits by the direct path, the one-shot reduced path and the prepared path.
fn fit_all_paths(design: &EventDesign, rank_tol: f64) -> Vec<(&'static str, FitOutput)> {
    let opts = FitOptions {
        rank_tol,
        ..FitOptions::default()
    };
    let reduced_opts = FitOptions {
        use_reduced_apply: true,
        ..opts
    };
    let one_shot = |opts| {
        fit_class_lss(
            &design.x,
            &design.c,
            &design.labels,
            &design.y,
            design.dims,
            opts,
        )
        .unwrap()
    };
    let prepared = PreparedPermutationProblem::new(&design.x, &design.c, &design.y, opts)
        .unwrap()
        .fit(&design.labels)
        .unwrap();
    vec![
        ("direct", one_shot(opts)),
        ("reduced", one_shot(reduced_opts)),
        ("prepared", prepared),
    ]
}

/// Checks that exactly the trials in `invalid` are NaN in every basis and voxel.
fn assert_invalid_trials(fit: &FitOutput, invalid: &[usize], context: &str) {
    assert_eq!(
        fit.diagnostics.invalid_trial_count,
        invalid.len(),
        "invalid trial count, {context}"
    );
    for (idx, beta) in fit.betas.iter().enumerate() {
        let trial = idx % N;
        if invalid.contains(&trial) {
            assert!(beta.is_nan(), "trial {trial} should be NaN, {context}");
        } else {
            assert!(
                beta.is_finite(),
                "trial {trial} should be finite, {context}"
            );
        }
    }
}

#[test]
fn duplicate_trial_class_is_invalid_at_every_scale() {
    for basis in [1, 2] {
        for scale in SCALES {
            for seed in 0..5 {
                let design = event_design(seed, &vec![scale; basis], true);
                // The second tolerance is below rounding error, so it relies on
                // the built-in floor.
                for rank_tol in [1e-10, 1e-16] {
                    for (path, fit) in fit_all_paths(&design, rank_tol) {
                        let context = format!(
                            "B={basis} scale={scale:e} seed={seed} tol={rank_tol:e} {path}"
                        );
                        assert_invalid_trials(&fit, &[0, 1], &context);
                    }
                }
            }
        }
    }
}

fn assert_betas_scale_inversely(basis_scales: &[f64]) {
    let basis = basis_scales.len();
    for seed in 0..5 {
        let reference = fit_all_paths(&event_design(seed, &vec![1.0; basis], false), 1e-10);
        let scaled = fit_all_paths(&event_design(seed, basis_scales, false), 1e-10);
        for ((path, reference), (_, scaled)) in reference.iter().zip(&scaled) {
            let context = format!("scales={basis_scales:?} seed={seed} {path}");
            assert_invalid_trials(reference, &[], &context);
            assert_invalid_trials(scaled, &[], &context);
            for (idx, (lhs, rhs)) in reference.betas.iter().zip(&scaled.betas).enumerate() {
                let rescaled = rhs * basis_scales[(idx / N) % basis];
                assert!(
                    (lhs - rescaled).abs() <= 1e-7 * lhs.abs().max(1.0),
                    "{lhs} != {rescaled} at {idx}, {context}"
                );
            }
        }
    }
}

#[test]
fn ordinary_trials_stay_valid_and_betas_scale_inversely_with_c() {
    for scale in SCALES {
        assert_betas_scale_inversely(&[scale]);
        assert_betas_scale_inversely(&[scale, scale]);
    }
}

#[test]
fn basis_columns_may_have_different_units() {
    for scale in [1e-6, 1e-3, 1e3, 1e6] {
        assert_betas_scale_inversely(&[1.0, scale]);
        assert_betas_scale_inversely(&[scale, 1.0]);
    }
}

#[test]
fn all_zero_trial_is_invalid() {
    for basis in [1, 2] {
        for scale in SCALES {
            let mut design = event_design(1, &vec![scale; basis], false);
            // Trial 5 has no signal in its last basis column.
            let mut c = design.c.as_slice().to_vec();
            let start = (5 * basis + basis - 1) * T;
            c[start..start + T].fill(0.0);
            design.c = ColMajorTensor3::from_vec(T, N, basis, c).unwrap();
            for (path, fit) in fit_all_paths(&design, 1e-10) {
                assert_invalid_trials(&fit, &[5], &format!("B={basis} scale={scale:e} {path}"));
            }
        }
    }
}
