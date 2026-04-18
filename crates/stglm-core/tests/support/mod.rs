use nalgebra::{DMatrix, DVector};
use stglm_core::matrix::{ColMajorMatrix, ColMajorTensor3};
use stglm_core::types::{FitOptions, ProblemDims};

#[allow(dead_code)]
pub struct Fixture {
    pub x: ColMajorMatrix,
    pub c: ColMajorTensor3,
    pub labels: Vec<i32>,
    pub y: ColMajorMatrix,
    pub dims: ProblemDims,
    pub opts: FitOptions,
}

#[allow(dead_code)]
pub fn small_scalar_fixture() -> Fixture {
    fixture_with_basis(1)
}

#[allow(dead_code)]
pub fn small_multibasis_fixture() -> Fixture {
    fixture_with_basis(2)
}

#[allow(dead_code)]
pub fn small_triple_basis_fixture() -> Fixture {
    fixture_with_basis(3)
}

#[allow(dead_code)]
pub fn benchmark_fixture_b1() -> Fixture {
    synthetic_fixture(256, 120, 1, 4, 2_048)
}

#[allow(dead_code)]
pub fn benchmark_fixture_b2() -> Fixture {
    synthetic_fixture(256, 120, 2, 4, 2_048)
}

#[allow(dead_code)]
pub fn benchmark_fixture_b3() -> Fixture {
    synthetic_fixture(256, 120, 3, 4, 2_048)
}

#[allow(dead_code)]
pub fn long_t_fixture_b1() -> Fixture {
    long_t_fixture(10_800, 469, 1, 8, 512)
}

#[allow(dead_code)]
pub fn long_t_fixture_b1_small_v() -> Fixture {
    long_t_fixture(10_800, 469, 1, 8, 64)
}

#[allow(dead_code)]
pub fn empty_class_fixture() -> Fixture {
    let mut fixture = synthetic_fixture(32, 8, 1, 3, 16);
    fixture.labels = vec![0, 1, 0, 1, 0, 1, 0, 1];
    fixture
}

#[allow(dead_code)]
pub fn singleton_class_fixture() -> Fixture {
    let mut fixture = synthetic_fixture(32, 8, 1, 3, 16);
    fixture.labels = vec![0, 0, 0, 0, 1, 1, 1, 2];
    fixture
}

/// Fixture where one trial is the sole member of its class, making G_i
/// singular. Used to verify that invalid trials produce NaN output.
#[allow(dead_code)]
pub fn degenerate_trial_fixture() -> Fixture {
    // 3 trials, labels [0, 1, 0]: trial 1 is sole member of class 1,
    // so S_1 = C_1 and QC_1 = 0, making G_1 singular.
    let t = 6;
    let x = ColMajorMatrix::from_vec(t, 1, vec![1.0; t]).unwrap();
    let c = ColMajorTensor3::from_vec(
        t,
        3,
        1,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            0.0,
        ],
    )
    .unwrap();
    let y = ColMajorMatrix::from_vec(
        t,
        2,
        vec![0.2, 0.4, 0.8, 0.0, 0.0, 0.0, 1.0, 1.2, 1.4, 0.0, 0.0, 0.0],
    )
    .unwrap();
    let dims = ProblemDims {
        t,
        p: 1,
        n: 3,
        b: 1,
        k: 2,
        v: 2,
    };
    Fixture {
        x,
        c,
        labels: vec![0, 1, 0],
        y,
        dims,
        opts: FitOptions::default(),
    }
}

#[allow(dead_code)]
pub fn trialwise_direct_ols(fixture: &Fixture) -> Vec<f64> {
    let mut out = vec![0.0; fixture.dims.n * fixture.dims.b * fixture.dims.v];

    for trial in 0..fixture.dims.n {
        let design = build_trial_design(fixture, trial);
        let trial_basis_start = design.ncols() - fixture.dims.b;
        let svd = design.svd(true, true);

        for voxel in 0..fixture.dims.v {
            let y = DVector::from_column_slice(
                &fixture.y.as_slice()[voxel * fixture.dims.t..(voxel + 1) * fixture.dims.t],
            );
            let beta = svd.solve(&y, 1e-12).unwrap_or_else(|err| {
                panic!("direct OLS solve failed for trial {trial}, voxel {voxel}: {err}")
            });

            for basis in 0..fixture.dims.b {
                let out_index = trial + fixture.dims.n * (basis + fixture.dims.b * voxel);
                out[out_index] = beta[trial_basis_start + basis];
            }
        }
    }

    out
}

#[allow(dead_code)]
pub fn dims_from_labels(fixture: &Fixture, labels: &[i32]) -> ProblemDims {
    let k = labels
        .iter()
        .copied()
        .max()
        .map(|value| value as usize + 1)
        .unwrap_or(0);
    ProblemDims {
        t: fixture.dims.t,
        p: fixture.dims.p,
        n: fixture.dims.n,
        b: fixture.dims.b,
        k,
        v: fixture.dims.v,
    }
}

/// Build OLS test fixtures with 4 trials and labels [0,1,0,1] so that every
/// class has at least 2 members (no singleton-class degeneracy).
fn fixture_with_basis(basis: usize) -> Fixture {
    let n = 4;
    let k = 2;
    // T must be > p + K*B (for non-degenerate base matrix) and large enough
    // to fit non-overlapping trial spike patterns.
    let t = (1 + k * basis + basis + 1).max(n * basis + basis).max(8);

    let x = ColMajorMatrix::from_vec(t, 1, vec![1.0; t]).unwrap();

    let mut c_data = vec![0.0; t * n * basis];
    for trial in 0..n {
        for b in 0..basis {
            let col = trial * basis + b;
            let main_row = trial * basis + b;
            c_data[col * t + main_row] = 1.0;
            let decay_row = trial * basis + b + basis;
            if decay_row < t {
                c_data[col * t + decay_row] = 0.1 * (b + 1) as f64;
            }
        }
    }
    let c = ColMajorTensor3::from_vec(t, n, basis, c_data).unwrap();

    let mut y_data = vec![0.0; t * 2];
    for i in 0..t {
        y_data[i] = 0.2 + 0.1 * i as f64;
        y_data[t + i] = 1.0 + 0.2 * i as f64;
    }
    let y = ColMajorMatrix::from_vec(t, 2, y_data).unwrap();

    let dims = ProblemDims {
        t,
        p: 1,
        n,
        b: basis,
        k,
        v: 2,
    };

    Fixture {
        x,
        c,
        labels: vec![0, 1, 0, 1],
        y,
        dims,
        opts: FitOptions::default(),
    }
}

fn synthetic_fixture(t: usize, n: usize, b: usize, k: usize, v: usize) -> Fixture {
    let x = ColMajorMatrix::from_vec(t, 1, vec![1.0; t]).unwrap();

    let mut c_data = vec![0.0; t * n * b];
    for trial in 0..n {
        for basis in 0..b {
            let row = (trial * 3 + basis) % t;
            c_data[(trial * b + basis) * t + row] = 1.0;
        }
    }
    let c = ColMajorTensor3::from_vec(t, n, b, c_data).unwrap();

    let labels = (0..n).map(|trial| (trial % k) as i32).collect::<Vec<_>>();
    let y = ColMajorMatrix::from_vec(t, v, vec![0.25; t * v]).unwrap();
    let dims = ProblemDims {
        t,
        p: 1,
        n,
        b,
        k,
        v,
    };

    Fixture {
        x,
        c,
        labels,
        y,
        dims,
        opts: FitOptions {
            rank_tol: 1e-10,
            voxel_chunk_size: 128,
            use_reduced_apply: false,
        },
    }
}

fn long_t_fixture(t: usize, n: usize, b: usize, k: usize, v: usize) -> Fixture {
    let mut x_data = vec![0.0; t * 5];
    for row in 0..t {
        let time = row as f64 / t as f64;
        x_data[row] = 1.0;
        x_data[t + row] = time;
        x_data[2 * t + row] = (2.0 * std::f64::consts::PI * time).sin();
        x_data[3 * t + row] = (2.0 * std::f64::consts::PI * time).cos();
        x_data[4 * t + row] = if row % 2 == 0 { 1.0 } else { -1.0 };
    }
    let x = ColMajorMatrix::from_vec(t, 5, x_data).unwrap();

    let support = 24usize;
    let mut c_data = vec![0.0; t * n * b];
    for trial in 0..n {
        for basis in 0..b {
            let col = trial * b + basis;
            let start = (trial * 23 + basis * 7) % (t - support);
            for offset in 0..support {
                let row = start + offset;
                let rise = (offset + 1) as f64 / support as f64;
                let fall = (support - offset) as f64 / support as f64;
                c_data[col * t + row] = rise.min(fall) + 0.05 * basis as f64;
            }
        }
    }
    let c = ColMajorTensor3::from_vec(t, n, b, c_data).unwrap();

    let labels = (0..n).map(|trial| (trial % k) as i32).collect::<Vec<_>>();

    let mut y_data = vec![0.0; t * v];
    for voxel in 0..v {
        let voxel_scale = 1.0 + voxel as f64 / v as f64;
        for row in 0..t {
            let time = row as f64 / t as f64;
            let signal = 0.1 * voxel_scale
                + 0.02 * row as f64 / t as f64
                + 0.03 * (6.0 * std::f64::consts::PI * time).sin()
                + 0.02 * (3.0 * std::f64::consts::PI * time).cos();
            y_data[voxel * t + row] = signal;
        }
    }
    let y = ColMajorMatrix::from_vec(t, v, y_data).unwrap();

    let dims = ProblemDims {
        t,
        p: 5,
        n,
        b,
        k,
        v,
    };

    Fixture {
        x,
        c,
        labels,
        y,
        dims,
        opts: FitOptions {
            rank_tol: 1e-10,
            voxel_chunk_size: 256,
            use_reduced_apply: false,
        },
    }
}

#[allow(dead_code)]
fn build_trial_design(fixture: &Fixture, trial: usize) -> DMatrix<f64> {
    let mut columns = Vec::with_capacity(1 + fixture.dims.k * fixture.dims.b + fixture.dims.b);
    columns.push(DVector::from_column_slice(
        &fixture.x.as_slice()[0..fixture.dims.t],
    ));

    for class in 0..fixture.dims.k {
        for basis in 0..fixture.dims.b {
            let mut class_sum = vec![0.0; fixture.dims.t];
            for other_trial in 0..fixture.dims.n {
                if other_trial != trial && fixture.labels[other_trial] as usize == class {
                    for (dst, src) in class_sum
                        .iter_mut()
                        .zip(fixture.c.column(other_trial, basis))
                    {
                        *dst += *src;
                    }
                }
            }
            columns.push(DVector::from_vec(class_sum));
        }
    }

    for basis in 0..fixture.dims.b {
        columns.push(DVector::from_column_slice(fixture.c.column(trial, basis)));
    }

    DMatrix::from_columns(&columns)
}
