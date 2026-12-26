mod support;

use approx::assert_relative_eq;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use stglm_core::{
    fit_class_lss, PermutationBatchOptions, PermutationFitDiagnostics, PreparedPermutationProblem,
};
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
    let prepared =
        PreparedPermutationProblem::new(&fixture.x, &fixture.c, &fixture.y, fixture.opts).unwrap();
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
        PreparedPermutationProblem::new(&x, &c, &y, stglm_core::FitOptions::default()).unwrap();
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
    assert_eq!(batch.diagnostics[0].status, 0);
    assert_ne!(batch.diagnostics[1].status, 0);
    assert_eq!(batch.diagnostics[2].status, 0);

    let single_len = 8;
    assert!(batch.betas[single_len..2 * single_len]
        .iter()
        .all(|value| value.is_nan()));
}

#[test]
fn in_memory_batch_into_overwrites_failed_relabelings_with_nan() {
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
        PreparedPermutationProblem::new(&x, &c, &y, stglm_core::FitOptions::default()).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        0, 1, 2, 3,
    ];
    let single_len = 8;
    let expected = prepared.fit(&labelings[..4]).unwrap();

    // Cover both one block for the whole batch and one block per permutation.
    for block_size in [1, 2] {
        let sentinel = -12345.0;
        let mut betas = vec![sentinel; 2 * single_len];
        let mut diagnostics = vec![PermutationFitDiagnostics::default(); 2];
        prepared
            .fit_many_into_with_options(
                &labelings,
                2,
                &mut betas,
                &mut diagnostics,
                PermutationBatchOptions {
                    num_threads: Some(1),
                    block_size: Some(block_size),
                },
            )
            .unwrap();

        assert_eq!(diagnostics[0].status, 0);
        assert_ne!(diagnostics[1].status, 0);
        for (lhs, rhs) in betas[..single_len].iter().zip(expected.betas.iter()) {
            assert_eq!(lhs.to_bits(), rhs.to_bits());
        }
        assert!(betas[single_len..].iter().all(|value| value.is_nan()));
    }
}

#[test]
fn npy_batch_output_matches_in_memory_batch_output() {
    let fixture = small_multibasis_fixture();
    let prepared =
        PreparedPermutationProblem::new(&fixture.x, &fixture.c, &fixture.y, fixture.opts).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        1, 0, 1, 0, //
        0, 0, 1, 1,
    ];
    let batch = prepared.fit_many(&labelings, 3).unwrap();
    let output_path = unique_test_path("permutation-batch.npy");

    let npy = prepared
        .fit_many_to_npy(&labelings, 3, &output_path)
        .unwrap();
    let (beta_shape, beta_values) = load_npy_f64(&npy.path);
    let (diag_shape, diag_values) = load_npy_f64(&npy.diagnostics_path);

    assert_eq!(beta_shape, vec![3, 2, 2, 4]);
    assert_eq!(diag_shape, vec![3, 5]);
    assert_eq!(beta_values.len(), batch.betas.len());
    for (lhs, rhs) in beta_values.iter().zip(batch.betas.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
    }

    let expected_diag_rows: Vec<[f64; 5]> = batch
        .diagnostics
        .iter()
        .map(|diag| {
            [
                diag.status as f64,
                diag.invalid_trial_count as f64,
                diag.rank as f64,
                diag.rcond_estimate,
                diag.class_count as f64,
            ]
        })
        .collect();
    for (row, expected) in diag_values
        .as_chunks::<5>()
        .0
        .iter()
        .zip(expected_diag_rows.iter())
    {
        for (lhs, rhs) in row.iter().zip(expected.iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
    }

    cleanup_paths(&[output_path, npy.diagnostics_path]);
}

#[test]
fn npy_batch_output_marks_failed_relabelings_with_nan_slabs_and_status_rows() {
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
        PreparedPermutationProblem::new(&x, &c, &y, stglm_core::FitOptions::default()).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        0, 1, 2, 3, //
        1, 0, 1, 0,
    ];
    let output_path = unique_test_path("permutation-failure.npy");

    let npy = prepared
        .fit_many_to_npy(&labelings, 3, &output_path)
        .unwrap();
    let (_, beta_values) = load_npy_f64(&npy.path);
    let (_, diag_values) = load_npy_f64(&npy.diagnostics_path);

    let single_len = 8;
    assert!(beta_values[single_len..2 * single_len]
        .iter()
        .all(|value| value.is_nan()));
    assert_eq!(diag_values[0], 0.0);
    assert_ne!(diag_values[5], 0.0);
    assert_eq!(diag_values[10], 0.0);

    cleanup_paths(&[output_path, npy.diagnostics_path]);
}

#[test]
fn batch_options_preserve_serial_parallel_memory_equality() {
    let fixture = small_multibasis_fixture();
    let prepared =
        PreparedPermutationProblem::new(&fixture.x, &fixture.c, &fixture.y, fixture.opts).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        1, 0, 1, 0, //
        0, 0, 1, 1, //
        0, 1, 1, 0, //
        1, 1, 0, 0,
    ];

    let serial = prepared
        .fit_many_with_options(
            &labelings,
            5,
            PermutationBatchOptions {
                num_threads: Some(1),
                block_size: Some(2),
            },
        )
        .unwrap();
    let parallel = prepared
        .fit_many_with_options(
            &labelings,
            5,
            PermutationBatchOptions {
                num_threads: Some(2),
                block_size: Some(2),
            },
        )
        .unwrap();
    let auto = prepared
        .fit_many_with_options(
            &labelings,
            5,
            PermutationBatchOptions {
                num_threads: None,
                block_size: None,
            },
        )
        .unwrap();

    assert_eq!(serial.diagnostics, parallel.diagnostics);
    assert_eq!(serial.diagnostics, auto.diagnostics);
    for (lhs, rhs) in serial.betas.iter().zip(parallel.betas.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
    }
    for (lhs, rhs) in serial.betas.iter().zip(auto.betas.iter()) {
        assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
    }
}

#[test]
fn batch_options_preserve_serial_parallel_npy_equality() {
    let fixture = small_multibasis_fixture();
    let prepared =
        PreparedPermutationProblem::new(&fixture.x, &fixture.c, &fixture.y, fixture.opts).unwrap();
    let labelings = vec![
        0, 1, 0, 1, //
        1, 0, 1, 0, //
        0, 0, 1, 1, //
        0, 1, 1, 0,
    ];
    let serial_path = unique_test_path("permutation-serial.npy");
    let parallel_path = unique_test_path("permutation-parallel.npy");

    let serial = prepared
        .fit_many_to_npy_with_options(
            &labelings,
            4,
            &serial_path,
            PermutationBatchOptions {
                num_threads: Some(1),
                block_size: Some(2),
            },
        )
        .unwrap();
    let parallel = prepared
        .fit_many_to_npy_with_options(
            &labelings,
            4,
            &parallel_path,
            PermutationBatchOptions {
                num_threads: Some(2),
                block_size: Some(2),
            },
        )
        .unwrap();

    let (_, serial_betas) = load_npy_f64(&serial.path);
    let (_, serial_diag) = load_npy_f64(&serial.diagnostics_path);
    let (_, parallel_betas) = load_npy_f64(&parallel.path);
    let (_, parallel_diag) = load_npy_f64(&parallel.diagnostics_path);

    assert_eq!(serial_betas, parallel_betas);
    assert_eq!(serial_diag, parallel_diag);

    cleanup_paths(&[
        serial_path,
        serial.diagnostics_path,
        parallel_path,
        parallel.diagnostics_path,
    ]);
}

#[test]
fn batch_options_reject_zero_values() {
    let fixture = small_multibasis_fixture();
    let prepared =
        PreparedPermutationProblem::new(&fixture.x, &fixture.c, &fixture.y, fixture.opts).unwrap();
    let labelings = vec![0, 1, 0, 1];

    let num_threads_err = prepared
        .fit_many_with_options(
            &labelings,
            1,
            PermutationBatchOptions {
                num_threads: Some(0),
                block_size: None,
            },
        )
        .unwrap_err();
    assert!(num_threads_err.to_string().contains("num_threads"));

    let block_size_err = prepared
        .fit_many_with_options(
            &labelings,
            1,
            PermutationBatchOptions {
                num_threads: None,
                block_size: Some(0),
            },
        )
        .unwrap_err();
    assert!(block_size_err.to_string().contains("block_size"));
}

fn unique_test_path(file_name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("stglm-{nanos}-{file_name}"))
}

fn cleanup_paths(paths: &[PathBuf]) {
    for path in paths {
        let _ = fs::remove_file(path);
    }
}

fn load_npy_f64(path: &Path) -> (Vec<usize>, Vec<f64>) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"\x93NUMPY"));
    let version = (bytes[6], bytes[7]);
    let (header_len, header_start) = match version {
        (1, 0) => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        (2, 0) => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12usize,
        ),
        _ => panic!("unexpected npy version {version:?}"),
    };
    let header_end = header_start + header_len;
    let header = std::str::from_utf8(&bytes[header_start..header_end]).unwrap();
    assert!(header.contains("'descr': '<f8'"));
    assert!(header.contains("'fortran_order': False"));
    let shape = parse_shape(header);
    let payload = &bytes[header_end..];
    assert_eq!(payload.len() % 8, 0);
    let values = payload
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect();
    (shape, values)
}

fn parse_shape(header: &str) -> Vec<usize> {
    let start = header.find('(').unwrap() + 1;
    let end = header[start..].find(')').unwrap() + start;
    header[start..end]
        .split(',')
        .filter_map(|part| {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.parse::<usize>().unwrap())
            }
        })
        .collect()
}

#[test]
fn cached_batches_match_joint_qr_with_nuisance_and_missing_classes() {
    use stglm_core::{ColMajorMatrix, ColMajorTensor3, FitOptions};
    let (t, n, v) = (96, 12, 5);
    let values = |len: usize| {
        (0..len)
            .map(|i| ((i * i + 3 * i + 1) as f64).sin())
            .collect()
    };
    let x = ColMajorMatrix::from_vec(t, 9, values(t * 9)).unwrap();
    let y = ColMajorMatrix::from_vec(t, v, (0..t * v).map(|i| (i as f64).cos()).collect()).unwrap();
    let labels = [
        [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2],
        [0, 2, 2, 0, 2, 0, 0, 2, 0, 2, 0, 2],
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0; 12],
    ];
    for b in [1, 2, 3] {
        let mut c = ColMajorTensor3::zeros(t, n, b).unwrap();
        for (i, value) in c.as_mut_slice().iter_mut().enumerate() {
            *value = ((i * i + 5 * i + 9) as f64).cos();
        }
        let opts = FitOptions {
            voxel_chunk_size: 2,
            ..FitOptions::default()
        };
        let prepared = PreparedPermutationProblem::new(&x, &c, &y, opts).unwrap();
        let batch = prepared
            .fit_many_with_options(
                labels.as_flattened(),
                labels.len(),
                PermutationBatchOptions {
                    num_threads: Some(1),
                    block_size: Some(1),
                },
            )
            .unwrap();
        for (i, labeling) in labels.iter().enumerate() {
            let reference = prepared.fit(labeling).unwrap();
            let diag = &batch.diagnostics[i];
            assert_eq!(diag.status, 0);
            assert_eq!(diag.rank, reference.diagnostics.rank);
            assert_eq!(
                diag.invalid_trial_count,
                reference.diagnostics.invalid_trial_count
            );
            assert!(diag.rcond_estimate > 0.0 && diag.rcond_estimate <= 1.0);
            for (&actual, expected) in batch.betas[i * n * b * v..].iter().zip(reference.betas) {
                if expected.is_nan() {
                    assert!(actual.is_nan());
                } else {
                    assert_relative_eq!(actual, expected, epsilon = 1e-11);
                }
            }
        }
    }
}

fn compare_cached_and_joint(trials: &[&[f64]], labels: &[i32]) {
    use stglm_core::{ColMajorMatrix, ColMajorTensor3, FitOptions};
    let t = trials[0].len();
    let mut x = ColMajorMatrix::zeros(t, 1).unwrap();
    x.as_mut_slice()[0] = 1.0;
    let c = ColMajorTensor3::from_vec(
        t,
        trials.len(),
        1,
        trials
            .iter()
            .flat_map(|trial| trial.iter().copied())
            .collect(),
    )
    .unwrap();
    let y = ColMajorMatrix::from_vec(
        t,
        1,
        (0..t)
            .map(|i| trials.iter().map(|trial| trial[i]).sum())
            .collect(),
    )
    .unwrap();
    let prepared = PreparedPermutationProblem::new(&x, &c, &y, FitOptions::default()).unwrap();
    let batch = prepared.fit_many(labels, 1).unwrap();
    let reference = prepared.fit(labels).unwrap();
    assert_eq!(batch.diagnostics[0].status, 0);
    assert_eq!(
        batch.diagnostics[0].invalid_trial_count,
        reference.diagnostics.invalid_trial_count
    );
    for (actual, expected) in batch.betas.iter().zip(reference.betas) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_relative_eq!(*actual, expected, epsilon = 1e-8);
        }
    }
}

#[test]
fn opposite_trials_do_not_lose_the_class_signal() {
    let a = 1.5_f64.sqrt();
    compare_cached_and_joint(&[&[0., 1e8, a, 0.], &[0., -1e8, 0., a]], &[0, 0]);
}

#[test]
fn singleton_is_invalid_even_with_nearly_dependent_classes() {
    // Include a well-conditioned case that stays on the cached path.
    for (a, z, residual) in [
        (0.63, 1., 2e-8),
        (0.6302, 1., 2e-8),
        (0.6302, 0.1, 2e-8),
        (0.6302, 0.1, 1e-3_f64),
    ] {
        compare_cached_and_joint(
            &[
                &[0., 0.9, 0., 0.],
                &[0., a, residual.sqrt(), z],
                &[0., 0., 0., -z],
            ],
            &[0, 1, 1],
        );
    }
}

#[test]
fn nuisance_dominated_class_respects_joint_rank_cutoff() {
    use stglm_core::{ColMajorMatrix, ColMajorTensor3, FitOptions};
    let mut x = ColMajorMatrix::zeros(14, 1).unwrap();
    x.as_mut_slice()[0] = 1.;
    // The second case clears the Gram pivot floor but fails the joint cutoff.
    for (amplitude, rank_tol) in [(30000., 1e-10), (100., 1e-4)] {
        let mut c = ColMajorTensor3::zeros(14, 12, 1).unwrap();
        for (i, trial) in c
            .as_mut_slice()
            .as_chunks_mut::<14>()
            .0
            .iter_mut()
            .enumerate()
        {
            trial[0] = amplitude;
            trial[i + 1] = 1.;
        }
        let prepared = PreparedPermutationProblem::new(
            &x,
            &c,
            &x,
            FitOptions {
                rank_tol,
                ..FitOptions::default()
            },
        )
        .unwrap();
        let error = prepared.fit(&[0; 12]).unwrap_err();
        let batch = prepared.fit_many(&[0; 12], 1).unwrap();
        assert_eq!(batch.diagnostics[0].error, Some(error.to_string()));
        assert!(batch.betas.iter().all(|v| v.is_nan()));
    }
}
