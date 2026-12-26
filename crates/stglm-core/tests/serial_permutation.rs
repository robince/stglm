// Keep this test in its own process. Rayon's global pool can only be set once.
use stglm_core::{
    ColMajorMatrix, ColMajorTensor3, FitOptions, PermutationBatchOptions,
    PermutationFitDiagnostics, PreparedPermutationProblem,
};

#[test]
fn serial_memory_batches_leave_the_global_pool_uninitialized() {
    let x = ColMajorMatrix::from_vec(6, 1, vec![1.0; 6]).unwrap();
    let mut c = ColMajorTensor3::zeros(6, 4, 1).unwrap();
    for trial in 0..4 {
        c.as_mut_slice()[trial * 7] = 1.0;
    }
    let prepared = PreparedPermutationProblem::new(&x, &c, &x, FitOptions::default()).unwrap();
    let options = PermutationBatchOptions {
        num_threads: Some(1),
        block_size: Some(1),
    };
    let labels = [0, 1, 0, 1, 1, 0, 0, 1];
    let batch = prepared.fit_many_with_options(&labels, 2, options).unwrap();
    let mut betas = [0.0; 8];
    let mut diagnostics = vec![PermutationFitDiagnostics::default(); 2];
    prepared
        .fit_many_into_with_options(&labels, 2, &mut betas, &mut diagnostics, options)
        .unwrap();
    assert_eq!(batch.betas, betas);
    assert_eq!(batch.diagnostics, diagnostics);
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build_global()
        .unwrap();
}
