use std::ptr;

use stglm_ffi::{
    stglm_fit_class_lss, stglm_perm_fit, stglm_perm_fit_many, stglm_perm_fit_many_with_options,
    stglm_perm_free, stglm_perm_prepare, StglmDiag, StglmDims, StglmOptions, StglmPermBatchOptions,
    StglmPermDiag, STGLM_STATUS_OK,
};

#[test]
fn ffi_fit_returns_success_for_small_problem() {
    let x = [1.0; 6];
    let c = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let labels = [0_i32, 1, 0];
    let y = [0.2, 0.4, 0.8, 0.0, 0.0, 0.0];
    let dims = StglmDims {
        t: 6,
        p: 1,
        n: 3,
        b: 1,
        k: 2,
        v: 1,
    };
    let opts = StglmOptions {
        rank_tol: 1e-10,
        voxel_chunk_size: 32,
        use_reduced_apply: 0,
        reserved: [0; 7],
    };
    let mut out = [0.0; 3];
    let mut diag = StglmDiag::default();

    let status = unsafe {
        stglm_fit_class_lss(
            x.as_ptr(),
            c.as_ptr(),
            labels.as_ptr(),
            y.as_ptr(),
            dims,
            opts,
            out.as_mut_ptr(),
            &mut diag,
        )
    };

    assert_eq!(status, STGLM_STATUS_OK);
}

#[test]
fn prepared_permutation_handle_supports_single_and_batch_fit() {
    let x = [1.0; 6];
    let c = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let y = [0.2, 0.4, 0.8, 0.0, 0.0, 0.0];
    let dims = StglmDims {
        t: 6,
        p: 1,
        n: 3,
        b: 1,
        k: 0,
        v: 1,
    };
    let opts = StglmOptions {
        rank_tol: 1e-10,
        voxel_chunk_size: 32,
        use_reduced_apply: 0,
        reserved: [0; 7],
    };

    let mut handle = ptr::null_mut();
    let prepare_status =
        unsafe { stglm_perm_prepare(x.as_ptr(), c.as_ptr(), y.as_ptr(), dims, opts, &mut handle) };
    assert_eq!(prepare_status, STGLM_STATUS_OK);
    assert!(!handle.is_null());

    let labels = [0_i32, 1, 0];
    let mut out = [0.0; 3];
    let mut diag = StglmDiag::default();
    let fit_status =
        unsafe { stglm_perm_fit(handle, labels.as_ptr(), out.as_mut_ptr(), &mut diag) };
    assert_eq!(fit_status, STGLM_STATUS_OK);

    let labelings = [0_i32, 1, 0, 1, 0, 1];
    let mut batch_out = [0.0; 6];
    let mut batch_diag = [StglmPermDiag::default(); 2];
    let batch_status = unsafe {
        stglm_perm_fit_many(
            handle,
            labelings.as_ptr(),
            2,
            batch_out.as_mut_ptr(),
            batch_diag.as_mut_ptr(),
        )
    };
    assert_eq!(batch_status, STGLM_STATUS_OK);
    assert_eq!(batch_diag[0].status, STGLM_STATUS_OK);
    assert_eq!(batch_diag[1].status, STGLM_STATUS_OK);

    let mut batch_out_parallel = [0.0; 6];
    let mut batch_diag_parallel = [StglmPermDiag::default(); 2];
    let batch_options = StglmPermBatchOptions {
        num_threads: 2,
        block_size: 1,
        has_num_threads: 1,
        has_block_size: 1,
        reserved: [0; 6],
    };
    let parallel_status = unsafe {
        stglm_perm_fit_many_with_options(
            handle,
            labelings.as_ptr(),
            2,
            batch_out_parallel.as_mut_ptr(),
            batch_diag_parallel.as_mut_ptr(),
            &batch_options,
        )
    };
    assert_eq!(parallel_status, STGLM_STATUS_OK);
    for (lhs, rhs) in batch_out_parallel.iter().zip(batch_out.iter()) {
        if lhs.is_nan() || rhs.is_nan() {
            assert!(lhs.is_nan() && rhs.is_nan());
        } else {
            assert_eq!(lhs, rhs);
        }
    }
    assert_eq!(batch_diag_parallel, batch_diag);

    unsafe { stglm_perm_free(handle) };
}

#[test]
fn batch_fit_overwrites_failed_permutation_with_nan() {
    let x = [1.0; 6];
    let c = [
        1.0, 0.1, 0.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.2, 0.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.1, 0.0, 0.0, //
        0.0, 0.0, 0.0, 1.0, 0.2, 0.0, //
        0.0, 0.0, 0.0, 0.0, 1.0, 0.1, //
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, //
        0.5, 0.0, 0.1, 0.0, 0.0, 0.0, //
        0.0, 0.5, 0.0, 0.1, 0.0, 0.0,
    ];
    let y = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2];
    let dims = StglmDims {
        t: 6,
        p: 1,
        n: 4,
        b: 2,
        k: 0,
        v: 1,
    };
    let opts = StglmOptions {
        rank_tol: 1e-10,
        voxel_chunk_size: 32,
        use_reduced_apply: 0,
        reserved: [0; 7],
    };

    let mut handle = ptr::null_mut();
    let prepare_status =
        unsafe { stglm_perm_prepare(x.as_ptr(), c.as_ptr(), y.as_ptr(), dims, opts, &mut handle) };
    assert_eq!(prepare_status, STGLM_STATUS_OK);

    let labelings = [0_i32, 1, 0, 1, 0, 1, 2, 3];
    let mut expected = [0.0; 8];
    let fit_status = unsafe {
        stglm_perm_fit(
            handle,
            labelings.as_ptr(),
            expected.as_mut_ptr(),
            ptr::null_mut(),
        )
    };
    assert_eq!(fit_status, STGLM_STATUS_OK);

    // MATLAB passes zeroed output, so a failed slot must not stay at zero.
    let mut out = [0.0; 16];
    let mut diags = [StglmPermDiag::default(); 2];
    let batch_status = unsafe {
        stglm_perm_fit_many(
            handle,
            labelings.as_ptr(),
            2,
            out.as_mut_ptr(),
            diags.as_mut_ptr(),
        )
    };
    assert_eq!(batch_status, STGLM_STATUS_OK);
    assert_eq!(diags[0].status, STGLM_STATUS_OK);
    assert_ne!(diags[1].status, STGLM_STATUS_OK);
    assert_eq!(
        out[..8].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert!(out[8..].iter().all(|value| value.is_nan()));

    unsafe { stglm_perm_free(handle) };
}
