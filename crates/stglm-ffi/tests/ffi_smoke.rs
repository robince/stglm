use std::ptr;

use stglm_ffi::{
    stglm_fit_class_lss, stglm_perm_fit, stglm_perm_fit_many, stglm_perm_free, stglm_perm_prepare,
    StglmDiag, StglmDims, StglmOptions, StglmPermDiag, STGLM_STATUS_OK,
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

    unsafe { stglm_perm_free(handle) };
}
