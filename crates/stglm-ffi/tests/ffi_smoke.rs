use stglm_ffi::{stglm_fit_class_lss, StglmDiag, StglmDims, StglmOptions, STGLM_STATUS_OK};

#[test]
fn ffi_fit_returns_success_for_small_problem() {
    let x = vec![1.0; 6];
    let c = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
    ];
    let labels = vec![0_i32, 1, 0];
    let y = vec![0.2, 0.4, 0.8, 0.0, 0.0, 0.0];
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
    let mut out = vec![0.0; 3];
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
