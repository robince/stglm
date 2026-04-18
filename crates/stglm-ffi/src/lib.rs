use std::ffi::CStr;
use std::slice;
use std::{panic, ptr};

use stglm_core::{
    fit_class_lss_into, ColMajorMatrixRef, ColMajorTensor3Ref, FitDiagnostics, FitOptions,
    PermutationBatchOptions, PermutationFitDiagnostics, PreparedPermutationProblem, ProblemDims,
    StglmError,
};

pub use stglm_core::{
    STGLM_STATUS_INTERNAL_ERROR, STGLM_STATUS_INVALID_INPUT, STGLM_STATUS_INVALID_LABEL,
    STGLM_STATUS_INVALID_OPTION, STGLM_STATUS_NONFINITE_INPUT, STGLM_STATUS_OK,
    STGLM_STATUS_SHAPE_MISMATCH,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StglmDims {
    pub t: usize,
    pub p: usize,
    pub n: usize,
    pub b: usize,
    pub k: usize,
    pub v: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StglmOptions {
    pub rank_tol: f64,
    pub voxel_chunk_size: usize,
    pub use_reduced_apply: u8,
    pub reserved: [u8; 7],
}

impl Default for StglmOptions {
    fn default() -> Self {
        let opts = FitOptions::default();
        Self {
            rank_tol: opts.rank_tol,
            voxel_chunk_size: opts.voxel_chunk_size,
            use_reduced_apply: u8::from(opts.use_reduced_apply),
            reserved: [0; 7],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StglmDiag {
    pub invalid_trial_count: u64,
    pub rank: u64,
    pub rcond_estimate: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StglmPermDiag {
    pub invalid_trial_count: u64,
    pub rank: u64,
    pub rcond_estimate: f64,
    pub class_count: u64,
    pub status: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StglmPermBatchOptions {
    pub num_threads: usize,
    pub block_size: usize,
    pub has_num_threads: u8,
    pub has_block_size: u8,
    pub reserved: [u8; 6],
}

pub struct StglmPermHandle {
    inner: PreparedPermutationProblem<'static>,
    trial_count: usize,
    basis_count: usize,
    voxel_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct FfiFitArgs {
    x: *const f64,
    c: *const f64,
    labels: *const i32,
    y: *const f64,
    dims: StglmDims,
    opts: StglmOptions,
    out_betas: *mut f64,
    out_diag: *mut StglmDiag,
}

#[no_mangle]
pub extern "C" fn stglm_ffi_version() -> i32 {
    1
}

/// # Safety
///
/// `x`, `c`, `labels`, and `y` must each point to readable buffers with lengths
/// implied by `dims`. `out_betas` must point to a writable `n * b * v` buffer.
/// `out_diag` may be null; if non-null it must point to writable storage for one
/// [`StglmDiag`]. All pointers must remain valid for the duration of the call and
/// use the canonical column-major layout documented in `include/stglm.h`. Input
/// and output buffers must not overlap.
#[no_mangle]
pub unsafe extern "C" fn stglm_fit_class_lss(
    x: *const f64,
    c: *const f64,
    labels: *const i32,
    y: *const f64,
    dims: StglmDims,
    opts: StglmOptions,
    out_betas: *mut f64,
    out_diag: *mut StglmDiag,
) -> i32 {
    let args = FfiFitArgs {
        x,
        c,
        labels,
        y,
        dims,
        opts,
        out_betas,
        out_diag,
    };

    match panic::catch_unwind(|| fit_class_lss_ffi(args)) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => {
            if !out_diag.is_null() {
                ptr::write(out_diag, StglmDiag::default());
            }
            STGLM_STATUS_INTERNAL_ERROR
        }
    }
}

/// # Safety
///
/// `x`, `c`, and `y` must each point to readable buffers with lengths implied
/// by `dims` (ignoring `dims.k`). `out_handle` must be non-null and point to
/// writable storage for one handle pointer. All input buffers must remain
/// allocated, readable, and unchanged until the returned handle is freed via
/// [`stglm_perm_free`], and must use the canonical layouts documented in
/// `include/stglm.h`.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_prepare(
    x: *const f64,
    c: *const f64,
    y: *const f64,
    dims: StglmDims,
    opts: StglmOptions,
    out_handle: *mut *mut StglmPermHandle,
) -> i32 {
    match panic::catch_unwind(|| perm_prepare_ffi(x, c, y, dims, opts, out_handle)) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => {
            if !out_handle.is_null() {
                unsafe {
                    *out_handle = ptr::null_mut();
                }
            }
            STGLM_STATUS_INTERNAL_ERROR
        }
    }
}

/// # Safety
///
/// `handle` must be a valid pointer returned by [`stglm_perm_prepare`].
/// `labels` must point to `N` readable `int32` values where `N` is the trial
/// count captured in the handle. `out_betas` must point to writable storage for
/// `N * B * V` doubles. `out_diag` may be null; if non-null it must point to
/// writable storage for one [`StglmDiag`].
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_fit(
    handle: *const StglmPermHandle,
    labels: *const i32,
    out_betas: *mut f64,
    out_diag: *mut StglmDiag,
) -> i32 {
    match panic::catch_unwind(|| perm_fit_ffi(handle, labels, out_betas, out_diag)) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => {
            if !out_diag.is_null() {
                ptr::write(out_diag, StglmDiag::default());
            }
            STGLM_STATUS_INTERNAL_ERROR
        }
    }
}

/// # Safety
///
/// `handle` must be a valid pointer returned by [`stglm_perm_prepare`].
/// `labelings` must point to `permutation_count * N` readable `int32` values in
/// row-major `(permutation, trial)` order. `out_betas` must point to writable
/// storage for `permutation_count * N * B * V` doubles. `out_diags` may be
/// null; if non-null it must point to writable storage for `permutation_count`
/// [`StglmPermDiag`] records.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_fit_many(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    out_betas: *mut f64,
    out_diags: *mut StglmPermDiag,
) -> i32 {
    match panic::catch_unwind(|| {
        perm_fit_many_ffi(
            handle,
            labelings,
            permutation_count,
            out_betas,
            out_diags,
            PermutationBatchOptions::default(),
        )
    }) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => STGLM_STATUS_INTERNAL_ERROR,
    }
}

/// # Safety
///
/// Same safety contract as [`stglm_perm_fit_many`]. `batch_opts` may be null;
/// when non-null it must point to initialized [`StglmPermBatchOptions`]
/// storage that remains valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_fit_many_with_options(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    out_betas: *mut f64,
    out_diags: *mut StglmPermDiag,
    batch_opts: *const StglmPermBatchOptions,
) -> i32 {
    match panic::catch_unwind(|| {
        let options = parse_batch_options(batch_opts)?;
        perm_fit_many_ffi(
            handle,
            labelings,
            permutation_count,
            out_betas,
            out_diags,
            options,
        )
    }) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => STGLM_STATUS_INTERNAL_ERROR,
    }
}

/// # Safety
///
/// `handle` must be a valid pointer returned by [`stglm_perm_prepare`].
/// `labelings` must point to `permutation_count * N` readable `int32` values in
/// row-major `(permutation, trial)` order. `output_path` must be a valid
/// null-terminated UTF-8 string naming the target beta `.npy` file.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_fit_many_to_npy(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    output_path: *const std::os::raw::c_char,
) -> i32 {
    match panic::catch_unwind(|| {
        perm_fit_many_to_npy_ffi(
            handle,
            labelings,
            permutation_count,
            output_path,
            PermutationBatchOptions::default(),
        )
    }) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => STGLM_STATUS_INTERNAL_ERROR,
    }
}

/// # Safety
///
/// Same safety contract as [`stglm_perm_fit_many_to_npy`]. `batch_opts` may be
/// null; when non-null it must point to initialized
/// [`StglmPermBatchOptions`] storage that remains valid for the duration of
/// the call.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_fit_many_to_npy_with_options(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    output_path: *const std::os::raw::c_char,
    batch_opts: *const StglmPermBatchOptions,
) -> i32 {
    match panic::catch_unwind(|| {
        let options = parse_batch_options(batch_opts)?;
        perm_fit_many_to_npy_ffi(handle, labelings, permutation_count, output_path, options)
    }) {
        Ok(Ok(())) => STGLM_STATUS_OK,
        Ok(Err(status)) => status,
        Err(_) => STGLM_STATUS_INTERNAL_ERROR,
    }
}

/// # Safety
///
/// `handle` must be either null or a pointer previously returned by
/// [`stglm_perm_prepare`] that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn stglm_perm_free(handle: *mut StglmPermHandle) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

fn fit_class_lss_ffi(args: FfiFitArgs) -> Result<(), i32> {
    let dims_core = ProblemDims {
        t: args.dims.t,
        p: args.dims.p,
        n: args.dims.n,
        b: args.dims.b,
        k: args.dims.k,
        v: args.dims.v,
    };
    let opts_core = FitOptions {
        rank_tol: args.opts.rank_tol,
        voxel_chunk_size: args.opts.voxel_chunk_size,
        use_reduced_apply: args.opts.use_reduced_apply != 0,
    };

    let x_len = checked_len2(args.dims.t, args.dims.p).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let c_len =
        checked_len3(args.dims.t, args.dims.n, args.dims.b).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let labels_len = args.dims.n;
    let y_len = checked_len2(args.dims.t, args.dims.v).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let out_len =
        checked_len3(args.dims.n, args.dims.b, args.dims.v).ok_or(STGLM_STATUS_INVALID_INPUT)?;

    if x_len == 0 || c_len == 0 || labels_len == 0 || y_len == 0 || out_len == 0 {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }

    validate_const_ptr(args.x, x_len)?;
    validate_const_ptr(args.c, c_len)?;
    validate_const_ptr(args.labels, labels_len)?;
    validate_const_ptr(args.y, y_len)?;
    validate_mut_ptr(args.out_betas, out_len)?;

    let x = ColMajorMatrixRef::from_slice(args.dims.t, args.dims.p, unsafe {
        as_const_slice(args.x, x_len)
    })
    .map_err(map_core_error)?;
    let c = ColMajorTensor3Ref::from_slice(args.dims.t, args.dims.n, args.dims.b, unsafe {
        as_const_slice(args.c, c_len)
    })
    .map_err(map_core_error)?;
    let labels = unsafe { as_const_slice(args.labels, labels_len) };
    let y = ColMajorMatrixRef::from_slice(args.dims.t, args.dims.v, unsafe {
        as_const_slice(args.y, y_len)
    })
    .map_err(map_core_error)?;
    let out_betas = unsafe { as_mut_slice(args.out_betas, out_len) };

    let diagnostics = fit_class_lss_into(x, c, labels, y, dims_core, opts_core, out_betas)
        .map_err(map_core_error)?;
    if !args.out_diag.is_null() {
        write_diag(args.out_diag, map_diag(&diagnostics));
    }
    Ok(())
}

fn perm_prepare_ffi(
    x: *const f64,
    c: *const f64,
    y: *const f64,
    dims: StglmDims,
    opts: StglmOptions,
    out_handle: *mut *mut StglmPermHandle,
) -> Result<(), i32> {
    if out_handle.is_null() {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }

    let x_len = checked_len2(dims.t, dims.p).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let c_len = checked_len3(dims.t, dims.n, dims.b).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let y_len = checked_len2(dims.t, dims.v).ok_or(STGLM_STATUS_INVALID_INPUT)?;
    if x_len == 0 || c_len == 0 || y_len == 0 {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }

    validate_const_ptr(x, x_len)?;
    validate_const_ptr(c, c_len)?;
    validate_const_ptr(y, y_len)?;

    let x = ColMajorMatrixRef::from_slice(dims.t, dims.p, unsafe {
        as_const_slice::<'static, _>(x, x_len)
    })
    .map_err(map_core_error)?;
    let c = ColMajorTensor3Ref::from_slice(dims.t, dims.n, dims.b, unsafe {
        as_const_slice::<'static, _>(c, c_len)
    })
    .map_err(map_core_error)?;
    let y = ColMajorMatrixRef::from_slice(dims.t, dims.v, unsafe {
        as_const_slice::<'static, _>(y, y_len)
    })
    .map_err(map_core_error)?;
    let opts = FitOptions {
        rank_tol: opts.rank_tol,
        voxel_chunk_size: opts.voxel_chunk_size,
        use_reduced_apply: opts.use_reduced_apply != 0,
    };

    let prepared = PreparedPermutationProblem::new(x, c, y, opts).map_err(map_core_error)?;
    let handle = Box::new(StglmPermHandle {
        trial_count: prepared.trial_count(),
        basis_count: prepared.basis_count(),
        voxel_count: prepared.voxel_count(),
        inner: prepared,
    });
    unsafe {
        *out_handle = Box::into_raw(handle);
    }
    Ok(())
}

fn perm_fit_ffi(
    handle: *const StglmPermHandle,
    labels: *const i32,
    out_betas: *mut f64,
    out_diag: *mut StglmDiag,
) -> Result<(), i32> {
    let handle = validate_handle(handle)?;
    let handle = unsafe { handle.as_ref() };
    let labels_len = handle.trial_count;
    let out_len = checked_len3(handle.trial_count, handle.basis_count, handle.voxel_count)
        .ok_or(STGLM_STATUS_INVALID_INPUT)?;
    validate_const_ptr(labels, labels_len)?;
    validate_mut_ptr(out_betas, out_len)?;

    let labels = unsafe { as_const_slice(labels, labels_len) };
    let out_betas = unsafe { as_mut_slice(out_betas, out_len) };
    let diagnostics = handle
        .inner
        .fit_into(labels, out_betas)
        .map_err(map_core_error)?;
    if !out_diag.is_null() {
        write_diag(out_diag, map_diag(&diagnostics));
    }
    Ok(())
}

fn perm_fit_many_ffi(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    out_betas: *mut f64,
    out_diags: *mut StglmPermDiag,
    batch_options: PermutationBatchOptions,
) -> Result<(), i32> {
    let handle = validate_handle(handle)?;
    let handle = unsafe { handle.as_ref() };
    if permutation_count == 0 {
        return Ok(());
    }
    let labels_len = handle
        .trial_count
        .checked_mul(permutation_count)
        .ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let single_len = checked_len3(handle.trial_count, handle.basis_count, handle.voxel_count)
        .ok_or(STGLM_STATUS_INVALID_INPUT)?;
    let out_len = single_len
        .checked_mul(permutation_count)
        .ok_or(STGLM_STATUS_INVALID_INPUT)?;

    validate_const_ptr(labelings, labels_len)?;
    validate_mut_ptr(out_betas, out_len)?;
    if !out_diags.is_null() {
        validate_mut_ptr(out_diags, permutation_count)?;
    }

    let labelings = unsafe { as_const_slice(labelings, labels_len) };
    let out_betas_slice = unsafe { as_mut_slice(out_betas, out_len) };
    if out_diags.is_null() {
        let mut diags = vec![PermutationFitDiagnostics::default(); permutation_count];
        handle
            .inner
            .fit_many_into_with_options(
                labelings,
                permutation_count,
                out_betas_slice,
                &mut diags,
                batch_options,
            )
            .map_err(map_core_error)?;
    } else {
        let mut diags = vec![PermutationFitDiagnostics::default(); permutation_count];
        handle
            .inner
            .fit_many_into_with_options(
                labelings,
                permutation_count,
                out_betas_slice,
                &mut diags,
                batch_options,
            )
            .map_err(map_core_error)?;
        for (index, diag) in diags.iter().enumerate() {
            unsafe {
                *out_diags.add(index) = map_perm_diag(diag);
            }
        }
    }

    Ok(())
}

fn perm_fit_many_to_npy_ffi(
    handle: *const StglmPermHandle,
    labelings: *const i32,
    permutation_count: usize,
    output_path: *const std::os::raw::c_char,
    batch_options: PermutationBatchOptions,
) -> Result<(), i32> {
    let handle = validate_handle(handle)?;
    let handle = unsafe { handle.as_ref() };
    if permutation_count == 0 {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }

    let labels_len = handle
        .trial_count
        .checked_mul(permutation_count)
        .ok_or(STGLM_STATUS_INVALID_INPUT)?;
    validate_const_ptr(labelings, labels_len)?;
    if output_path.is_null() {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }

    let labelings = unsafe { as_const_slice(labelings, labels_len) };
    let output_path = unsafe { CStr::from_ptr(output_path) }
        .to_str()
        .map_err(|_| STGLM_STATUS_INVALID_INPUT)?;

    handle
        .inner
        .fit_many_to_npy_with_options(labelings, permutation_count, output_path, batch_options)
        .map(|_| ())
        .map_err(map_core_error)
}

fn parse_batch_options(
    batch_opts: *const StglmPermBatchOptions,
) -> Result<PermutationBatchOptions, i32> {
    if batch_opts.is_null() {
        return Ok(PermutationBatchOptions::default());
    }

    let batch_opts = unsafe { *batch_opts };
    Ok(PermutationBatchOptions {
        num_threads: (batch_opts.has_num_threads != 0).then_some(batch_opts.num_threads),
        block_size: (batch_opts.has_block_size != 0).then_some(batch_opts.block_size),
    })
}

fn checked_len2(a: usize, b: usize) -> Option<usize> {
    a.checked_mul(b)
}

fn checked_len3(a: usize, b: usize, c: usize) -> Option<usize> {
    a.checked_mul(b)?.checked_mul(c)
}

fn validate_const_ptr<T>(ptr: *const T, len: usize) -> Result<(), i32> {
    if len > 0 && ptr.is_null() {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }
    Ok(())
}

fn validate_mut_ptr<T>(ptr: *mut T, len: usize) -> Result<(), i32> {
    if len > 0 && ptr.is_null() {
        return Err(STGLM_STATUS_INVALID_INPUT);
    }
    Ok(())
}

fn validate_handle(handle: *const StglmPermHandle) -> Result<ptr::NonNull<StglmPermHandle>, i32> {
    ptr::NonNull::new(handle as *mut StglmPermHandle).ok_or(STGLM_STATUS_INVALID_INPUT)
}

/// # Safety
///
/// The caller must ensure that `ptr` is valid for reads of `len` properly
/// aligned initialized `T` values and that the memory remains valid for the
/// returned slice lifetime.
unsafe fn as_const_slice<'a, T: Copy>(ptr: *const T, len: usize) -> &'a [T] {
    unsafe { slice::from_raw_parts(ptr, len) }
}

/// # Safety
///
/// The caller must ensure that `ptr` is valid for reads and writes of `len`
/// properly aligned initialized `T` values, that the memory remains valid for
/// the returned slice lifetime, and that the returned slice is uniquely owned
/// for that lifetime.
unsafe fn as_mut_slice<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    unsafe { slice::from_raw_parts_mut(ptr, len) }
}

/// # Safety
///
/// The caller must ensure `ptr` is non-null, properly aligned, and valid for
/// writes of one `StglmDiag`. All call sites guard with a `!ptr.is_null()`
/// check before invoking this function.
fn write_diag(ptr: *mut StglmDiag, diag: StglmDiag) {
    unsafe {
        *ptr = diag;
    }
}

fn map_core_error(err: StglmError) -> i32 {
    match err {
        StglmError::ShapeMismatch { .. } => STGLM_STATUS_SHAPE_MISMATCH,
        StglmError::InvalidLabel { .. } => STGLM_STATUS_INVALID_LABEL,
        StglmError::NonFinite { .. } => STGLM_STATUS_NONFINITE_INPUT,
        StglmError::InvalidOption { .. } => STGLM_STATUS_INVALID_OPTION,
        StglmError::Io { .. } => STGLM_STATUS_INVALID_INPUT,
        StglmError::Scaffolding => STGLM_STATUS_INTERNAL_ERROR,
    }
}

fn map_diag(diag: &FitDiagnostics) -> StglmDiag {
    StglmDiag {
        invalid_trial_count: u64::try_from(diag.invalid_trial_count).unwrap_or(u64::MAX),
        rank: u64::try_from(diag.rank).unwrap_or(u64::MAX),
        rcond_estimate: diag.rcond_estimate,
    }
}

fn map_perm_diag(diag: &PermutationFitDiagnostics) -> StglmPermDiag {
    StglmPermDiag {
        invalid_trial_count: u64::try_from(diag.invalid_trial_count).unwrap_or(u64::MAX),
        rank: u64::try_from(diag.rank).unwrap_or(u64::MAX),
        rcond_estimate: diag.rcond_estimate,
        class_count: u64::try_from(diag.class_count).unwrap_or(u64::MAX),
        status: diag.status,
    }
}
