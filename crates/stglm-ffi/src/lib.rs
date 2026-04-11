use std::slice;
use std::{panic, ptr};

use stglm_core::{
    fit_class_lss, ColMajorMatrix, ColMajorTensor3, FitDiagnostics, FitOptions, ProblemDims,
    StglmError,
};

pub const STGLM_STATUS_OK: i32 = 0;
pub const STGLM_STATUS_SHAPE_MISMATCH: i32 = 1;
pub const STGLM_STATUS_INVALID_LABEL: i32 = 2;
pub const STGLM_STATUS_NONFINITE_INPUT: i32 = 3;
pub const STGLM_STATUS_INVALID_OPTION: i32 = 4;
pub const STGLM_STATUS_INVALID_INPUT: i32 = 5;
pub const STGLM_STATUS_INTERNAL_ERROR: i32 = 100;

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
}

impl Default for StglmOptions {
    fn default() -> Self {
        let opts = FitOptions::default();
        Self {
            rank_tol: opts.rank_tol,
            voxel_chunk_size: opts.voxel_chunk_size,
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

    let x = ColMajorMatrix::from_vec(
        args.dims.t,
        args.dims.p,
        unsafe { as_const_slice(args.x, x_len) }.to_vec(),
    )
    .map_err(map_core_error)?;
    let c = ColMajorTensor3::from_vec(
        args.dims.t,
        args.dims.n,
        args.dims.b,
        unsafe { as_const_slice(args.c, c_len) }.to_vec(),
    )
    .map_err(map_core_error)?;
    let labels = unsafe { as_const_slice(args.labels, labels_len) }.to_vec();
    let y = ColMajorMatrix::from_vec(
        args.dims.t,
        args.dims.v,
        unsafe { as_const_slice(args.y, y_len) }.to_vec(),
    )
    .map_err(map_core_error)?;

    let result =
        fit_class_lss(&x, &c, &labels, &y, dims_core, opts_core).map_err(map_core_error)?;
    if result.betas.len() != out_len {
        return Err(STGLM_STATUS_INTERNAL_ERROR);
    }

    unsafe { as_mut_slice(args.out_betas, out_len) }.copy_from_slice(&result.betas);
    if !args.out_diag.is_null() {
        write_diag(args.out_diag, map_diag(&result.diagnostics));
    }

    Ok(())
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
