use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=STGLM_MATLAB_BLAS");

    // When building for MATLAB, BLAS/LAPACK symbols (cblas_dgemm, dgeqp3_,
    // dormqr_, dorgqr_) are provided by MATLAB's libmwblas/libmwlapack at
    // MEX link time.  Allow the cdylib to contain unresolved symbols so
    // cargo can produce the .a static archive that the MEX linker consumes.
    if env::var_os("STGLM_MATLAB_BLAS").is_some() && cfg!(target_os = "macos") {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-undefined,dynamic_lookup");
    }
}
