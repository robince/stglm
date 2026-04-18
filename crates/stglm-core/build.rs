use std::env;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rustc-check-cfg=cfg(stglm_has_openblas)");
    println!("cargo:rustc-check-cfg=cfg(stglm_matlab_blas)");
    println!("cargo:rerun-if-env-changed=OPENBLAS_DIR");
    println!("cargo:rerun-if-env-changed=STGLM_MATLAB_BLAS");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_PYTHON_STATIC_OPENBLAS_MACOS");
    println!("cargo:rerun-if-changed=/opt/homebrew/opt/openblas/lib");
    println!("cargo:rerun-if-changed=/usr/local/opt/openblas/lib");

    // When STGLM_MATLAB_BLAS=1, link against MATLAB's libmwblas/libmwlapack
    // instead of OpenBLAS. The MEX linker provides these libraries; we just
    // enable the cfg flag so the Rust code uses cblas_dgemm and Fortran
    // LAPACK calls (dgeqp3_, dormqr_, dorgqr_) instead of LAPACKE wrappers.
    if env::var_os("STGLM_MATLAB_BLAS").is_some() {
        println!("cargo:rustc-cfg=stglm_matlab_blas");
        return;
    }

    let Some(root) = openblas_root() else {
        return;
    };
    let lib_dir = root.join("lib");
    if !lib_dir.exists() {
        panic!(
            "OPENBLAS_DIR is set or OpenBLAS was discovered at {}, but {} does not exist",
            root.display(),
            lib_dir.display()
        );
    }

    if cfg!(target_os = "macos") && python_static_openblas_macos_enabled() {
        link_macos_homebrew_openblas(&root, &lib_dir);
    } else {
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=dylib=openblas");
    }
    println!("cargo:rustc-cfg=stglm_has_openblas");
}

fn link_macos_homebrew_openblas(root: &Path, lib_dir: &Path) {
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    // Prefer static archives on macOS so editable Python builds do not depend
    // on delocate repairing Homebrew's libopenblas dylib and its GCC runtime
    // dependency chain (libgfortran/libquadmath).
    println!("cargo:rustc-link-lib=static=openblas");

    let gcc_lib_dir = root.parent().and_then(|prefix| {
        prefix
            .join("gcc/lib/gcc/current")
            .exists()
            .then(|| prefix.join("gcc/lib/gcc/current"))
    });
    if let Some(gcc_lib_dir) = gcc_lib_dir {
        println!("cargo:rustc-link-search=native={}", gcc_lib_dir.display());
        println!("cargo:rustc-link-lib=static=gfortran");
        println!("cargo:rustc-link-lib=static=quadmath");
    }

    let libomp_lib_dir = root.parent().and_then(|prefix| {
        prefix
            .join("libomp/lib")
            .exists()
            .then(|| prefix.join("libomp/lib"))
    });
    if let Some(libomp_lib_dir) = libomp_lib_dir {
        println!(
            "cargo:rustc-link-search=native={}",
            libomp_lib_dir.display()
        );
        println!("cargo:rustc-link-lib=static=omp");
    }
}

fn python_static_openblas_macos_enabled() -> bool {
    env::var_os("CARGO_FEATURE_PYTHON_STATIC_OPENBLAS_MACOS").is_some()
}

fn openblas_root() -> Option<PathBuf> {
    if let Some(path) = env::var_os("OPENBLAS_DIR") {
        return Some(PathBuf::from(path));
    }
    existing_dir("/opt/homebrew/opt/openblas").or_else(|| existing_dir("/usr/local/opt/openblas"))
}

fn existing_dir(path: &str) -> Option<PathBuf> {
    let candidate = PathBuf::from(path);
    candidate.exists().then_some(candidate)
}
