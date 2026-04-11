use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(stglm_has_openblas)");
    println!("cargo:rerun-if-env-changed=OPENBLAS_DIR");
    println!("cargo:rerun-if-changed=/opt/homebrew/opt/openblas/lib");
    println!("cargo:rerun-if-changed=/usr/local/opt/openblas/lib");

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
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=openblas");
    println!("cargo:rustc-cfg=stglm_has_openblas");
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
