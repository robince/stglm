use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::setup::build_workspace;
use crate::types::FitOutput;

/// Scalar (B=1) dispatch entry point. Currently delegates to the general block
/// path — no B=1-specific optimization yet. This exists as a structural
/// placeholder so that scalar-specific fast paths (e.g. scalar division instead
/// of BxB matrix inversion) can be added without changing the dispatch layer.
pub(crate) fn fit_scalar(input: &FitInputRef<'_>) -> Result<FitOutput, StglmError> {
    #[cfg(test)]
    test_hooks::record_scalar_dispatch();

    let workspace = build_workspace(input)?;
    crate::apply::apply_workspace(
        &workspace,
        input.y(),
        input.dims(),
        input.opts().voxel_chunk_size,
    )
}

#[cfg(test)]
pub(crate) mod test_hooks {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SCALAR_DISPATCH_COUNT: AtomicUsize = AtomicUsize::new(0);

    pub(crate) fn record_scalar_dispatch() {
        SCALAR_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn reset_scalar_dispatch_count() {
        SCALAR_DISPATCH_COUNT.store(0, Ordering::Relaxed);
    }

    pub(crate) fn scalar_dispatch_count() -> usize {
        SCALAR_DISPATCH_COUNT.load(Ordering::Relaxed)
    }
}
