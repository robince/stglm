use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::setup::build_workspace;
use crate::types::FitOutput;

#[cfg(test)]
mod test_hooks {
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

#[cfg(test)]
pub(crate) use test_hooks::{
    record_scalar_dispatch, reset_scalar_dispatch_count, scalar_dispatch_count,
};

pub(crate) fn fit_scalar(input: &FitInputRef<'_>) -> Result<FitOutput, StglmError> {
    #[cfg(test)]
    record_scalar_dispatch();

    let workspace = build_workspace(input)?;
    crate::apply::apply_workspace(
        &workspace,
        input.y(),
        input.dims(),
        input.opts().voxel_chunk_size,
    )
}
