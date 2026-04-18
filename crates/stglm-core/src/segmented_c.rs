use std::env;

use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::timing::stglm_debug;
use crate::workspace::WorkspaceProblem;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReducedCtyStrategy {
    Auto,
    Dense,
    Segmented,
}

const AUTO_SEGMENTED_SUPPORT_FRACTION_MAX: f64 = 0.10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SegmentMeta {
    start: usize,
    len: usize,
    values_offset: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SegmentedTrialRegressorSet {
    t: usize,
    n: usize,
    b: usize,
    segments: Vec<SegmentMeta>,
    values: Vec<f64>,
}

impl SegmentedTrialRegressorSet {
    pub(crate) fn from_dense(c: ColMajorTensor3Ref<'_>, zero_tol: f64) -> Result<Self, StglmError> {
        if zero_tol < 0.0 {
            return Err(StglmError::InvalidOption {
                name: "zero_tol",
                reason: "must be non-negative".to_string(),
            });
        }

        let ncols = c
            .trials()
            .checked_mul(c.basis())
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "segmented trial regressors",
                expected: "non-overflowing trial_count * basis_count".to_string(),
                actual: format!("{} * {} overflows", c.trials(), c.basis()),
            })?;
        let mut segments = Vec::with_capacity(ncols);
        let mut values = Vec::new();

        for trial in 0..c.trials() {
            for basis in 0..c.basis() {
                let column = c.column(trial, basis);
                let start = column.iter().position(|value| value.abs() > zero_tol);
                let end = column.iter().rposition(|value| value.abs() > zero_tol);
                let values_offset = values.len();
                if let (Some(start), Some(end)) = (start, end) {
                    let len = end - start + 1;
                    values.extend_from_slice(&column[start..start + len]);
                    segments.push(SegmentMeta {
                        start,
                        len,
                        values_offset,
                    });
                } else {
                    segments.push(SegmentMeta {
                        start: 0,
                        len: 0,
                        values_offset,
                    });
                }
            }
        }

        Ok(Self {
            t: c.rows(),
            n: c.trials(),
            b: c.basis(),
            segments,
            values,
        })
    }

    pub(crate) fn transpose_gemm_into(
        &self,
        y: ColMajorMatrixRef<'_>,
        voxel_chunk_size: usize,
        out: &mut ColMajorMatrix,
    ) -> Result<(), StglmError> {
        if voxel_chunk_size == 0 {
            return Err(StglmError::InvalidOption {
                name: "voxel_chunk_size",
                reason: "must be greater than zero".to_string(),
            });
        }
        if y.rows() != self.t {
            return Err(StglmError::ShapeMismatch {
                name: "segmented transpose multiplication",
                expected: format!("{} rows in rhs", self.t),
                actual: format!("{} rows", y.rows()),
            });
        }
        let out_rows = self
            .n
            .checked_mul(self.b)
            .ok_or_else(|| StglmError::ShapeMismatch {
                name: "segmented transpose multiplication",
                expected: "non-overflowing trial_count * basis_count".to_string(),
                actual: format!("{} * {} overflows", self.n, self.b),
            })?;
        if out.rows() != out_rows || out.cols() != y.cols() {
            return Err(StglmError::ShapeMismatch {
                name: "segmented transpose multiplication output",
                expected: format!("{out_rows}x{}", y.cols()),
                actual: format!("{}x{}", out.rows(), out.cols()),
            });
        }

        out.as_mut_slice().fill(0.0);
        let out_rows = out.rows();
        let out_data = out.as_mut_slice();
        if let Some(y_data) = y.as_slice_memory_order() {
            for voxel_start in (0..y.cols()).step_by(voxel_chunk_size) {
                let chunk_cols = (y.cols() - voxel_start).min(voxel_chunk_size);
                for (col_index, segment) in self.segments.iter().copied().enumerate() {
                    if segment.len == 0 {
                        continue;
                    }
                    let values =
                        &self.values[segment.values_offset..segment.values_offset + segment.len];
                    for local_voxel in 0..chunk_cols {
                        let voxel = voxel_start + local_voxel;
                        let y_offset = voxel * self.t + segment.start;
                        let y_slice = &y_data[y_offset..y_offset + segment.len];
                        let acc = dot(values, y_slice);
                        out_data[voxel * out_rows + col_index] = acc;
                    }
                }
            }
            return Ok(());
        }

        for voxel_start in (0..y.cols()).step_by(voxel_chunk_size) {
            let chunk_cols = (y.cols() - voxel_start).min(voxel_chunk_size);
            for (col_index, segment) in self.segments.iter().copied().enumerate() {
                if segment.len == 0 {
                    continue;
                }
                let values =
                    &self.values[segment.values_offset..segment.values_offset + segment.len];
                for local_voxel in 0..chunk_cols {
                    let voxel = voxel_start + local_voxel;
                    let mut acc = 0.0;
                    for (offset, value) in values.iter().copied().enumerate() {
                        acc += value * y.value(segment.start + offset, voxel);
                    }
                    out_data[voxel * out_rows + col_index] = acc;
                }
            }
        }
        Ok(())
    }

    fn support_fraction(&self) -> f64 {
        let dense_len = self.t * self.n * self.b;
        if dense_len == 0 {
            return 0.0;
        }
        let stored_len: usize = self.segments.iter().map(|segment| segment.len).sum();
        stored_len as f64 / dense_len as f64
    }
}

pub(crate) fn build_reduced_cache_matrices<P: WorkspaceProblem>(
    problem: &P,
    y: ColMajorMatrixRef<'_>,
    voxel_chunk_size: usize,
) -> Result<(ColMajorMatrix, ColMajorMatrix), StglmError> {
    let strategy = resolved_reduced_cty_strategy();
    let xty = problem.x().transpose_gemm(&y)?;
    let cty = compute_cty_with_strategy(problem.c(), y, voxel_chunk_size, strategy)?;
    Ok((xty, cty))
}

fn compute_cty_with_strategy(
    c: ColMajorTensor3Ref<'_>,
    y: ColMajorMatrixRef<'_>,
    voxel_chunk_size: usize,
    strategy: ReducedCtyStrategy,
) -> Result<ColMajorMatrix, StglmError> {
    match strategy {
        ReducedCtyStrategy::Auto => {
            let segmented = SegmentedTrialRegressorSet::from_dense(c, 0.0)?;
            let support_fraction = segmented.support_fraction();
            let selected = auto_selected_strategy(support_fraction);
            stglm_debug!(
                "  reduced cache: auto strategy={:?} support_fraction={:.4} threshold={:.4}",
                selected,
                support_fraction,
                AUTO_SEGMENTED_SUPPORT_FRACTION_MAX
            );
            match selected {
                ReducedCtyStrategy::Dense => c.flat_view().transpose_gemm(&y),
                ReducedCtyStrategy::Segmented => {
                    let mut out = ColMajorMatrix::zeros(c.trials() * c.basis(), y.cols())?;
                    segmented.transpose_gemm_into(y, voxel_chunk_size, &mut out)?;
                    Ok(out)
                }
                ReducedCtyStrategy::Auto => {
                    unreachable!("auto strategy resolves to dense or segmented")
                }
            }
        }
        ReducedCtyStrategy::Dense => {
            stglm_debug!("  reduced cache: dense C'Y");
            c.flat_view().transpose_gemm(&y)
        }
        ReducedCtyStrategy::Segmented => {
            let segmented = SegmentedTrialRegressorSet::from_dense(c, 0.0)?;
            stglm_debug!(
                "  reduced cache: segmented C'Y support_fraction={:.4}",
                segmented.support_fraction()
            );
            let mut out = ColMajorMatrix::zeros(c.trials() * c.basis(), y.cols())?;
            segmented.transpose_gemm_into(y, voxel_chunk_size, &mut out)?;
            Ok(out)
        }
    }
}

fn auto_selected_strategy(support_fraction: f64) -> ReducedCtyStrategy {
    if support_fraction <= AUTO_SEGMENTED_SUPPORT_FRACTION_MAX {
        ReducedCtyStrategy::Segmented
    } else {
        ReducedCtyStrategy::Dense
    }
}

fn resolved_reduced_cty_strategy() -> ReducedCtyStrategy {
    #[cfg(test)]
    if let Some(strategy) = test_override_strategy() {
        return strategy;
    }

    match env::var("STGLM_REDUCED_CTY_MODE") {
        Ok(value) if value.eq_ignore_ascii_case("auto") => ReducedCtyStrategy::Auto,
        Ok(value) if value.eq_ignore_ascii_case("dense") => ReducedCtyStrategy::Dense,
        Ok(value) if value.eq_ignore_ascii_case("segmented") => ReducedCtyStrategy::Segmented,
        _ => ReducedCtyStrategy::Auto,
    }
}

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    debug_assert_eq!(lhs.len(), rhs.len());
    lhs.iter().zip(rhs.iter()).map(|(a, b)| a * b).sum()
}

#[cfg(test)]
thread_local! {
    static TEST_REDUCED_CTY_STRATEGY: std::cell::Cell<Option<ReducedCtyStrategy>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn test_override_strategy() -> Option<ReducedCtyStrategy> {
    TEST_REDUCED_CTY_STRATEGY.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn with_test_reduced_cty_strategy<T>(
    strategy: ReducedCtyStrategy,
    f: impl FnOnce() -> T,
) -> T {
    TEST_REDUCED_CTY_STRATEGY.with(|cell| {
        let previous = cell.replace(Some(strategy));
        struct ResetGuard<'a> {
            cell: &'a std::cell::Cell<Option<ReducedCtyStrategy>>,
            previous: Option<ReducedCtyStrategy>,
        }
        impl Drop for ResetGuard<'_> {
            fn drop(&mut self) {
                self.cell.set(self.previous);
            }
        }
        let _guard = ResetGuard { cell, previous };
        f()
    })
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::{
        auto_selected_strategy, build_reduced_cache_matrices, compute_cty_with_strategy,
        ReducedCtyStrategy, SegmentedTrialRegressorSet, AUTO_SEGMENTED_SUPPORT_FRACTION_MAX,
    };
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::workspace::ProblemData;

    #[test]
    fn builder_preserves_gapped_support_inside_segment_span() {
        let c = ColMajorTensor3::from_vec(
            6,
            2,
            1,
            vec![
                0.0, 1.0, 2.0, 0.0, 0.0, 0.0, //
                0.0, 3.0, 0.0, 4.0, 0.0, 0.0,
            ],
        )
        .unwrap();

        let segmented = SegmentedTrialRegressorSet::from_dense(c.as_ref(), 0.0).unwrap();

        assert_eq!(segmented.segments.len(), 2);
        assert_eq!(segmented.segments[0].start, 1);
        assert_eq!(segmented.segments[0].len, 2);
        assert_eq!(&segmented.values[0..2], &[1.0, 2.0]);
        assert_eq!(segmented.segments[1].start, 1);
        assert_eq!(segmented.segments[1].len, 3);
        assert_eq!(&segmented.values[2..5], &[3.0, 0.0, 4.0]);
    }

    #[test]
    fn segmented_transpose_gemm_matches_dense_for_gapped_columns() {
        let c = ColMajorTensor3::from_vec(
            6,
            2,
            2,
            vec![
                0.0, 1.0, 2.0, 0.0, 0.0, 0.0, //
                0.0, 3.0, 0.0, 4.0, 0.0, 0.0, //
                0.0, 0.0, 0.5, 0.25, 0.0, 0.0, //
                1.0, 0.0, 0.0, 0.0, 0.75, 0.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            6,
            3,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, //
                1.0, 1.2, 1.4, 1.6, 1.8, 2.0, //
                0.5, 0.4, 0.3, 0.2, 0.1, 0.0,
            ],
        )
        .unwrap();

        let dense = c.as_ref().flat_view().transpose_gemm(&y.as_ref()).unwrap();
        let chunked =
            compute_cty_with_strategy(c.as_ref(), y.as_ref(), 2, ReducedCtyStrategy::Segmented)
                .unwrap();

        assert_eq!(dense.rows(), chunked.rows());
        assert_eq!(dense.cols(), chunked.cols());
        for (lhs, rhs) in dense.as_slice().iter().zip(chunked.as_slice().iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
    }

    #[test]
    fn reduced_cache_builder_matches_dense_and_segmented_strategies() {
        let x = ColMajorMatrix::from_vec(6, 1, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
        let c = ColMajorTensor3::from_vec(
            6,
            2,
            1,
            vec![
                0.0, 1.0, 0.5, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.25, 0.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            6,
            2,
            vec![
                0.25, 0.5, 0.75, 1.0, 1.25, 1.5, //
                1.5, 1.25, 1.0, 0.75, 0.5, 0.25,
            ],
        )
        .unwrap();
        let problem = ProblemData::new(x.as_ref(), c.as_ref()).unwrap();

        let (dense_xty, dense_cty) =
            super::with_test_reduced_cty_strategy(ReducedCtyStrategy::Dense, || {
                build_reduced_cache_matrices(&problem, y.as_ref(), 2)
            })
            .unwrap();
        let (segmented_xty, segmented_cty) =
            super::with_test_reduced_cty_strategy(ReducedCtyStrategy::Segmented, || {
                build_reduced_cache_matrices(&problem, y.as_ref(), 2)
            })
            .unwrap();

        for (lhs, rhs) in dense_xty
            .as_slice()
            .iter()
            .zip(segmented_xty.as_slice().iter())
        {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
        for (lhs, rhs) in dense_cty
            .as_slice()
            .iter()
            .zip(segmented_cty.as_slice().iter())
        {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
    }

    #[test]
    fn auto_prefers_segmented_for_small_support_fraction() {
        let support_fraction = AUTO_SEGMENTED_SUPPORT_FRACTION_MAX / 2.0;
        assert_eq!(
            auto_selected_strategy(support_fraction),
            ReducedCtyStrategy::Segmented
        );
    }

    #[test]
    fn auto_prefers_dense_for_large_support_fraction() {
        let support_fraction = (AUTO_SEGMENTED_SUPPORT_FRACTION_MAX + 1.0) / 2.0;
        assert_eq!(
            auto_selected_strategy(support_fraction),
            ReducedCtyStrategy::Dense
        );
    }

    #[test]
    fn auto_cty_matches_dense_for_broad_support() {
        let c = ColMajorTensor3::from_vec(
            8,
            2,
            1,
            vec![
                1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, //
                0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            8,
            2,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, //
                1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2,
            ],
        )
        .unwrap();

        let dense = compute_cty_with_strategy(c.as_ref(), y.as_ref(), 2, ReducedCtyStrategy::Dense)
            .unwrap();
        let auto =
            compute_cty_with_strategy(c.as_ref(), y.as_ref(), 2, ReducedCtyStrategy::Auto).unwrap();

        for (lhs, rhs) in dense.as_slice().iter().zip(auto.as_slice().iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
    }

    #[test]
    fn auto_cty_matches_segmented_for_sparse_support() {
        let c = ColMajorTensor3::from_vec(
            16,
            2,
            1,
            vec![
                0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                //
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            16,
            2,
            vec![
                0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2,
                //
                3.2, 3.0, 2.8, 2.6, 2.4, 2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2,
            ],
        )
        .unwrap();

        let segmented =
            compute_cty_with_strategy(c.as_ref(), y.as_ref(), 2, ReducedCtyStrategy::Segmented)
                .unwrap();
        let auto =
            compute_cty_with_strategy(c.as_ref(), y.as_ref(), 2, ReducedCtyStrategy::Auto).unwrap();

        for (lhs, rhs) in segmented.as_slice().iter().zip(auto.as_slice().iter()) {
            assert_relative_eq!(lhs, rhs, epsilon = 1e-12);
        }
    }
}
