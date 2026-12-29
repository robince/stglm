use super::{
    active_class_blocks, identity_minus, invert_gram_with_pivots, invert_residual_gram,
    labels_to_usize, residual_gram_is_valid, SetupWorkspaceRef,
};
use crate::error::StglmError;
use crate::linalg::{Decomposition, PivotedQr};
use crate::matrix::{ColMajorMatrix, ColMajorMatrixRef, ColMajorTensor3Ref};
use crate::scratch::SetupScratch;
use crate::types::{FitDiagnostics, FitOptions, ProblemDims};

#[derive(Debug)]
pub(crate) struct PermutationProducts {
    gram: ColMajorMatrix,
    pub(crate) cross: ColMajorMatrix,
    // The reduced apply routine takes a nuisance RHS with p rows. Here p = 0.
    pub(crate) empty_xty: ColMajorMatrix,
    norms_sq: Vec<f64>,
    x_inverse_norm: f64,
    x_min: f64,
    x_max: f64,
}

impl PermutationProducts {
    pub(crate) fn prepare(
        x: ColMajorMatrixRef<'_>,
        c: ColMajorTensor3Ref<'_>,
        xty: &ColMajorMatrix,
        cty: &ColMajorMatrix,
        opts: FitOptions,
    ) -> Result<Option<Self>, StglmError> {
        let flat = c.flat_view();
        // Avoid a quadratic cache larger than the original trial design.
        if flat.cols() > flat.rows() || x.cols() >= x.rows() {
            return Ok(None);
        }
        let qr = PivotedQr::factorize(&x, opts.rank_tol)?;
        if qr.rank() != x.cols() || qr.rcond_estimate() <= f64::EPSILON.sqrt() {
            return Ok(None);
        }
        let x_max = (0..x.cols())
            .map(|j| (0..x.rows()).map(|i| x.value(i, j).powi(2)).sum::<f64>())
            .fold(0.0, f64::max)
            .sqrt();
        let norms_sq = (0..flat.cols())
            .map(|j| (0..flat.rows()).map(|i| flat.value(i, j).powi(2)).sum())
            .collect();
        // With D = X⁺ C and R = C - XD, R'Y = R'(I - XX⁺)Y.
        // Use the existing (possibly segmented) C'Y without materializing residual Y.
        let d = qr.solve_many(&flat)?;
        let mut residual = x.gemm(&d)?;
        residual.subtract_from_in_place(&flat)?;
        let gram = residual.transpose_gemm(&residual)?;
        let mut cross = d.transpose_gemm(xty)?;
        cross.subtract_from_in_place(cty)?;
        Ok(Some(Self {
            gram,
            cross,
            empty_xty: ColMajorMatrix::zeros(0, cty.cols())?,
            norms_sq,
            x_inverse_norm: qr.inverse_frobenius_norm()?,
            x_min: x_max * qr.rcond_estimate(),
            x_max,
        }))
    }

    pub(crate) fn workspace<'a>(
        &self,
        labels: &[i32],
        dims: ProblemDims,
        opts: FitOptions,
        scratch: &'a mut SetupScratch,
    ) -> Result<Option<SetupWorkspaceRef<'a>>, StglmError> {
        let blocks = active_class_blocks(labels, dims.k);
        let b = dims.b;
        let m = blocks.iter().flatten().count() * b;
        if dims.p + m > dims.t {
            return Ok(None);
        }
        scratch.active_class_positions.clear();
        scratch
            .active_class_positions
            .extend(blocks.iter().map(|v| v.unwrap_or(usize::MAX)));
        labels_to_usize(labels, &mut scratch.labels);
        let offsets = scratch
            .labels
            .iter()
            .map(|&class| scratch.active_class_positions[class] * b);
        // M maps class coefficients to the corresponding trial/basis columns.
        // Accumulate H = M'G, then A = HM, without forming the indicator matrix.
        let ncols = self.gram.cols();
        scratch.s_flat.reset(m, ncols)?;
        let half = scratch.s_flat.as_mut_slice();
        for (src, dst) in self
            .gram
            .as_slice()
            .chunks_exact(ncols)
            .zip(half.chunks_exact_mut(m))
        {
            for (trial, offset) in offsets.clone().enumerate() {
                for j in 0..b {
                    dst[offset + j] += src[trial * b + j];
                }
            }
        }
        // Bound each original class column norm before summation. The
        // projected Gram alone hides cancellation and large components in X.
        let mut norm_bounds = vec![0.0; m];
        let mut counts = vec![0; m / b];
        scratch.a.reset(m, m)?;
        for (trial, offset) in offsets.clone().enumerate() {
            counts[offset / b] += 1;
            for j in 0..b {
                norm_bounds[offset + j] += self.norms_sq[trial * b + j].sqrt();
                let start = (trial * b + j) * m;
                scratch
                    .a
                    .add_column_in_place(offset + j, &half[start..start + m]);
            }
        }

        // Use a common scale so the pivots retain their relative magnitudes.
        // Fall back to joint QR when forming normal equations risks losing rank.
        let largest_bound = norm_bounds.iter().copied().fold(self.x_max, f64::max);
        let scale = largest_bound.powi(2);
        if !scale.is_finite() {
            return Ok(None);
        }
        // Each elimination step can add rounding error to a pivot.
        let floor = opts.rank_tol.powi(2).max(m as f64 * f64::EPSILON.sqrt());
        let Some((inverse, min, max)) =
            invert_gram_with_pivots(&scratch.a, &vec![scale; m], floor)?
        else {
            return Ok(None);
        };
        let smallest = self.x_min.min((min * scale).sqrt());
        let largest = self.x_max.max((max * scale).sqrt());
        // For class sums S and their residuals R, a left inverse of [X S]
        // has blocks [X⁺ - X⁺ S R⁺; R⁺]. Bound its norm to ensure every
        // joint QR pivot clears the cutoff, regardless of pivot order.
        // ||R⁺||_F² = trace((R'R)⁻¹).
        let r_inverse_norm = (0..m)
            .map(|i| inverse.as_slice()[i * m + i])
            .sum::<f64>()
            .sqrt();
        let s_norm_bound = norm_bounds.iter().map(|v| v * v).sum::<f64>().sqrt();
        let inverse_bound =
            self.x_inverse_norm * (1.0 + s_norm_bound * r_inverse_norm) + r_inverse_norm;
        let cutoff = (opts.rank_tol * largest_bound).max(f64::EPSILON);
        if !inverse_bound.is_finite() || inverse_bound * cutoff >= 1.0 {
            return Ok(None);
        }
        scratch.ata_inv = inverse;
        scratch.xc.reset(m, ncols)?;
        scratch
            .ata_inv
            .gemm_into(&scratch.s_flat, &mut scratch.xc)?;
        let share = scratch.xc.as_slice();
        let half = scratch.s_flat.as_slice();
        scratch.r_blocks.resize(dims.n * b * b, 0.0);
        scratch.valid.clear();
        let mut gram = ColMajorMatrix::zeros(b, b)?;
        let mut own = ColMajorMatrix::zeros(b, b)?;
        for (trial, offset) in offsets.enumerate() {
            // A singleton is already a class column, even if roundoff
            // leaves a positive residual Gram after subtraction.
            if counts[offset / b] == 1 {
                scratch.valid.push(false);
                continue;
            }
            let start = trial * b;
            // Trial residual Gram = G_ii - H_i' A^-1 H_i.
            for j in 0..b {
                let col = (start + j) * m;
                for i in 0..b {
                    let row = (start + i) * m;
                    let fitted: f64 = (0..m).map(|k| half[row + k] * share[col + k]).sum();
                    gram.as_mut_slice()[j * b + i] =
                        self.gram.as_slice()[(start + j) * ncols + start + i] - fitted;
                    own.as_mut_slice()[j * b + i] = share[col + offset + i];
                }
            }
            if b == 1 {
                let denom = gram.as_slice()[0];
                let valid = residual_gram_is_valid(denom, self.norms_sq[start], opts.rank_tol);
                scratch.valid.push(valid);
                if valid {
                    scratch.r_blocks[trial] = (1.0 - own.as_slice()[0]) / denom;
                }
                continue;
            }
            let inv = invert_residual_gram(&gram, &self.norms_sq[start..start + b], opts.rank_tol)?;
            scratch.valid.push(inv.is_some());
            if let Some(inv) = inv {
                let correction = identity_minus(&own).gemm(&inv)?;
                scratch.r_blocks[start * b..(start + b) * b].copy_from_slice(correction.as_slice());
            }
        }
        Ok(Some(SetupWorkspaceRef {
            basis: b,
            labels: &scratch.labels,
            active_class_positions: &scratch.active_class_positions,
            ata_inv: &scratch.ata_inv,
            xc: &scratch.xc,
            u_flat: &scratch.u_flat,
            v_flat: &scratch.v_flat,
            r_blocks: &scratch.r_blocks,
            valid: &scratch.valid,
            diagnostics: FitDiagnostics {
                invalid_trial_count: scratch.valid.iter().filter(|&&ok| !ok).count(),
                rank: dims.p + m,
                rcond_estimate: smallest / largest,
            },
        }))
    }
}
