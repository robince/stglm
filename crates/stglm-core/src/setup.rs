use crate::error::StglmError;
use crate::input::FitInputRef;
use crate::linalg::{Decomposition, PivotedQr};
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
use crate::types::FitDiagnostics;
use crate::workspace::ProblemData;

pub(crate) struct SetupWorkspace<'a> {
    problem: ProblemData<'a>,
    labels: Vec<usize>,
    u_flat: ColMajorMatrix,
    v_flat: ColMajorMatrix,
    r_blocks: Vec<f64>,
    valid: Vec<bool>,
    diagnostics: FitDiagnostics,
}

impl<'a> SetupWorkspace<'a> {
    pub(crate) fn problem(&self) -> &ProblemData<'a> {
        &self.problem
    }

    pub(crate) fn class(&self, trial: usize) -> usize {
        self.labels[trial]
    }

    pub(crate) fn u_flat(&self) -> &ColMajorMatrix {
        &self.u_flat
    }

    pub(crate) fn v_flat(&self) -> &ColMajorMatrix {
        &self.v_flat
    }

    pub(crate) fn r_block_slice(&self, trial: usize) -> &[f64] {
        let basis = self.problem.dims().b;
        let block_len = basis * basis;
        let offset = trial * block_len;
        &self.r_blocks[offset..offset + block_len]
    }

    pub(crate) fn diagnostics(&self) -> &FitDiagnostics {
        &self.diagnostics
    }

    pub(crate) fn valid(&self) -> &[bool] {
        &self.valid
    }
}

pub(crate) fn build_workspace<'a>(
    input: &'a FitInputRef<'a>,
) -> Result<SetupWorkspace<'a>, StglmError> {
    let problem = ProblemData::new(input.x(), input.c(), input.dims())?;
    debug_assert_eq!(problem.c().rows(), problem.c_flat().rows());
    let active_class_blocks = active_class_blocks(input);
    let s_flat = build_class_sums(input, &active_class_blocks);
    let a = concat_x_and_s(problem.x(), &s_flat);
    let qr = PivotedQr::factorize(&a, input.opts().rank_tol)?;
    let xc = qr.solve_many(problem.c_flat())?;
    let v_flat = problem.c_flat().subtract(&a.gemm(&xc)?)?;
    let u_active = qr.selected_solution_rows(problem.class_sum_offset(), s_flat.cols())?;
    let u_flat = expand_class_solution_rows(input.dims(), &active_class_blocks, &u_active)?;
    let (r_blocks, valid) = build_trial_corrections(input, &u_flat, &v_flat)?;
    let diagnostics = FitDiagnostics {
        invalid_trial_count: valid.iter().filter(|&&ok| !ok).count(),
        rank: qr.rank(),
        rcond_estimate: qr.rcond_estimate(),
    };

    Ok(SetupWorkspace {
        problem,
        labels: input.labels().iter().map(|&label| label as usize).collect(),
        u_flat,
        v_flat,
        r_blocks,
        valid,
        diagnostics,
    })
}

fn active_class_blocks(input: &FitInputRef<'_>) -> Vec<Option<usize>> {
    let dims = input.dims();
    let mut present = vec![false; dims.k];
    for &label in input.labels() {
        present[label as usize] = true;
    }

    let mut next_block = 0;
    present
        .into_iter()
        .map(|is_present| {
            if is_present {
                let block = next_block;
                next_block += 1;
                Some(block)
            } else {
                None
            }
        })
        .collect()
}

fn build_class_sums(
    input: &FitInputRef<'_>,
    active_class_blocks: &[Option<usize>],
) -> ColMajorMatrix {
    let dims = input.dims();
    let active_class_count = active_class_blocks.iter().flatten().count();
    let mut s_flat = ColMajorMatrix::zeros(dims.t, active_class_count * dims.b)
        .expect("validated class-sum shape");
    for trial in 0..dims.n {
        let class = input.labels()[trial] as usize;
        let active_block = active_class_blocks[class].expect("labeled classes are active");
        for basis in 0..dims.b {
            s_flat.add_column_in_place(
                active_block * dims.b + basis,
                input.c().column(trial, basis),
            );
        }
    }
    s_flat
}

fn expand_class_solution_rows(
    dims: crate::types::ProblemDims,
    active_class_blocks: &[Option<usize>],
    u_active: &ColMajorMatrix,
) -> Result<ColMajorMatrix, StglmError> {
    let mut u_flat = ColMajorMatrix::zeros(dims.k * dims.b, u_active.cols())?;

    // Empty classes stay zeroed; active classes are copied back into their original slots.
    for (class, active_block) in active_class_blocks.iter().enumerate() {
        let Some(active_block) = active_block else {
            continue;
        };

        for basis in 0..dims.b {
            let src_row = active_block * dims.b + basis;
            let dst_row = class * dims.b + basis;
            for col in 0..u_active.cols() {
                let src_index = col * u_active.rows() + src_row;
                let dst_index = col * u_flat.rows() + dst_row;
                u_flat.as_mut_slice()[dst_index] = u_active.as_slice()[src_index];
            }
        }
    }

    Ok(u_flat)
}

fn concat_x_and_s(x: &ColMajorMatrix, s_flat: &ColMajorMatrix) -> ColMajorMatrix {
    assert_eq!(x.rows(), s_flat.rows());

    let rows = x.rows();
    let mut out = ColMajorMatrix::zeros(rows, x.cols() + s_flat.cols())
        .expect("validated concatenated design shape");
    for col in 0..x.cols() {
        let src_offset = col * rows;
        let dst_offset = col * rows;
        out.as_mut_slice()[dst_offset..dst_offset + rows]
            .copy_from_slice(&x.as_slice()[src_offset..src_offset + rows]);
    }
    for col in 0..s_flat.cols() {
        let src_offset = col * rows;
        let dst_col = x.cols() + col;
        let dst_offset = dst_col * rows;
        out.as_mut_slice()[dst_offset..dst_offset + rows]
            .copy_from_slice(&s_flat.as_slice()[src_offset..src_offset + rows]);
    }
    out
}

fn build_trial_corrections(
    input: &FitInputRef<'_>,
    u_flat: &ColMajorMatrix,
    v_flat: &ColMajorMatrix,
) -> Result<(Vec<f64>, Vec<bool>), StglmError> {
    let dims = input.dims();
    let mut r_blocks = vec![0.0; dims.n * dims.b * dims.b];
    let mut valid = vec![false; dims.n];

    for (trial, valid_trial) in valid.iter_mut().enumerate() {
        let class = input.labels()[trial] as usize;
        let u_class = u_flat.block(class * dims.b, dims.b);
        let c_trial = trial_basis_matrix(input.c(), trial);
        let v_trial = v_flat.column_block(trial * dims.b, dims.b);
        let uc = u_class.gemm(&c_trial)?;
        // The spec defines G_i = C_i^T V_i, but V_i = Q C_i where Q is the
        // symmetric idempotent projector, so V_i^T V_i = C_i^T Q^T Q C_i
        // = C_i^T Q C_i = G_i. Computing V_i^T V_i avoids forming C_i
        // separately.
        let gram = v_trial.transpose_gemm(&v_trial)?;

        if let Some(gram_inv) = invert_square(&gram, input.opts().rank_tol)? {
            // The spec defines R_i = G_i^{-1}(I - M_i) and applies R_i^T P_i.
            // We store (I - M_i) G_i^{-1} instead and apply R * P directly,
            // which yields the same result: ((I-M) G^{-1}) P = R_spec^T P.
            let r_block = identity_minus(&uc).gemm(&gram_inv)?;
            let block_len = dims.b * dims.b;
            let offset = trial * block_len;
            r_blocks[offset..offset + block_len].copy_from_slice(r_block.as_slice());
            *valid_trial = true;
        }
    }

    Ok((r_blocks, valid))
}

fn trial_basis_matrix(c: &ColMajorTensor3, trial: usize) -> ColMajorMatrix {
    let rows = c.rows();
    let mut out =
        ColMajorMatrix::zeros(rows, c.basis()).expect("validated trial basis matrix shape");
    for basis in 0..c.basis() {
        let dst_offset = basis * rows;
        out.as_mut_slice()[dst_offset..dst_offset + rows].copy_from_slice(c.column(trial, basis));
    }
    out
}

fn identity_minus(matrix: &ColMajorMatrix) -> ColMajorMatrix {
    assert_eq!(matrix.rows(), matrix.cols());

    let size = matrix.rows();
    let mut out = ColMajorMatrix::zeros(size, size).expect("validated square matrix shape");
    for col in 0..size {
        for row in 0..size {
            let idx = col * size + row;
            out.as_mut_slice()[idx] = if row == col { 1.0 } else { 0.0 } - matrix.as_slice()[idx];
        }
    }
    out
}

fn invert_square(
    matrix: &ColMajorMatrix,
    rank_tol: f64,
) -> Result<Option<ColMajorMatrix>, StglmError> {
    if matrix.rows() != matrix.cols() {
        return Err(StglmError::ShapeMismatch {
            name: "square inverse",
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", matrix.rows(), matrix.cols()),
        });
    }

    let n = matrix.rows();
    if n == 0 {
        return Ok(Some(ColMajorMatrix::zeros(0, 0)?));
    }

    let width = n.checked_mul(2).ok_or_else(|| StglmError::ShapeMismatch {
        name: "square inverse",
        expected: "non-overflowing augmented width".to_string(),
        actual: format!("{n} * 2 overflowed"),
    })?;
    let total = n
        .checked_mul(width)
        .ok_or_else(|| StglmError::ShapeMismatch {
            name: "square inverse",
            expected: "non-overflowing augmented allocation".to_string(),
            actual: format!("{n} * {width} overflowed"),
        })?;
    let mut aug = vec![0.0; total];

    for row in 0..n {
        for col in 0..n {
            aug[row * width + col] = matrix.as_slice()[col * n + row];
        }
        aug[row * width + n + row] = 1.0;
    }

    let scale = matrix
        .as_slice()
        .iter()
        .fold(0.0_f64, |max_value, &value| max_value.max(value.abs()))
        .max(1.0);
    let pivot_floor = (rank_tol * scale).max(f64::EPSILON);
    for pivot in 0..n {
        let mut best_row = pivot;
        let mut best_abs = aug[pivot * width + pivot].abs();
        for row in pivot + 1..n {
            let value = aug[row * width + pivot].abs();
            if value > best_abs {
                best_abs = value;
                best_row = row;
            }
        }
        if best_abs <= pivot_floor {
            return Ok(None);
        }
        if best_row != pivot {
            for col in 0..width {
                aug.swap(pivot * width + col, best_row * width + col);
            }
        }

        let diag = aug[pivot * width + pivot];
        for col in 0..width {
            aug[pivot * width + col] /= diag;
        }

        for row in 0..n {
            if row == pivot {
                continue;
            }
            let factor = aug[row * width + pivot];
            if factor == 0.0 {
                continue;
            }
            for col in 0..width {
                aug[row * width + col] -= factor * aug[pivot * width + col];
            }
        }
    }

    let mut inverse = vec![0.0; n * n];
    for col in 0..n {
        for row in 0..n {
            inverse[col * n + row] = aug[row * width + n + col];
        }
    }

    Ok(Some(ColMajorMatrix::from_vec(n, n, inverse)?))
}

#[cfg(test)]
mod tests {
    use super::build_workspace;
    use crate::input::FitInputRef;
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};
    use crate::types::{FitOptions, ProblemDims};

    #[test]
    fn workspace_exposes_shared_u_v_and_small_r_blocks() {
        let x = ColMajorMatrix::from_vec(8, 1, vec![1.0; 8]).unwrap();
        let c = ColMajorTensor3::from_vec(
            8,
            3,
            2,
            vec![
                1.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, //
                0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.4,
            ],
        )
        .unwrap();
        let y = ColMajorMatrix::from_vec(
            8,
            2,
            vec![
                0.2, 0.4, 0.8, 1.1, 0.5, 0.7, 0.6, 0.9, //
                1.0, 1.2, 1.4, 1.6, 0.9, 1.1, 1.3, 1.5,
            ],
        )
        .unwrap();
        let dims = ProblemDims {
            t: 8,
            p: 1,
            n: 3,
            b: 2,
            k: 2,
            v: 2,
        };
        let input = FitInputRef::new(&x, &c, &[0, 1, 0], &y, dims, FitOptions::default()).unwrap();

        let workspace = build_workspace(&input).unwrap();

        assert_eq!(workspace.u_flat.rows(), dims.k * dims.b);
        assert_eq!(workspace.u_flat.cols(), dims.t);
        assert_eq!(workspace.v_flat.rows(), dims.t);
        assert_eq!(workspace.v_flat.cols(), dims.n * dims.b);
        assert_eq!(workspace.r_blocks.len(), dims.n * dims.b * dims.b);
        assert_eq!(workspace.valid.len(), dims.n);
        assert_eq!(
            workspace.valid.iter().filter(|&&ok| !ok).count(),
            workspace.diagnostics.invalid_trial_count
        );
    }
}
