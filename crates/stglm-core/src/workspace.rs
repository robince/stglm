use crate::error::StglmError;
use crate::matrix::{ColMajorMatrix, ColMajorTensor3};

pub(crate) trait WorkspaceProblem {
    fn x(&self) -> &ColMajorMatrix;
    fn c(&self) -> &ColMajorTensor3;
    fn c_flat(&self) -> &ColMajorMatrix;

    fn class_sum_offset(&self) -> usize {
        self.x().cols()
    }
}

pub(crate) struct ProblemData<'a> {
    x: &'a ColMajorMatrix,
    c: &'a ColMajorTensor3,
    c_flat: ColMajorMatrix,
}

impl<'a> ProblemData<'a> {
    pub(crate) fn new(x: &'a ColMajorMatrix, c: &'a ColMajorTensor3) -> Result<Self, StglmError> {
        Ok(Self {
            x,
            c,
            c_flat: flatten_trial_blocks(c)?,
        })
    }
}

impl WorkspaceProblem for ProblemData<'_> {
    fn x(&self) -> &ColMajorMatrix {
        self.x
    }

    fn c(&self) -> &ColMajorTensor3 {
        self.c
    }

    fn c_flat(&self) -> &ColMajorMatrix {
        &self.c_flat
    }
}

#[derive(Debug)]
pub(crate) struct PreparedProblemData {
    x: ColMajorMatrix,
    c: ColMajorTensor3,
    c_flat: ColMajorMatrix,
}

impl PreparedProblemData {
    pub(crate) fn new(x: ColMajorMatrix, c: ColMajorTensor3) -> Result<Self, StglmError> {
        let c_flat = flatten_trial_blocks(&c)?;
        Ok(Self { x, c, c_flat })
    }
}

impl WorkspaceProblem for PreparedProblemData {
    fn x(&self) -> &ColMajorMatrix {
        &self.x
    }

    fn c(&self) -> &ColMajorTensor3 {
        &self.c
    }

    fn c_flat(&self) -> &ColMajorMatrix {
        &self.c_flat
    }
}

fn flatten_trial_blocks(c: &ColMajorTensor3) -> Result<ColMajorMatrix, StglmError> {
    let rows = c.rows();
    let mut out = ColMajorMatrix::zeros(rows, c.trials() * c.basis())?;
    for trial in 0..c.trials() {
        for basis in 0..c.basis() {
            let dst_col = trial * c.basis() + basis;
            let dst_offset = dst_col * rows;
            out.as_mut_slice()[dst_offset..dst_offset + rows]
                .copy_from_slice(c.column(trial, basis));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{ProblemData, WorkspaceProblem};
    use crate::matrix::{ColMajorMatrix, ColMajorTensor3};

    #[test]
    fn problem_data_retains_flattened_trial_blocks() {
        let x = ColMajorMatrix::from_vec(3, 1, vec![1.0, 1.0, 1.0]).unwrap();
        let c = ColMajorTensor3::from_vec(
            3,
            2,
            2,
            vec![
                1.0, 2.0, 3.0, //
                4.0, 5.0, 6.0, //
                7.0, 8.0, 9.0, //
                10.0, 11.0, 12.0,
            ],
        )
        .unwrap();
        let problem = ProblemData::new(&x, &c).unwrap();

        assert_eq!(problem.c_flat().rows(), 3);
        assert_eq!(problem.c_flat().cols(), 4);
        assert_eq!(
            problem.c_flat().as_slice(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
    }
}
