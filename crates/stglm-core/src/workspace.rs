use crate::error::StglmError;
use crate::matrix::{ColMajorMatrixRef, ColMajorTensor3Ref};

pub(crate) trait WorkspaceProblem {
    fn x(&self) -> ColMajorMatrixRef<'_>;
    fn c(&self) -> ColMajorTensor3Ref<'_>;
    fn c_flat(&self) -> ColMajorMatrixRef<'_>;

    fn class_sum_offset(&self) -> usize {
        self.x().cols()
    }
}

pub(crate) struct ProblemData<'a> {
    x: ColMajorMatrixRef<'a>,
    c: ColMajorTensor3Ref<'a>,
}

impl<'a> ProblemData<'a> {
    pub(crate) fn new(
        x: impl Into<ColMajorMatrixRef<'a>>,
        c: impl Into<ColMajorTensor3Ref<'a>>,
    ) -> Result<Self, StglmError> {
        Ok(Self {
            x: x.into(),
            c: c.into(),
        })
    }
}

impl WorkspaceProblem for ProblemData<'_> {
    fn x(&self) -> ColMajorMatrixRef<'_> {
        self.x
    }

    fn c(&self) -> ColMajorTensor3Ref<'_> {
        self.c
    }

    fn c_flat(&self) -> ColMajorMatrixRef<'_> {
        self.c.flat_view()
    }
}

#[derive(Debug)]
pub(crate) struct PreparedProblemData<'a> {
    x: ColMajorMatrixRef<'a>,
    c: ColMajorTensor3Ref<'a>,
}

impl<'a> PreparedProblemData<'a> {
    pub(crate) fn new(
        x: impl Into<ColMajorMatrixRef<'a>>,
        c: impl Into<ColMajorTensor3Ref<'a>>,
    ) -> Result<Self, StglmError> {
        Ok(Self {
            x: x.into(),
            c: c.into(),
        })
    }
}

impl WorkspaceProblem for PreparedProblemData<'_> {
    fn x(&self) -> ColMajorMatrixRef<'_> {
        self.x
    }

    fn c(&self) -> ColMajorTensor3Ref<'_> {
        self.c
    }

    fn c_flat(&self) -> ColMajorMatrixRef<'_> {
        self.c.flat_view()
    }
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
        let problem = ProblemData::new(x.as_ref(), c.as_ref()).unwrap();

        assert_eq!(problem.c_flat().rows(), 3);
        assert_eq!(problem.c_flat().cols(), 4);
        assert_eq!(
            problem.c_flat().as_slice_memory_order().unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
        );
    }
}
