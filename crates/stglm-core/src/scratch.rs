use crate::matrix::ColMajorMatrix;

#[derive(Debug)]
pub(crate) struct SetupScratch {
    pub(crate) s_flat: ColMajorMatrix,
    pub(crate) a: ColMajorMatrix,
    pub(crate) labels: Vec<usize>,
    pub(crate) u_flat: ColMajorMatrix,
    pub(crate) v_flat: ColMajorMatrix,
    pub(crate) r_blocks: Vec<f64>,
    pub(crate) valid: Vec<bool>,
}

impl Default for SetupScratch {
    fn default() -> Self {
        Self {
            s_flat: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
            a: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
            labels: Vec::new(),
            u_flat: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
            v_flat: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
            r_blocks: Vec::new(),
            valid: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct ApplyScratch {
    pub(crate) u_proj: ColMajorMatrix,
    pub(crate) p_flat: ColMajorMatrix,
}

impl Default for ApplyScratch {
    fn default() -> Self {
        Self {
            u_proj: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
            p_flat: ColMajorMatrix::zeros(0, 0).expect("zero-sized matrix is valid"),
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct FitScratch {
    pub(crate) setup: SetupScratch,
    pub(crate) apply: ApplyScratch,
}
