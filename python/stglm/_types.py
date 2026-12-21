from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FitDiagnostics:
    invalid_trial_count: int
    rank: int
    rcond_estimate: float


@dataclass(frozen=True)
class ProblemDims:
    t: int
    p: int
    n: int
    b: int
    k: int
    v: int


@dataclass(frozen=True)
class FitResult:
    betas: NDArray[np.float64]
    diagnostics: FitDiagnostics
    dims: ProblemDims


@dataclass(frozen=True)
class PermutationFitDiagnostics:
    invalid_trial_count: int
    rank: int
    rcond_estimate: float
    class_count: int
    status: int
    error: str | None


@dataclass(frozen=True)
class PermutationBatchResult:
    betas: NDArray[np.float64]
    diagnostics: Sequence[PermutationFitDiagnostics]


@dataclass(frozen=True)
class PermutationNpyResult:
    path: str
    diagnostics_path: str
    shape: tuple[int, int, int, int]
    dtype: str
    fortran_order: bool


@dataclass(frozen=True)
class ConditionGlmDiagnostics:
    """Diagnostics for a condition-level fit.

    `rcond` is the reciprocal condition number of the column-scaled design: its
    smallest singular value over its largest. `rows_minus_rank` is not an
    inferential degrees of freedom: filtering and temporal correlation reduce
    the effective value.
    """

    rank: int
    column_count: int
    rcond: float
    row_count: int
    rows_minus_rank: int


@dataclass(frozen=True)
class ConditionGlmDims:
    t: int
    p: int
    b: int
    k: int
    v: int


@dataclass(frozen=True)
class ConditionGlmResult:
    betas: NDArray[np.float64]
    """Condition coefficients, shape (v, b, k)."""
    gamma: NDArray[np.float64]
    """Nuisance coefficients, shape (v, p)."""
    rss: NDArray[np.float64]
    """Residual sum of squares per voxel, shape (v,)."""
    diagnostics: ConditionGlmDiagnostics
    dims: ConditionGlmDims


@dataclass(frozen=True)
class ConditionBlocks:
    S: NDArray[np.float64]
    """Summed condition blocks, shape (k, b, t)."""
    condition_ids: NDArray[np.integer]
    """Sorted label value for each condition in S, with the dtype of the labels."""
