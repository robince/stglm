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
