from __future__ import annotations

from dataclasses import dataclass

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
