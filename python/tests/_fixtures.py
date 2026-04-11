from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


ArrayF64 = NDArray[np.float64]
ArrayI32 = NDArray[np.int32]


def small_fixture(basis: int = 1) -> tuple[ArrayF64, ArrayF64, ArrayI32, ArrayF64]:
    n = 4
    k = 2
    t = max(1 + k * basis + basis + 1, n * basis + basis, 8)

    x = np.ones((t, 1), dtype=np.float64, order="F")

    c = np.zeros((n, basis, t), dtype=np.float64)
    for trial in range(n):
        for basis_idx in range(basis):
            main_row = trial * basis + basis_idx
            c[trial, basis_idx, main_row] = 1.0
            decay_row = trial * basis + basis_idx + basis
            if decay_row < t:
                c[trial, basis_idx, decay_row] = 0.1 * (basis_idx + 1)

    y = np.empty((t, 2), dtype=np.float64, order="F")
    y[:, 0] = 0.2 + 0.1 * np.arange(t, dtype=np.float64)
    y[:, 1] = 1.0 + 0.2 * np.arange(t, dtype=np.float64)

    labels = np.array([0, 1, 0, 1], dtype=np.int32)
    if basis == 1:
        return x, c[:, 0, :].copy(order="C"), labels, y
    return x, c.copy(order="C"), labels, y


def direct_trialwise_ols(
    x: ArrayF64,
    c: ArrayF64,
    labels: ArrayI32,
    y: ArrayF64,
) -> ArrayF64:
    t, p = x.shape
    n = labels.shape[0]
    if c.ndim == 2:
        c_blocks = c[:, np.newaxis, :]
    else:
        c_blocks = c
    b = c_blocks.shape[1]
    k = int(labels.max()) + 1
    v = y.shape[1]

    betas = np.empty((v, b, n), dtype=np.float64)
    for trial in range(n):
        columns = [x[:, col] for col in range(p)]
        for cls in range(k):
            for basis_idx in range(b):
                class_sum = np.zeros(t, dtype=np.float64)
                for other_trial in range(n):
                    if other_trial != trial and int(labels[other_trial]) == cls:
                        class_sum += c_blocks[other_trial, basis_idx, :]
                columns.append(class_sum)
        for basis_idx in range(b):
            columns.append(c_blocks[trial, basis_idx, :])

        design = np.column_stack(columns)
        coeffs, *_ = np.linalg.lstsq(design, y, rcond=1e-12)
        betas[:, :, trial] = coeffs[-b:, :].T
    return betas
