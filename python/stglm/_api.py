from __future__ import annotations

import os
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._native import (
    StglmInputError,
    fit_normalized,
    prepare_permutation_fit_normalized,
)
from ._types import (
    ConditionBlocks,
    ConditionGlmDiagnostics,
    ConditionGlmDims,
    ConditionGlmResult,
    FitDiagnostics,
    FitResult,
    PermutationBatchResult,
    PermutationFitDiagnostics,
    PermutationNpyResult,
    ProblemDims,
)

_VALID_COPY_POLICIES = {"if_needed", "always", "never"}
_INT32_INFO = np.iinfo(np.int32)


def fit(
    X: Any,
    C: Any,
    labels: Any,
    Y: Any,
    *,
    rank_tol: Any = 1e-10,
    voxel_chunk_size: Any = 256,
    check_finite: Any = True,
    copy: str = "if_needed",
) -> FitResult:
    """Fit the structured trialwise GLM.

    Shapes:
    - `X`: `(t, p)`
    - `C`: `(n, t)` for scalar fits or `(n, b, t)` for multi-basis fits
    - `labels`: `(n,)`
    - `Y`: `(t, v)`

    The wrapper normalizes `X` and `Y` into Fortran order, `C` into C order,
    and `labels` into contiguous `int32` before entering Rust.
    """

    copy_policy = _normalize_copy_policy(copy)
    rank_tol_value = _normalize_rank_tol(rank_tol)
    voxel_chunk_size_value = _normalize_voxel_chunk_size(voxel_chunk_size)
    check_finite_value = _normalize_bool(check_finite, name="check_finite")

    x = _normalize_float_matrix("X", X, order="F", copy_policy=copy_policy)
    y = _normalize_float_matrix("Y", Y, order="F", copy_policy=copy_policy)
    c = _normalize_c(C, copy_policy=copy_policy)
    labels_array = _normalize_labels(labels, copy_policy=copy_policy)

    t, p = x.shape
    y_t, v = y.shape
    if y_t != t:
        raise StglmInputError(
            f"Y.shape[0] must match X.shape[0] (time axis): got {y_t} and {t}"
        )

    n = labels_array.shape[0]
    if c.shape[0] != n:
        raise StglmInputError(
            f"C.shape[0] must match labels.shape[0] (trial axis): got {c.shape[0]} and {n}"
        )
    if c.shape[-1] != t:
        raise StglmInputError(
            f"C.shape[-1] must match X.shape[0] (time axis): got {c.shape[-1]} and {t}"
        )

    b = 1 if c.ndim == 2 else int(c.shape[1])
    if min(t, p, n, b, v) <= 0:
        raise StglmInputError(
            f"all derived dimensions must be positive, got t={t}, p={p}, n={n}, b={b}, v={v}"
        )

    if check_finite_value:
        _check_finite("X", x)
        _check_finite("C", c)
        _check_finite("Y", y)

    betas_flat, diagnostics_fields, dims_fields = fit_normalized(
        x,
        c,
        labels_array,
        y,
        rank_tol=rank_tol_value,
        voxel_chunk_size=voxel_chunk_size_value,
    )
    diagnostics = FitDiagnostics(*diagnostics_fields)
    dims = ProblemDims(*dims_fields)
    betas = np.reshape(np.asarray(betas_flat, dtype=np.float64), (dims.v, dims.b, dims.n), order="C")
    return FitResult(betas=betas, diagnostics=diagnostics, dims=dims)


def fit_condition_glm(
    X: Any,
    S: Any,
    Y: Any,
    *,
    rank_tol: Any = 1e-10,
    voxel_chunk_size: Any = 1024,
    check_finite: Any = True,
    copy: str = "if_needed",
) -> ConditionGlmResult:
    """Fit the condition-level GLM `Y = X gamma + sum_k S_k alpha_k + error`.

    This is the base model of the single-trial estimator in `fit`: a trial's
    betas are its condition's `alpha_k` plus a trial-specific correction. It is
    written in NumPy because it is one factorization and a few matrix products.
    `matlab/stglm_fit_condition_glm.m` follows the same steps, and both are
    tested against `tests/fixtures/condition_glm.json`.

    Shapes:
    - `X`: `(t, p)` nuisance regressors
    - `S`: `(k, b, t)` condition blocks, always 3-D. Use `(1, b, t)` for a
      pooled fit and `(k, 1, t)` for scalar conditions.
    - `Y`: `(t, v)`

    Each design column is scaled to unit norm before factorizing, so the rank
    decision does not depend on column units. Rank-deficient designs raise
    `StglmInputError` naming the columns involved. `check_finite=False` skips
    the check of `Y` only. A voxel with non-finite data then gets NaN results.

    Returns betas `(v, b, k)`, nuisance coefficients `(v, p)` and the residual
    sum of squares per voxel `(v,)`.
    """

    copy_policy = _normalize_copy_policy(copy)
    rank_tol_value = _normalize_rank_tol(rank_tol)
    chunk = _normalize_voxel_chunk_size(voxel_chunk_size)
    check_finite_value = _normalize_bool(check_finite, name="check_finite")

    x = _normalize_float_matrix("X", X, order="F", copy_policy=copy_policy)
    y = _normalize_float_matrix("Y", Y, order="F", copy_policy=copy_policy)
    s = _normalize_condition_blocks(S, copy_policy=copy_policy)

    t, p = x.shape
    if y.shape[0] != t:
        raise StglmInputError(
            f"Y.shape[0] must match X.shape[0] (time axis): got {y.shape[0]} and {t}"
        )
    if s.shape[2] != t:
        raise StglmInputError(
            f"S.shape[2] must match X.shape[0] (time axis): got {s.shape[2]} and {t}"
        )
    k, b = int(s.shape[0]), int(s.shape[1])
    v = int(y.shape[1])
    if min(t, p, b, k, v) <= 0:
        raise StglmInputError(
            f"all derived dimensions must be positive, got t={t}, p={p}, b={b}, k={k}, v={v}"
        )
    q = p + k * b
    if t < q:
        raise StglmInputError(f"need at least p + k*b = {q} time points, got {t}")

    _check_finite("X", x)
    _check_finite("S", s)
    if check_finite_value:
        _check_finite("Y", y)

    # A = [X | S_0 ... S_(k-1)], one column per condition and basis function.
    a = np.column_stack([x, s.reshape(k * b, t).T])
    scale = np.linalg.norm(a, axis=0)
    zero = np.flatnonzero(scale == 0.0)
    if zero.size:
        raise StglmInputError(
            f"design is rank deficient: all-zero columns: {_describe_columns(zero, p, b)}. "
            "Remove them, or drop conditions with no events"
        )
    q_mat, r_mat = np.linalg.qr(a / scale)

    # R has the singular values and right singular vectors of the scaled design.
    # Columns with weight in a null vector are the ones that are dependent.
    _, singular, vt = np.linalg.svd(r_mat)
    null = singular <= rank_tol_value * singular[0]
    rank = q - int(null.sum())
    if rank < q:
        involved = np.flatnonzero((np.abs(vt[null]) > 1e-6).any(axis=0))
        raise StglmInputError(
            f"design is rank deficient (rank {rank} for {q} columns): these columns are "
            f"linearly dependent: {_describe_columns(involved, p, b)}. Check for overlap "
            "between X and S, regularly spaced events, or FIR windows longer than the "
            "gaps between runs"
        )

    qty = q_mat.T @ y
    coeffs = np.linalg.solve(r_mat, qty) / scale[:, np.newaxis]
    rss = np.empty(v)
    for start in range(0, v, chunk):
        voxels = slice(start, start + chunk)
        residual = y[:, voxels] - q_mat @ qty[:, voxels]
        rss[voxels] = np.einsum("ij,ij->j", residual, residual)

    return ConditionGlmResult(
        betas=np.ascontiguousarray(coeffs[p:].T.reshape(v, k, b).transpose(0, 2, 1)),
        gamma=np.ascontiguousarray(coeffs[:p].T),
        rss=rss,
        diagnostics=ConditionGlmDiagnostics(
            rank=rank,
            column_count=q,
            rcond=float(singular[-1] / singular[0]),
            row_count=t,
            rows_minus_rank=t - rank,
        ),
        dims=ConditionGlmDims(t=t, p=p, b=b, k=k, v=v),
    )


def _describe_columns(columns: NDArray[np.integer], p: int, b: int) -> str:
    max_listed = 8
    names = [
        f"X column {col}" if col < p else f"S condition {(col - p) // b} basis {(col - p) % b}"
        for col in columns[:max_listed].tolist()
    ]
    if len(columns) > max_listed:
        names.append(f"and {len(columns) - max_listed} more")
    return ", ".join(names)


def sum_condition_blocks(C: Any, labels: Any) -> ConditionBlocks:
    """Sum trial blocks by label into condition blocks for `fit_condition_glm`.

    `C` is `(n, b, t)` or `(n, t)` (one basis function), and `labels` is any
    integer vector of length `n`. Labels need not be contiguous or start at
    zero, so combined labels such as `run * K + condition` work directly.
    Absent labels are omitted rather than returned as zero blocks.

    Returns `S` with shape `(k, b, t)` and the sorted label value of each
    condition in `condition_ids`, which keeps the dtype of `labels`.
    """

    c = np.asarray(C)
    if c.ndim == 2:
        c = c[:, np.newaxis, :]
    if c.ndim != 3:
        raise StglmInputError(f"C must be 2-D or 3-D, got ndim={c.ndim}")
    if c.dtype.kind in {"c", "O"}:
        raise StglmInputError("C must not have complex or object dtype")
    label_array = np.asarray(labels)
    if label_array.ndim != 1:
        raise StglmInputError(f"labels must be 1-D, got ndim={label_array.ndim}")
    if label_array.dtype.kind not in {"i", "u"}:
        raise StglmInputError("labels must use an integer dtype")
    if label_array.shape[0] != c.shape[0]:
        raise StglmInputError(
            f"C.shape[0] must match labels.shape[0] (trial axis): got {c.shape[0]} and {label_array.shape[0]}"
        )
    if label_array.size == 0:
        raise StglmInputError("labels must not be empty")

    condition_ids, inverse = np.unique(label_array, return_inverse=True)
    s = np.zeros((condition_ids.size, c.shape[1], c.shape[2]), dtype=np.float64)
    np.add.at(s, inverse.reshape(-1), c.astype(np.float64, copy=False))
    return ConditionBlocks(S=s, condition_ids=condition_ids)


class PreparedPermutationFit:
    def __init__(self, native: Any, trial_count: int, x: NDArray[np.float64], c: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        self._native = native
        self._trial_count = trial_count
        self._x = x
        self._c = c
        self._y = y

    def fit(self, labels: Any) -> FitResult:
        labels_array = _normalize_labels(labels, copy_policy="if_needed")
        if labels_array.shape[0] != self._trial_count:
            raise StglmInputError(
                f"labels.shape[0] must match the prepared trial count {self._trial_count}, got {labels_array.shape[0]}"
            )

        betas_flat, diagnostics_fields, dims_fields = self._native.fit(labels_array)
        diagnostics = FitDiagnostics(*diagnostics_fields)
        dims = ProblemDims(*dims_fields)
        betas = np.reshape(np.asarray(betas_flat, dtype=np.float64), (dims.v, dims.b, dims.n), order="C")
        return FitResult(betas=betas, diagnostics=diagnostics, dims=dims)

    def fit_many(
        self,
        labelings: Any,
        *,
        output: str = "memory",
        path: Any | None = None,
        num_threads: Any = None,
        block_size: Any = None,
    ) -> PermutationBatchResult | PermutationNpyResult:
        labelings_array = _normalize_labelings(labelings)
        if labelings_array.shape[1] != self._trial_count:
            raise StglmInputError(
                f"labelings.shape[1] must match the prepared trial count {self._trial_count}, got {labelings_array.shape[1]}"
            )
        num_threads_value = _normalize_optional_positive_int(
            "num_threads", num_threads
        )
        block_size_value = _normalize_optional_positive_int(
            "block_size", block_size
        )

        if output == "memory":
            if path is not None:
                raise StglmInputError("path is only valid when output='npy'")
            betas_flat, diagnostics_fields, shape_fields = self._native.fit_many(
                labelings_array,
                num_threads=num_threads_value,
                block_size=block_size_value,
            )
            permutation_count, voxel_count, basis_count, trial_count = shape_fields
            betas = np.reshape(
                np.asarray(betas_flat, dtype=np.float64),
                (permutation_count, voxel_count, basis_count, trial_count),
                order="C",
            )
            diagnostics = [
                PermutationFitDiagnostics(*fields) for fields in diagnostics_fields
            ]
            return PermutationBatchResult(betas=betas, diagnostics=diagnostics)

        if output == "npy":
            if path is None:
                raise StglmInputError("path is required when output='npy'")
            try:
                normalized_path = os.fsdecode(path)
            except TypeError:
                raise StglmInputError("path must be path-like when output='npy'") from None
            (
                output_path,
                diagnostics_path,
                dtype,
                fortran_order,
                shape_fields,
            ) = self._native.fit_many_npy(
                labelings_array,
                normalized_path,
                num_threads=num_threads_value,
                block_size=block_size_value,
            )
            permutation_count, voxel_count, basis_count, trial_count = shape_fields
            return PermutationNpyResult(
                path=output_path,
                diagnostics_path=diagnostics_path,
                shape=(permutation_count, voxel_count, basis_count, trial_count),
                dtype=dtype,
                fortran_order=fortran_order,
            )

        raise StglmInputError("output must be either 'memory' or 'npy'")


def prepare_permutation_fit(
    X: Any,
    C: Any,
    Y: Any,
    *,
    rank_tol: Any = 1e-10,
    voxel_chunk_size: Any = 256,
    check_finite: Any = True,
    copy: str = "if_needed",
) -> PreparedPermutationFit:
    copy_policy = _normalize_copy_policy(copy)
    rank_tol_value = _normalize_rank_tol(rank_tol)
    voxel_chunk_size_value = _normalize_voxel_chunk_size(voxel_chunk_size)
    check_finite_value = _normalize_bool(check_finite, name="check_finite")

    x = _normalize_float_matrix("X", X, order="F", copy_policy=copy_policy)
    y = _normalize_float_matrix("Y", Y, order="F", copy_policy=copy_policy)
    c = _normalize_c(C, copy_policy=copy_policy)

    t, _ = x.shape
    y_t, _ = y.shape
    if y_t != t:
        raise StglmInputError(
            f"Y.shape[0] must match X.shape[0] (time axis): got {y_t} and {t}"
        )

    trial_count = int(c.shape[0])
    if c.shape[-1] != t:
        raise StglmInputError(
            f"C.shape[-1] must match X.shape[0] (time axis): got {c.shape[-1]} and {t}"
        )

    basis_count = 1 if c.ndim == 2 else int(c.shape[1])
    voxel_count = int(y.shape[1])
    if min(t, x.shape[1], trial_count, basis_count, voxel_count) <= 0:
        raise StglmInputError(
            f"all derived dimensions must be positive, got t={t}, p={x.shape[1]}, n={trial_count}, b={basis_count}, v={voxel_count}"
        )

    if check_finite_value:
        _check_finite("X", x)
        _check_finite("C", c)
        _check_finite("Y", y)

    native = prepare_permutation_fit_normalized(
        x,
        c,
        y,
        rank_tol=rank_tol_value,
        voxel_chunk_size=voxel_chunk_size_value,
    )
    return PreparedPermutationFit(native=native, trial_count=trial_count, x=x, c=c, y=y)


def open_permutation_npy(path: Any, mmap_mode: str = "r") -> NDArray[np.float64]:
    array = np.load(os.fspath(path), mmap_mode=mmap_mode, allow_pickle=False)
    if array.dtype != np.float64 or array.ndim != 4 or not array.flags.c_contiguous:
        raise StglmInputError(
            "permutation beta file must be a C-contiguous float64 .npy array with shape (m, v, b, n)"
        )
    return array


def load_permutation_diagnostics(path: Any) -> list[PermutationFitDiagnostics]:
    array = np.load(os.fspath(path), allow_pickle=False)
    if array.dtype != np.float64 or array.ndim != 2 or array.shape[1] != 5:
        raise StglmInputError(
            "permutation diagnostics file must be a float64 .npy array with shape (m, 5)"
        )

    diagnostics: list[PermutationFitDiagnostics] = []
    for row in np.asarray(array, dtype=np.float64):
        status = int(row[0])
        diagnostics.append(
            PermutationFitDiagnostics(
                invalid_trial_count=int(row[1]),
                rank=int(row[2]),
                rcond_estimate=float(row[3]),
                class_count=int(row[4]),
                status=status,
                error=_status_to_error(status),
            )
        )
    return diagnostics


def _normalize_copy_policy(copy: Any) -> str:
    if copy not in _VALID_COPY_POLICIES:
        allowed = ", ".join(sorted(_VALID_COPY_POLICIES))
        raise StglmInputError(f"copy must be one of {{{allowed}}}, got {copy!r}")
    return copy


def _status_to_error(status: int) -> str | None:
    if status == 0:
        return None
    messages = {
        1: "shape mismatch",
        2: "invalid label",
        3: "non-finite input",
        4: "invalid option",
        5: "invalid input",
        100: "internal error",
    }
    return messages.get(status, f"status {status}")


def _normalize_bool(value: Any, *, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise StglmInputError(f"{name} must be a bool")


def _normalize_optional_positive_int(name: str, value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise StglmInputError(f"{name} must be an integer or None")
    try:
        integer = int(value)
    except (TypeError, ValueError):
        raise StglmInputError(f"{name} must be an integer or None") from None
    if integer != value:
        raise StglmInputError(f"{name} must be an integer-valued scalar")
    if integer <= 0:
        raise StglmInputError(f"{name} must be a positive integer")
    return integer


def _normalize_rank_tol(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise StglmInputError("rank_tol must be a finite positive scalar")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise StglmInputError("rank_tol must be a finite positive scalar") from None
    if not np.isfinite(out) or out <= 0.0:
        raise StglmInputError("rank_tol must be a finite positive scalar")
    return out


def _normalize_voxel_chunk_size(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise StglmInputError("voxel_chunk_size must be a positive integer")
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise StglmInputError("voxel_chunk_size must be a positive integer") from None
    if out <= 0:
        raise StglmInputError("voxel_chunk_size must be a positive integer")
    if out != value:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            numeric_value = None
        if numeric_value is None or not numeric_value.is_integer():
            raise StglmInputError("voxel_chunk_size must be a positive integer")
    return out


def _normalize_float_matrix(
    name: str,
    value: Any,
    *,
    order: str,
    copy_policy: str,
) -> NDArray[np.float64]:
    if copy_policy == "never":
        if not isinstance(value, np.ndarray):
            raise StglmInputError(
                f"{name} must already be a NumPy ndarray when copy='never'"
            )
        array = value
        if array.ndim != 2:
            raise StglmInputError(f"{name} must be 2-D, got ndim={array.ndim}")
        if array.dtype != np.float64:
            raise StglmInputError(
                f"{name} must have dtype float64 when copy='never', got {array.dtype}"
            )
        if order == "F" and not array.flags.f_contiguous:
            raise StglmInputError(
                f"{name} must be Fortran-contiguous when copy='never'"
            )
        if order == "C" and not array.flags.c_contiguous:
            raise StglmInputError(f"{name} must be C-contiguous when copy='never'")
        return array

    array = np.asarray(value)
    if array.ndim != 2:
        raise StglmInputError(f"{name} must be 2-D, got ndim={array.ndim}")
    if array.dtype.kind in {"c", "O"}:
        raise StglmInputError(f"{name} must not have complex or object dtype")

    try:
        if copy_policy == "always":
            return np.array(array, dtype=np.float64, order=order, copy=True)
        if order == "F":
            return np.asfortranarray(array, dtype=np.float64)
        return np.ascontiguousarray(array, dtype=np.float64)
    except (TypeError, ValueError):
        raise StglmInputError(f"{name} must be coercible to float64") from None


def _normalize_c(value: Any, *, copy_policy: str) -> NDArray[np.float64]:
    if copy_policy == "never":
        if not isinstance(value, np.ndarray):
            raise StglmInputError(
                "C must already be a NumPy ndarray when copy='never'"
            )
        array = value
        if array.ndim not in {2, 3}:
            raise StglmInputError(f"C must be 2-D or 3-D, got ndim={array.ndim}")
        if array.dtype != np.float64:
            raise StglmInputError(
                f"C must have dtype float64 when copy='never', got {array.dtype}"
            )
        if not array.flags.c_contiguous:
            raise StglmInputError("C must be C-contiguous when copy='never'")
        return array

    array = np.asarray(value)
    if array.ndim not in {2, 3}:
        raise StglmInputError(f"C must be 2-D or 3-D, got ndim={array.ndim}")
    if array.dtype.kind in {"c", "O"}:
        raise StglmInputError("C must not have complex or object dtype")

    try:
        if copy_policy == "always":
            return np.array(array, dtype=np.float64, order="C", copy=True)
        return np.ascontiguousarray(array, dtype=np.float64)
    except (TypeError, ValueError):
        raise StglmInputError("C must be coercible to float64") from None


def _normalize_condition_blocks(value: Any, *, copy_policy: str) -> NDArray[np.float64]:
    if copy_policy == "never":
        if not isinstance(value, np.ndarray):
            raise StglmInputError("S must already be a NumPy ndarray when copy='never'")
        array = value
    else:
        array = np.asarray(value)
    if array.ndim != 3:
        raise StglmInputError(
            f"S must be 3-D with shape (k, b, t), got ndim={array.ndim}. "
            "Use S[np.newaxis] for a pooled fit or S[:, np.newaxis, :] for scalar conditions"
        )
    if copy_policy == "never":
        if array.dtype != np.float64:
            raise StglmInputError(
                f"S must have dtype float64 when copy='never', got {array.dtype}"
            )
        if not array.flags.c_contiguous:
            raise StglmInputError("S must be C-contiguous when copy='never'")
        return array
    if array.dtype.kind in {"c", "O"}:
        raise StglmInputError("S must not have complex or object dtype")
    try:
        if copy_policy == "always":
            return np.array(array, dtype=np.float64, order="C", copy=True)
        return np.ascontiguousarray(array, dtype=np.float64)
    except (TypeError, ValueError):
        raise StglmInputError("S must be coercible to float64") from None


def _normalize_labels(value: Any, *, copy_policy: str) -> NDArray[np.int32]:
    if copy_policy == "never":
        if not isinstance(value, np.ndarray):
            raise StglmInputError(
                "labels must already be a NumPy ndarray when copy='never'"
            )
        array = value
        if array.ndim != 1:
            raise StglmInputError(f"labels must be 1-D, got ndim={array.ndim}")
        if array.dtype != np.int32:
            raise StglmInputError(
                f"labels must have dtype int32 when copy='never', got {array.dtype}"
            )
        if not array.flags.c_contiguous:
            raise StglmInputError("labels must be contiguous when copy='never'")
        if array.size and np.min(array) < 0:
            raise StglmInputError("labels must be non-negative")
        return array

    array = np.asarray(value)
    if array.ndim != 1:
        raise StglmInputError(f"labels must be 1-D, got ndim={array.ndim}")
    if array.dtype.kind not in {"i", "u"}:
        raise StglmInputError("labels must use an integer dtype in v1")
    if array.size:
        label_min = int(np.min(array))
        label_max = int(np.max(array))
        if label_min < 0:
            raise StglmInputError("labels must be non-negative")
        if label_max > _INT32_INFO.max:
            raise StglmInputError("labels must fit in int32")

    if copy_policy == "always":
        return np.array(array, dtype=np.int32, order="C", copy=True)
    return np.ascontiguousarray(array, dtype=np.int32)


def _check_finite(name: str, array: NDArray[np.generic]) -> None:
    if not np.isfinite(array).all():
        raise StglmInputError(f"{name} must contain only finite values")


def _normalize_labelings(value: Any) -> NDArray[np.int32]:
    array = np.asarray(value)
    if array.ndim != 2:
        raise StglmInputError(f"labelings must be 2-D, got ndim={array.ndim}")
    if array.dtype.kind not in {"i", "u"}:
        raise StglmInputError("labelings must use an integer dtype")
    if array.size:
        label_min = int(np.min(array))
        label_max = int(np.max(array))
        if label_min < 0:
            raise StglmInputError("labelings must be non-negative")
        if label_max > _INT32_INFO.max:
            raise StglmInputError("labelings must fit in int32")
    return np.ascontiguousarray(array, dtype=np.int32)
