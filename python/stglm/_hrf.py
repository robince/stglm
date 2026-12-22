"""HRF bases and trial regressors shared by `fit` and `fit_condition_glm`.

`matlab/stglm_*_basis.m`, `stglm_trial_regressors.m` and `stglm_hrf_curve.m`
follow the same steps, and both languages are tested against
`tests/fixtures/hrf_design.json`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._native import StglmInputError


@dataclass(frozen=True, eq=False)
class HrfBasis:
    """A set of response shapes, as functions of time since event onset.

    Create one with `fir_basis`, `bspline_basis` or `template_basis`. All three
    are stored as splines, so they can be evaluated at any lag and onsets never
    need rounding to the nearest frame.
    """

    kind: str
    """`"fir"`, `"bspline"` or `"template"`."""
    window: tuple[float, float]
    """First and last lag in seconds. Every function is zero outside it."""
    n_basis: int
    """Number of functions, the `b` dimension of `C`, `S` and `betas`."""
    degree: int
    """Spline degree: 0 for FIR, 1 for a template, 3 for cubic B-splines."""
    knots: NDArray[np.float64]
    """Spline knots in seconds, with the end knots repeated."""
    weights: NDArray[np.float64]
    """Spline coefficients of each function, shape (n_splines, n_basis)."""


def fir_basis(window: Any, bin_width: Any) -> HrfBasis:
    """Finite impulse response basis: one free coefficient per time bin.

    `window` is `(start, end)` in seconds after onset, and may start before
    zero. `bin_width` is in seconds and must divide the window exactly. Bin `i`
    is 1 for `start + i*bin_width <= lag < start + (i+1)*bin_width` and 0
    elsewhere. Bins narrower than the frame interval are often left unsampled.
    """

    start, end = _window(window)
    width = _finite_scalar("bin_width", bin_width)
    if width <= 0:
        raise StglmInputError("bin_width must be positive")
    ratio = (end - start) / width
    n_basis = round(ratio)
    if n_basis < 1 or abs(ratio - n_basis) > 1e-6:
        raise StglmInputError(
            f"window length {end - start:g} s must be a whole number of bins of {width:g} s"
        )
    return HrfBasis(
        kind="fir",
        window=(start, end),
        n_basis=n_basis,
        degree=0,
        knots=np.linspace(start, end, n_basis + 1),
        weights=np.eye(n_basis),
    )


def bspline_basis(
    window: Any, n_basis: Any, *, zero_start: bool = False, zero_end: bool = False
) -> HrfBasis:
    """Smooth basis of `n_basis` cubic B-splines with evenly spaced knots.

    `window` is `(start, end)` in seconds after onset. By default the curve is
    free at both ends. `zero_start=True` forces it to zero at `start`, and
    `zero_end=True` at `end`. `n_basis` counts the functions returned, so it is
    the number of coefficients per condition or trial whichever ends are fixed.
    """

    degree = 3
    start, end = _window(window)
    if isinstance(n_basis, (bool, np.bool_)) or not isinstance(n_basis, (int, np.integer)):
        raise StglmInputError("n_basis must be an integer")
    for name, value in (("zero_start", zero_start), ("zero_end", zero_end)):
        if not isinstance(value, (bool, np.bool_)):
            raise StglmInputError(f"{name} must be a bool")
    n_splines = int(n_basis) + int(zero_start) + int(zero_end)
    if n_basis < 1 or n_splines < degree + 1:
        least = max(1, degree + 1 - int(zero_start) - int(zero_end))
        raise StglmInputError(f"n_basis must be at least {least} with these end conditions")
    breaks = np.linspace(start, end, n_splines - degree + 1)
    # Only the first spline is non-zero at the start, and only the last at the end.
    kept = slice(int(zero_start), n_splines - int(zero_end))
    return HrfBasis(
        kind="bspline",
        window=(start, end),
        n_basis=int(n_basis),
        degree=degree,
        knots=_clamped_knots(breaks, degree),
        weights=np.eye(n_splines)[:, kept],
    )


def template_basis(lags: Any, values: Any) -> HrfBasis:
    """Basis made from known response shapes, such as an estimated HRF.

    `lags` are increasing times in seconds after onset. `values` has shape
    `(len(lags),)` for one shape, or `(len(lags), n_basis)` for several, such as
    an HRF and its derivative. Shapes are linearly interpolated between lags and
    zero outside them. Their scale is left as given, and it sets the units of
    the betas.
    """

    lag_array = _finite_vector("lags", lags)
    if lag_array.size < 2 or np.any(np.diff(lag_array) <= 0):
        raise StglmInputError("lags must hold at least two strictly increasing times")
    value_array = _real_array("values", values)
    if value_array.ndim == 1:
        value_array = value_array[:, np.newaxis]
    if value_array.ndim != 2 or value_array.shape[0] != lag_array.size or value_array.shape[1] < 1:
        raise StglmInputError(
            f"values must have shape ({lag_array.size},) or ({lag_array.size}, n_basis), "
            f"got {np.shape(values)}"
        )
    return HrfBasis(
        kind="template",
        window=(float(lag_array[0]), float(lag_array[-1])),
        n_basis=int(value_array.shape[1]),
        degree=1,
        knots=_clamped_knots(lag_array, 1),
        weights=value_array.copy(),
    )


def evaluate_basis(basis: HrfBasis, lags: Any) -> NDArray[np.float64]:
    """Value of each basis function at each lag, shape `(len(lags), n_basis)`."""

    _require_basis(basis)
    lag_array = _finite_vector("lags", lags)
    knots, degree = basis.knots, basis.degree
    breaks = np.unique(knots)

    # A lag that should fall exactly on a knot can miss it by rounding error,
    # which would put a frame in the wrong FIR bin.
    nearest = np.clip(np.searchsorted(breaks, lag_array), 1, breaks.size - 1)
    nearest -= lag_array - breaks[nearest - 1] < breaks[nearest] - lag_array
    on_knot = np.abs(lag_array - breaks[nearest]) <= 1e-6 * np.diff(breaks).min()
    x = np.where(on_knot, breaks[nearest], lag_array)

    # Degree 0: which knot interval holds each lag. The last interval of a
    # continuous basis includes its end point; FIR bins do not.
    interval = np.searchsorted(knots, x, side="right") - 1
    if degree > 0:
        interval[x == breaks[-1]] = knots.size - degree - 2
    inside = (interval >= 0) & (interval < knots.size - 1)
    values = np.zeros((x.size, knots.size - 1))
    values[np.flatnonzero(inside), interval[inside]] = 1.0

    # Cox-de Boor recursion up to the requested degree.
    for d in range(1, degree + 1):
        left, right = knots[: -d - 1], knots[d + 1 :]
        rise = _divide(x[:, np.newaxis] - left, knots[d:-1] - left)
        fall = _divide(right - x[:, np.newaxis], right - knots[1:-d])
        values = rise * values[:, :-1] + fall * values[:, 1:]
    return values @ basis.weights


def trial_regressors(
    onsets: Any,
    frame_times: Any,
    basis: HrfBasis,
    *,
    onset_runs: Any = None,
    frame_runs: Any = None,
) -> NDArray[np.float64]:
    """Build the trial regressors `C` from event onsets.

    `onsets` (`n` trials) and `frame_times` (`t` frames, the rows of `Y`) are in
    seconds on the same clock. Onsets may fall between frames: each regressor is
    the basis evaluated at `frame_time - onset`.

    For concatenated runs, pass the run of each trial as `onset_runs` and of
    each frame as `frame_runs`. A response then never carries over into another
    run, and times may restart at zero in every run.

    Event durations are not used. The basis describes the response to the whole
    event, so its window should cover the event and the recovery after it.

    Returns `C` with shape `(n, b, t)`. Pass it to `fit` for single-trial betas,
    or through `sum_condition_blocks` to `fit_condition_glm` for one response
    per condition.
    """

    _require_basis(basis)
    onset_array = _finite_vector("onsets", onsets)
    times = _finite_vector("frame_times", frame_times)
    if (onset_runs is None) != (frame_runs is None):
        raise StglmInputError("pass both onset_runs and frame_runs, or neither")
    if onset_runs is None:
        onset_run_array = np.zeros(onset_array.size, dtype=np.int64)
        frame_run_array = np.zeros(times.size, dtype=np.int64)
    else:
        onset_run_array = _runs("onset_runs", onset_runs, onset_array.size, "onsets")
        frame_run_array = _runs("frame_runs", frame_runs, times.size, "frame_times")

    frames_of = {run: np.flatnonzero(frame_run_array == run) for run in np.unique(frame_run_array)}
    for frames in frames_of.values():
        if np.any(np.diff(times[frames]) <= 0):
            raise StglmInputError(
                "frame_times must increase within each run. For concatenated runs, "
                "pass onset_runs and frame_runs"
            )

    start, end = basis.window
    slack = 1e-3 * (end - start)
    c = np.zeros((onset_array.size, basis.n_basis, times.size))
    for trial, (onset, run) in enumerate(zip(onset_array, onset_run_array)):
        frames = frames_of.get(run)
        if frames is None:
            raise StglmInputError(f"onset_runs[{trial}] is {run}, which is not in frame_runs")
        # Only frames near the window can be non-zero. The basis decides the edges.
        lags = times[frames] - onset
        near = (lags >= start - slack) & (lags <= end + slack)
        if near.any():
            c[trial][:, frames[near]] = evaluate_basis(basis, lags[near]).T

    empty = np.flatnonzero(~c.any(axis=(1, 2)))
    if empty.size:
        raise StglmInputError(
            f"no frames show a response to trial {empty[0]} (onset {onset_array[empty[0]]:g} s), "
            f"and {empty.size - 1} other trials. Check that onsets and frame_times are both in "
            "seconds on the same clock"
        )
    unused = np.flatnonzero(~c.any(axis=(0, 2)))
    if unused.size:
        raise StglmInputError(
            f"basis function {unused[0]} is zero at every frame for every trial. Check that "
            "bin_width is not shorter than the time between frames, and that the window does "
            "not run past the end of the data"
        )
    return c


def hrf_curve(basis: HrfBasis, betas: Any, lags: Any) -> NDArray[np.float64]:
    """Turn basis coefficients into response curves over time.

    `betas` is the output of either fit, `(v, b, k)` or `(v, b, n)`, made with
    the same `basis`. `lags` are times in seconds after onset. Returns the
    curves with the basis axis replaced by lags: `(v, len(lags), k)`.
    """

    values = evaluate_basis(basis, lags)
    beta_array = _real_array("betas", betas, allow_nan=True)
    if beta_array.ndim < 2 or beta_array.shape[-2] != basis.n_basis:
        raise StglmInputError(
            f"betas must have {basis.n_basis} basis functions on its second-to-last axis, "
            f"got shape {beta_array.shape}"
        )
    return values @ beta_array


def _clamped_knots(breaks: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    return np.concatenate([np.full(degree, breaks[0]), breaks, np.full(degree, breaks[-1])])


def _divide(numerator: NDArray[np.float64], denominator: NDArray[np.float64]) -> NDArray[np.float64]:
    """Divide, giving 0 for the zero-width intervals of repeated knots."""
    safe = np.where(denominator > 0, denominator, 1.0)
    return np.where(denominator > 0, numerator / safe, 0.0)


def _require_basis(value: Any) -> None:
    if not isinstance(value, HrfBasis):
        raise StglmInputError(
            "basis must come from fir_basis, bspline_basis or template_basis"
        )


def _real_array(name: str, value: Any, *, allow_nan: bool = False) -> NDArray[np.float64]:
    array = np.asarray(value)
    if array.dtype.kind not in {"f", "i", "u"}:
        raise StglmInputError(f"{name} must be real numbers")
    array = array.astype(np.float64, copy=False)
    if not allow_nan and not np.isfinite(array).all():
        raise StglmInputError(f"{name} must contain only finite values")
    return array


def _finite_vector(name: str, value: Any) -> NDArray[np.float64]:
    array = _real_array(name, value)
    if array.ndim != 1 or array.size == 0:
        raise StglmInputError(f"{name} must be a non-empty 1-D array, got shape {array.shape}")
    return array


def _finite_scalar(name: str, value: Any) -> float:
    array = _real_array(name, value)
    if array.ndim != 0:
        raise StglmInputError(f"{name} must be a single number")
    return float(array)


def _window(value: Any) -> tuple[float, float]:
    array = _finite_vector("window", value)
    if array.size != 2 or array[0] >= array[1]:
        raise StglmInputError("window must be (start, end) in seconds, with start before end")
    return float(array[0]), float(array[1])


def _runs(name: str, value: Any, size: int, partner: str) -> NDArray[Any]:
    array = np.asarray(value)
    if array.shape != (size,):
        raise StglmInputError(f"{name} must have one entry per entry of {partner} ({size}), got shape {array.shape}")
    if array.dtype.kind not in {"i", "u"}:
        raise StglmInputError(f"{name} must use an integer dtype")
    return array
