from __future__ import annotations

import unittest

import numpy as np

import stglm

from .hrf_design_reference import load_fixture


def true_hrf(lags):
    """A smooth response that is zero at onset and has recovered by 12 s."""
    lags = np.asarray(lags, dtype=float)
    return np.where((lags > 0) & (lags < 12), np.sin(np.pi * lags / 12) ** 2 * np.exp(-lags / 6), 0.0)


def two_run_design():
    """Two runs at 5 Hz with clocks that restart, and jittered onsets."""
    rng = np.random.default_rng(4)
    frame_times = np.tile(np.arange(1500) * 0.2, 2)
    frame_runs = np.repeat([1, 2], 1500)
    onsets = np.concatenate([2 + np.cumsum(rng.uniform(4, 11, 34)) for _ in range(2)])
    onset_runs = np.repeat([1, 2], 34)
    labels = np.tile([0, 1], 34)
    x = np.column_stack([frame_runs == 1, frame_runs == 2]).astype(float)
    return onsets, onset_runs, frame_times, frame_runs, labels, x


class SharedFixtureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = load_fixture()

    def build(self, basis):
        d = self.data
        return stglm.trial_regressors(
            d["onsets"], d["frame_times"], basis, onset_runs=d["onset_runs"], frame_runs=d["frame_runs"]
        )

    def test_fir(self) -> None:
        c = self.build(stglm.fir_basis(**self.data["fir"]))
        np.testing.assert_array_equal(c, np.array(self.data["C_fir"], dtype=float))

    def test_bspline(self) -> None:
        c = self.build(stglm.bspline_basis(**self.data["bspline"]))
        np.testing.assert_allclose(c, self.data["C_bspline"], atol=1e-12)

    def test_template(self) -> None:
        c = self.build(stglm.template_basis(**self.data["template"]))
        np.testing.assert_allclose(c, self.data["C_template"], atol=1e-12)


class BasisTests(unittest.TestCase):
    def test_fir_bins_are_half_open_despite_rounding(self) -> None:
        basis = stglm.fir_basis((0, 20), 0.1)
        self.assertEqual(basis.n_basis, 200)
        onsets = np.arange(0, 1000, 7.3)
        for onset in onsets:
            # Frames that fall exactly on the bin edges, up to rounding.
            values = stglm.evaluate_basis(basis, (onset + np.arange(200) * 0.1) - onset)
            np.testing.assert_array_equal(values, np.eye(200))
        np.testing.assert_array_equal(stglm.evaluate_basis(basis, [-0.01, 20.0]), 0.0)

    def test_bspline_end_conditions(self) -> None:
        for zero_start in (False, True):
            for zero_end in (False, True):
                basis = stglm.bspline_basis((-2, 10), 7, zero_start=zero_start, zero_end=zero_end)
                values = stglm.evaluate_basis(basis, [-2, 10, -2.1, 10.1])
                self.assertEqual(values.shape, (4, 7))
                np.testing.assert_allclose(
                    values.sum(axis=1), [not zero_start, not zero_end, 0, 0], atol=1e-12
                )

    def test_free_bsplines_sum_to_one(self) -> None:
        values = stglm.evaluate_basis(stglm.bspline_basis((0, 20), 10), np.linspace(0, 20, 333))
        np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=1e-12)

    def test_template_accepts_one_shape_as_a_vector(self) -> None:
        basis = stglm.template_basis([0, 1, 3], [0, 2, 0])
        self.assertEqual(basis.n_basis, 1)
        np.testing.assert_allclose(
            stglm.evaluate_basis(basis, [-1, 0, 0.5, 1, 2, 3, 4])[:, 0], [0, 0, 1, 2, 1, 0, 0]
        )

    def test_invalid_bases(self) -> None:
        bad = [
            lambda: stglm.fir_basis((0, 1), 0.3),
            lambda: stglm.fir_basis((0, 1), 0),
            lambda: stglm.fir_basis((2, 1), 0.5),
            lambda: stglm.fir_basis(20, 0.5),
            lambda: stglm.bspline_basis((0, 1), 3),
            lambda: stglm.bspline_basis((0, 1), 5.0),
            lambda: stglm.bspline_basis((0, 1), 5, zero_start=1),
            lambda: stglm.template_basis([0, 0, 1], [1, 2, 3]),
            lambda: stglm.template_basis([0, 1], [1, 2, 3]),
            lambda: stglm.template_basis([0, 1], [1, np.nan]),
            lambda: stglm.evaluate_basis("fir", [0]),
        ]
        for i, make in enumerate(bad):
            with self.subTest(i), self.assertRaises(stglm.StglmInputError):
                make()


class TrialRegressorTests(unittest.TestCase):
    def test_runs_are_separate_and_order_does_not_matter(self) -> None:
        basis = stglm.fir_basis((0, 5), 1)
        c = stglm.trial_regressors(
            [2, 8], [*range(10), *range(10)], basis, onset_runs=[7, 3], frame_runs=[3] * 10 + [7] * 10
        )
        self.assertEqual(c.shape, (2, 5, 20))
        self.assertFalse(c[0, :, :10].any())
        self.assertFalse(c[1, :, 10:].any())
        self.assertEqual(c[0].sum(), 5)
        self.assertEqual(c[1].sum(), 2)  # cut short by the end of the run

    def test_timing_mistakes_are_reported(self) -> None:
        basis = stglm.fir_basis((0, 4), 1)
        frames = np.arange(100.0)
        cases = {
            "same clock": lambda: stglm.trial_regressors([5, 20000], frames, basis),
            "increase within each run": lambda: stglm.trial_regressors([5], np.tile(frames, 2), basis),
            "or neither": lambda: stglm.trial_regressors([5], frames, basis, onset_runs=[1]),
            "not in frame_runs": lambda: stglm.trial_regressors(
                [5], frames, basis, onset_runs=[2], frame_runs=np.ones(100, dtype=int)
            ),
            "bin_width": lambda: stglm.trial_regressors([5, 10], frames, stglm.fir_basis((0, 4), 0.5)),
        }
        for message, call in cases.items():
            with self.subTest(message), self.assertRaisesRegex(stglm.StglmInputError, message):
                call()


class WorkflowTests(unittest.TestCase):
    """One design step feeds both fits, and the curve comes back out."""

    def test_condition_curves_then_trial_amplitudes(self) -> None:
        onsets, onset_runs, frame_times, frame_runs, labels, x = two_run_design()
        runs = {"onset_runs": onset_runs, "frame_runs": frame_runs}
        lags = np.arange(0, 12.01, 0.1)
        truth = stglm.template_basis(np.linspace(0, 12, 2401), true_hrf(np.linspace(0, 12, 2401)))
        amplitudes = np.where(labels == 0, 1.0, 2.5)
        c_true = stglm.trial_regressors(onsets, frame_times, truth, **runs)[:, 0]
        y = np.column_stack([10 + amplitudes @ c_true, 20 - amplitudes @ c_true])

        basis = stglm.bspline_basis((0, 12), 12, zero_start=True)
        c = stglm.trial_regressors(onsets, frame_times, basis, **runs)
        blocks = stglm.sum_condition_blocks(c, labels)
        fit = stglm.fit_condition_glm(x, blocks.S, y)
        curves = stglm.hrf_curve(basis, fit.betas, lags)
        self.assertEqual(curves.shape, (2, lags.size, 2))
        expected = true_hrf(lags)
        np.testing.assert_allclose(curves[0], np.outer(expected, [1.0, 2.5]), atol=2e-3)
        np.testing.assert_allclose(curves[1], np.outer(expected, [-1.0, -2.5]), atol=2e-3)

        # The estimated curve becomes the regressor for single-trial fitting.
        template = stglm.template_basis(lags, curves[0, :, 0])
        c1 = stglm.trial_regressors(onsets, frame_times, template, **runs)
        trials = stglm.fit(x, c1, labels.astype(np.int32), y)
        self.assertEqual(trials.betas.shape, (2, 1, 68))
        np.testing.assert_allclose(trials.betas[0, 0], amplitudes, atol=2e-2)

        # Single-trial betas of the full basis convert the same way.
        full = stglm.fit(x, c, labels.astype(np.int32), y)
        self.assertEqual(stglm.hrf_curve(basis, full.betas, lags).shape, (2, lags.size, 68))

    def test_fir_curve_is_its_betas(self) -> None:
        basis = stglm.fir_basis((0, 3), 1)
        betas = np.arange(12.0).reshape(2, 3, 2)
        np.testing.assert_array_equal(stglm.hrf_curve(basis, betas, [0.5, 1.5, 2.5]), betas)
        with self.assertRaisesRegex(stglm.StglmInputError, "3 basis functions"):
            stglm.hrf_curve(basis, np.zeros((2, 4, 2)), [0.5])


if __name__ == "__main__":
    unittest.main()
