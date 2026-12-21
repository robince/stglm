from __future__ import annotations

import unittest

import numpy as np

import stglm
from stglm import ConditionBlocks, ConditionGlmDiagnostics, ConditionGlmResult

from .condition_glm_reference import load_fixture, solve_reference


def fir_problem(t=240, b=4, k=3, v=5, noise=0.3, seed=0):
    """Intercept and drift nuisance terms, K conditions with B FIR lags each."""
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(t), np.linspace(-0.5, 0.5, t)])
    s = np.zeros((k, b, t))
    onset, condition = 3, 0
    while onset + b < t:
        for lag in range(b):
            s[condition, lag, onset + lag] += 1.0
        condition = (condition + 1) % k
        onset += b + 2 + int(rng.integers(0, 6))
    gamma = rng.normal(size=(x.shape[1], v))
    alpha = rng.normal(size=(k * b, v))
    a = np.column_stack([x, s.reshape(k * b, t).T])
    y = a @ np.vstack([gamma, alpha]) + noise * rng.normal(size=(t, v))
    return x, s, y


def reference_fit(x, s, y):
    k, b, t = s.shape
    a = np.column_stack([x, s.reshape(k * b, t).T])
    coeffs, *_ = np.linalg.lstsq(a, y, rcond=None)
    rss = ((y - a @ coeffs) ** 2).sum(axis=0)
    p = x.shape[1]
    gamma = coeffs[:p].T
    # Coefficient row p + k*B + b  ->  betas[v, b, k]
    betas = coeffs[p:].T.reshape(y.shape[1], k, b).transpose(0, 2, 1)
    return betas, gamma, rss


class ConditionGlmTests(unittest.TestCase):
    def test_matches_numpy_least_squares(self) -> None:
        x, s, y = fir_problem()
        result = stglm.fit_condition_glm(x, s, y)

        self.assertIsInstance(result, ConditionGlmResult)
        self.assertIsInstance(result.diagnostics, ConditionGlmDiagnostics)
        betas, gamma, rss = reference_fit(x, s, y)
        self.assertEqual(result.betas.shape, (5, 4, 3))
        self.assertEqual(result.gamma.shape, (5, 2))
        self.assertEqual(result.rss.shape, (5,))
        np.testing.assert_allclose(result.betas, betas, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.gamma, gamma, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result.rss, rss, rtol=1e-8)

        diag = result.diagnostics
        self.assertEqual((diag.rank, diag.column_count), (14, 14))
        self.assertEqual((diag.row_count, diag.rows_minus_rank), (240, 226))
        a = np.column_stack([x, s.reshape(12, 240).T])
        self.assertAlmostEqual(diag.rcond * np.linalg.cond(a / np.linalg.norm(a, axis=0)), 1.0, places=8)
        self.assertEqual(
            (result.dims.t, result.dims.p, result.dims.b, result.dims.k, result.dims.v),
            (240, 2, 4, 3, 5),
        )

    def test_noiseless_recovery(self) -> None:
        x, s, y = fir_problem(noise=0.0, seed=3)
        result = stglm.fit_condition_glm(x, s, y)
        betas, gamma, _ = reference_fit(x, s, y)
        np.testing.assert_allclose(result.betas, betas, atol=1e-8, rtol=0)
        self.assertTrue(np.all(result.rss < 1e-18))

    def test_pooled_and_scalar_condition_shapes(self) -> None:
        x, s, y = fir_problem(k=1, b=6, seed=1)
        pooled = stglm.fit_condition_glm(x, s, y)
        self.assertEqual(pooled.betas.shape, (5, 6, 1))
        np.testing.assert_allclose(pooled.betas, reference_fit(x, s, y)[0], atol=1e-8)

        x, s, y = fir_problem(k=3, b=1, seed=2)
        scalar = stglm.fit_condition_glm(x, s, y)
        self.assertEqual(scalar.betas.shape, (5, 1, 3))
        np.testing.assert_allclose(scalar.betas, reference_fit(x, s, y)[0], atol=1e-8)

    def test_requires_3d_condition_blocks(self) -> None:
        x, s, y = fir_problem(k=1, b=3)
        with self.assertRaisesRegex(stglm.StglmInputError, "3-D"):
            stglm.fit_condition_glm(x, s[0], y)

    def test_chunk_size_does_not_change_results(self) -> None:
        x, s, y = fir_problem(v=7, seed=4)
        base = stglm.fit_condition_glm(x, s, y, voxel_chunk_size=1000)
        for chunk in (1, 3):
            other = stglm.fit_condition_glm(x, s, y, voxel_chunk_size=chunk)
            np.testing.assert_allclose(other.betas, base.betas, atol=1e-12, rtol=0)
            np.testing.assert_allclose(other.rss, base.rss, rtol=1e-10)

    def test_column_units_do_not_affect_rank(self) -> None:
        x, s, y = fir_problem(seed=5)
        base = stglm.fit_condition_glm(x, s, y)
        x_scaled = x.copy()
        x_scaled[:, 1] *= 1e8
        scaled = stglm.fit_condition_glm(x_scaled, s * 1e-6, y)
        self.assertEqual(scaled.diagnostics.rank, base.diagnostics.rank)
        np.testing.assert_allclose(scaled.betas * 1e-6, base.betas, rtol=1e-7, atol=1e-9)

    def test_rank_deficient_design_names_every_column_involved(self) -> None:
        x, s, y = fir_problem(k=2, b=2, seed=6)
        s[1, 0] = 2.0 * x[:, 0] - s[0, 1]
        with self.assertRaisesRegex(
            stglm.StglmInputError,
            r"rank 5 for 6 columns.*dependent: X column 0, S condition 0 basis 1, S condition 1 basis 0\.",
        ):
            stglm.fit_condition_glm(x, s, y)

    def test_all_zero_condition_is_named(self) -> None:
        x, s, y = fir_problem(k=2, b=2, seed=6)
        s[1, 1] = 0.0
        with self.assertRaisesRegex(stglm.StglmInputError, "all-zero columns: S condition 1 basis 1"):
            stglm.fit_condition_glm(x, s, y)

    def test_too_few_time_points(self) -> None:
        x, s, y = fir_problem(k=3, b=4)
        with self.assertRaisesRegex(stglm.StglmInputError, "at least"):
            stglm.fit_condition_glm(x[:13], s[:, :, :13], y[:13])

    def test_unchecked_non_finite_voxel_does_not_affect_others(self) -> None:
        x, s, y = fir_problem()
        clean = stglm.fit_condition_glm(x, s, y)
        y[3, 1] = np.nan
        result = stglm.fit_condition_glm(x, s, y, check_finite=False)
        self.assertTrue(np.isnan(result.betas[1]).all())
        others = [0, 2, 3, 4]
        np.testing.assert_allclose(result.betas[others], clean.betas[others], atol=1e-10)
        np.testing.assert_allclose(result.rss[others], clean.rss[others], rtol=1e-10)

    def test_rejects_non_finite_and_mismatched_time_axis(self) -> None:
        x, s, y = fir_problem()
        bad = y.copy()
        bad[0, 0] = np.nan
        with self.assertRaisesRegex(stglm.StglmInputError, "finite"):
            stglm.fit_condition_glm(x, s, bad)
        with self.assertRaisesRegex(stglm.StglmInputError, "time axis"):
            stglm.fit_condition_glm(x, s[:, :, :-1], y)


class SharedReferenceTests(unittest.TestCase):
    """Hold this version, the MATLAB version and the trial fit to one answer.

    `testMatchesSharedReference` and `testSingleTrialBetasAreConditionPlusCorrection`
    in matlab/tests/test_stglm_fit_condition_glm.m check the same fixture to the
    same tolerance. Change both together.
    """

    def setUp(self) -> None:
        self.inputs, self.expected = load_fixture()
        self.blocks = stglm.sum_condition_blocks(self.inputs["C"], self.inputs["labels"])
        self.result = stglm.fit_condition_glm(self.inputs["X"], self.blocks.S, self.inputs["Y"])

    def test_matches_shared_reference(self) -> None:
        want = self.expected
        np.testing.assert_array_equal(self.blocks.condition_ids, want["condition_ids"])
        np.testing.assert_allclose(self.result.betas, want["betas"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(self.result.gamma, want["gamma"], atol=1e-8, rtol=0)
        np.testing.assert_allclose(self.result.rss, want["rss"], rtol=1e-8)
        np.testing.assert_allclose(self.result.diagnostics.rcond, want["rcond"], rtol=1e-8)

    def test_fixture_answers_match_its_inputs(self) -> None:
        fresh = solve_reference(
            self.inputs["X"], self.inputs["C"], self.inputs["labels"], self.inputs["Y"]
        )
        for name, want in fresh.items():
            np.testing.assert_allclose(self.expected[name], want, atol=1e-8, rtol=1e-8, err_msg=name)

    def test_single_trial_betas_are_condition_plus_correction(self) -> None:
        x, c, y = self.inputs["X"], self.inputs["C"], self.inputs["Y"]
        n, b, t = c.shape
        k = self.blocks.S.shape[0]
        classes = np.searchsorted(self.blocks.condition_ids, self.inputs["labels"]).astype(np.int32)
        a = np.column_stack([x, self.blocks.S.reshape(k * b, t).T])
        a_pinv = np.linalg.pinv(a)
        rebuilt = np.empty((y.shape[1], b, n))
        for i, g in enumerate(classes):
            ci = c[i].T
            vi = ci - a @ (a_pinv @ ci)
            start = x.shape[1] + g * b
            m = a_pinv[start : start + b] @ ci
            correction = (np.eye(b) - m) @ np.linalg.inv(ci.T @ vi) @ (vi.T @ y)
            rebuilt[:, :, i] = self.result.betas[:, :, g] + correction.T

        np.testing.assert_allclose(rebuilt, self.expected["trial_betas"], atol=1e-8, rtol=0)
        single = stglm.fit(x, c, classes, y)
        np.testing.assert_allclose(single.betas, rebuilt, atol=1e-8, rtol=0)


class SumConditionBlocksTests(unittest.TestCase):
    def test_sums_by_label_and_omits_absent_labels(self) -> None:
        rng = np.random.default_rng(0)
        c = rng.normal(size=(6, 2, 30))
        labels = np.array([4, 0, 4, 9, 0, 4])

        blocks = stglm.sum_condition_blocks(c, labels)

        self.assertIsInstance(blocks, ConditionBlocks)
        np.testing.assert_array_equal(blocks.condition_ids, [0, 4, 9])
        self.assertEqual(blocks.S.shape, (3, 2, 30))
        np.testing.assert_allclose(blocks.S[0], c[1] + c[4])
        np.testing.assert_allclose(blocks.S[1], c[0] + c[2] + c[5])
        np.testing.assert_allclose(blocks.S[2], c[3])

    def test_condition_ids_keep_the_label_dtype_and_value(self) -> None:
        c = np.arange(12, dtype=float).reshape(3, 4)
        big = 2**63  # does not fit in int64
        blocks = stglm.sum_condition_blocks(c, np.array([big, 0, big], dtype=np.uint64))
        self.assertEqual(blocks.condition_ids.dtype, np.uint64)
        self.assertEqual(blocks.condition_ids.tolist(), [0, big])
        np.testing.assert_allclose(blocks.S[1, 0], c[0] + c[2])

    def test_accepts_scalar_trial_blocks(self) -> None:
        c = np.arange(12, dtype=float).reshape(3, 4)
        blocks = stglm.sum_condition_blocks(c, [1, 1, 2])
        self.assertEqual(blocks.S.shape, (2, 1, 4))
        np.testing.assert_allclose(blocks.S[0, 0], c[0] + c[1])

    def test_feeds_condition_fit_like_the_lss_base_model(self) -> None:
        x, s, y = fir_problem(k=2, b=3, seed=8)
        # Split each condition block into two "trials" and recombine.
        c = np.concatenate([s * 0.25, s * 0.75])
        labels = np.array([0, 1, 0, 1])
        blocks = stglm.sum_condition_blocks(c, labels)
        np.testing.assert_allclose(blocks.S, s)
        result = stglm.fit_condition_glm(x, blocks.S, y)
        np.testing.assert_allclose(result.betas, reference_fit(x, s, y)[0], atol=1e-8)

    def test_rejects_length_mismatch(self) -> None:
        with self.assertRaisesRegex(stglm.StglmInputError, "trial axis"):
            stglm.sum_condition_blocks(np.zeros((3, 2, 5)), [0, 1])


if __name__ == "__main__":
    unittest.main()
