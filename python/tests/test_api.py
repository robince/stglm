from __future__ import annotations

import unittest

import numpy as np

import stglm
from stglm import FitDiagnostics, FitResult, ProblemDims

from ._fixtures import direct_trialwise_ols, small_fixture


class ApiTests(unittest.TestCase):
    def test_import_exposes_public_api(self) -> None:
        self.assertTrue(callable(stglm.fit))
        self.assertTrue(issubclass(stglm.StglmInputError, stglm.StglmError))
        self.assertTrue(issubclass(stglm.StglmSolverError, stglm.StglmError))

    def test_scalar_fit_returns_result_object(self) -> None:
        x, c, labels, y = small_fixture(basis=1)

        result = stglm.fit(x, c, labels, y)

        self.assertIsInstance(result, FitResult)
        self.assertIsInstance(result.diagnostics, FitDiagnostics)
        self.assertIsInstance(result.dims, ProblemDims)
        self.assertEqual(result.betas.shape, (2, 1, 4))
        np.testing.assert_allclose(result.betas, direct_trialwise_ols(x, c, labels, y))

    def test_multibasis_fit_matches_numpy_reference(self) -> None:
        x, c, labels, y = small_fixture(basis=2)

        result = stglm.fit(x, c, labels, y)

        self.assertEqual(result.betas.shape, (2, 2, 4))
        np.testing.assert_allclose(result.betas, direct_trialwise_ols(x, c, labels, y))

    def test_label_gaps_are_preserved_in_dims(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        labels = np.array([0, 2, 0, 2], dtype=np.int32)

        result = stglm.fit(x, c, labels, y)

        self.assertEqual(result.dims.k, 3)
        np.testing.assert_allclose(result.betas, direct_trialwise_ols(x, c, labels, y))

    def test_diagnostics_fields_are_exposed(self) -> None:
        x, c, labels, y = small_fixture(basis=1)

        result = stglm.fit(x, c, labels, y)

        self.assertIsInstance(result.diagnostics.invalid_trial_count, int)
        self.assertIsInstance(result.diagnostics.rank, int)
        self.assertIsInstance(result.diagnostics.rcond_estimate, float)
        self.assertGreater(result.diagnostics.rank, 0)


if __name__ == "__main__":
    unittest.main()
