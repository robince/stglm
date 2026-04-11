from __future__ import annotations

import unittest

import numpy as np

import stglm

from ._fixtures import small_fixture


class SmokeTests(unittest.TestCase):
    def test_nonfinite_input_is_rejected_in_python(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        x = x.copy(order="F")
        x[0, 0] = np.nan

        with self.assertRaisesRegex(stglm.StglmInputError, "X must contain only finite values"):
            stglm.fit(x, c, labels, y)

    def test_invalid_label_dtype_is_rejected(self) -> None:
        x, c, _, y = small_fixture(basis=1)
        labels = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64)

        with self.assertRaisesRegex(stglm.StglmInputError, "labels must use an integer dtype"):
            stglm.fit(x, c, labels, y)

    def test_negative_labels_are_rejected(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        labels = labels.copy()
        labels[1] = -1

        with self.assertRaisesRegex(stglm.StglmInputError, "labels must be non-negative"):
            stglm.fit(x, c, labels, y)

    def test_check_finite_false_defers_to_solver(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        y = y.copy(order="F")
        y[0, 0] = np.inf

        with self.assertRaises(stglm.StglmSolverError):
            stglm.fit(x, c, labels, y, check_finite=False)

    def test_prepared_batch_rejects_negative_labelings(self) -> None:
        x, c, _, y = small_fixture(basis=1)
        prepared = stglm.prepare_permutation_fit(x, c, y)
        labelings = np.array([[0, 1, 0, 1], [0, -1, 0, 1]], dtype=np.int64)

        with self.assertRaisesRegex(stglm.StglmInputError, "labelings must be non-negative"):
            prepared.fit_many(labelings)


if __name__ == "__main__":
    unittest.main()
