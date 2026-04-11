from __future__ import annotations

import unittest

import numpy as np

import stglm

from ._fixtures import small_fixture


class LayoutTests(unittest.TestCase):
    def test_non_contiguous_inputs_are_normalized_when_needed(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        x_pad = np.empty((x.shape[0], 2), dtype=np.float64, order="F")
        x_pad[:, 0] = x[:, 0]
        x_pad[:, 1] = -99.0
        x = x_pad[:, ::2]

        y_pad = np.empty((y.shape[0], y.shape[1] * 2), dtype=np.float64, order="F")
        y_pad[:, ::2] = y
        y_pad[:, 1::2] = -99.0
        y = y_pad[:, ::2]

        c_pad = np.empty((c.shape[0], c.shape[1], c.shape[2] * 2), dtype=np.float64, order="C")
        c_pad[:, :, ::2] = c
        c_pad[:, :, 1::2] = -99.0
        c = c_pad[:, :, ::2]

        labels_pad = np.empty(labels.shape[0] * 2, dtype=np.int32)
        labels_pad[::2] = labels
        labels_pad[1::2] = -99
        labels = labels_pad[::2]

        result = stglm.fit(x, c, labels, y, copy="if_needed")

        self.assertEqual(result.betas.shape, (2, 2, 4))

    def test_copy_never_accepts_pre_normalized_inputs(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        x = np.array(x, dtype=np.float64, order="F", copy=True)
        y = np.array(y, dtype=np.float64, order="F", copy=True)
        c = np.array(c, dtype=np.float64, order="C", copy=True)
        labels = np.array(labels, dtype=np.int32, order="C", copy=True)

        result = stglm.fit(x, c, labels, y, copy="never")

        self.assertEqual(result.betas.shape, (2, 2, 4))

    def test_copy_never_rejects_wrong_layout(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        x = np.array(
            np.column_stack([x[:, 0], 0.5 + np.arange(x.shape[0], dtype=np.float64)]),
            dtype=np.float64,
            order="C",
            copy=True,
        )

        with self.assertRaisesRegex(stglm.StglmInputError, "X must be Fortran-contiguous"):
            stglm.fit(x, c, labels, y, copy="never")

    def test_copy_never_rejects_wrong_c_layout(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        c = np.asfortranarray(c)

        with self.assertRaisesRegex(stglm.StglmInputError, "C must be C-contiguous"):
            stglm.fit(x, c, labels, y, copy="never")

    def test_output_layout_is_v_b_n(self) -> None:
        x, c, labels, y = small_fixture(basis=2)

        result = stglm.fit(x, c, labels, y)

        self.assertEqual(result.betas.shape, (2, 2, 4))
        self.assertTrue(result.betas.flags.c_contiguous)


if __name__ == "__main__":
    unittest.main()
