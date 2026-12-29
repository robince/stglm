from __future__ import annotations

import unittest

import numpy as np

import stglm
from stglm import _native

from ._fixtures import ArrayF64, ArrayI32, small_fixture


def _random_fixture() -> tuple[ArrayF64, ArrayF64, ArrayI32, ArrayF64]:
    rng = np.random.default_rng(0)
    x = np.ones((50, 1), dtype=np.float64, order="F")
    c = rng.normal(size=(6, 50))
    labels = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
    y = np.asfortranarray(rng.normal(size=(50, 3)))
    return x, c, labels, y


def _fit(x: ArrayF64, c: ArrayF64, labels: ArrayI32, y: ArrayF64, *, copy: str) -> ArrayF64:
    return stglm.fit(x, c, labels, y, copy=copy).betas


def _prepared_fit(
    x: ArrayF64, c: ArrayF64, labels: ArrayI32, y: ArrayF64, *, copy: str
) -> ArrayF64:
    return stglm.prepare_permutation_fit(x, c, y, copy=copy).fit(labels).betas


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

    def test_inserted_basis_axis_matches_copy_and_2d(self) -> None:
        x, c, labels, y = _random_fixture()
        view = c[:, np.newaxis]
        # The inserted axis has stride 0, which NumPy ignores because its length is 1.
        self.assertTrue(view.flags.c_contiguous)
        self.assertEqual(view.strides[1], 0)

        for copy in ("if_needed", "never"):
            for name, estimate in (("fit", _fit), ("prepared", _prepared_fit)):
                with self.subTest(copy=copy, api=name):
                    betas = estimate(x, view, labels, y, copy=copy)
                    self.assertTrue(np.isfinite(betas).all())
                    np.testing.assert_array_equal(
                        betas, estimate(x, view.copy(), labels, y, copy=copy)
                    )
                    np.testing.assert_array_equal(
                        betas, estimate(x, c, labels, y, copy=copy)
                    )

    def test_inserted_trial_axis_matches_copy(self) -> None:
        x, c, _, y = _random_fixture()
        label = np.zeros(1, dtype=np.int32)
        scalar = c[0][np.newaxis]
        multibasis = c[:2][np.newaxis]

        for copy in ("if_needed", "never"):
            for view in (scalar, multibasis):
                with self.subTest(copy=copy, shape=view.shape):
                    self.assertTrue(view.flags.c_contiguous)
                    self.assertEqual(view.strides[0], 0)
                    actual = stglm.prepare_permutation_fit(x, view, y, copy=copy).fit(label)
                    expected = stglm.prepare_permutation_fit(
                        x, view.copy(), y, copy=copy
                    ).fit(label)
                    # A lone trial cannot be separated from its condition, so its
                    # betas are NaN. assert_array_equal treats NaNs as equal.
                    np.testing.assert_array_equal(actual.betas, expected.betas)
                    self.assertEqual(actual.dims, expected.dims)
                    self.assertEqual(
                        actual.diagnostics.invalid_trial_count,
                        expected.diagnostics.invalid_trial_count,
                    )

    def test_single_label_from_strided_view_is_accepted(self) -> None:
        x, c, _, y = _random_fixture()
        labels = np.array([0, 9], dtype=np.int32)[::2]
        self.assertTrue(labels.flags.c_contiguous)
        self.assertNotEqual(labels.strides[0], labels.itemsize)

        for copy in ("if_needed", "never"):
            with self.subTest(copy=copy):
                actual = stglm.fit(x, c[:1], labels, y, copy=copy)
                expected = stglm.fit(x, c[:1], labels.copy(), y, copy=copy)
                np.testing.assert_array_equal(actual.betas, expected.betas)
                self.assertEqual(actual.dims, expected.dims)

        actual = stglm.prepare_permutation_fit(x, c[:1], y).fit(labels)
        np.testing.assert_array_equal(actual.betas, expected.betas)

    def test_single_time_point_reports_problem_size_not_layout(self) -> None:
        x = np.ones((1, 1))
        c = np.ones((2, 1))
        labels = np.zeros(2, dtype=np.int32)
        y = np.arange(3.0)[np.newaxis]
        self.assertTrue(y.flags.f_contiguous)

        with self.assertRaisesRegex(stglm.StglmInputError, "expected T >="):
            stglm.fit(x, c, labels, y)

    def test_copy_never_rejects_non_contiguous_c(self) -> None:
        x, c, labels, y = _random_fixture()
        t = x.shape[0]
        wide = np.repeat(c, 2, axis=1)
        cube = np.ones((t, 2, labels.shape[0]))
        cases = {
            "strided time axis": wide[:, ::2],
            "strided time axis with inserted axis": wide[:, np.newaxis, ::2],
            "strided trial axis": np.repeat(c, 2, axis=0)[::2],
            "single trial, strided time axis": wide[:1, ::2],
            "transposed 3-D": cube.T,
            "transposed 3-D, one basis": cube[:, :1].T,
            "broadcast trial axis": np.broadcast_to(c[0], c.shape),
        }

        for name, view in cases.items():
            case_labels = labels[: view.shape[0]]
            self.assertEqual(view.shape[-1], t)
            with self.subTest(case=name, layer="wrapper"):
                with self.assertRaisesRegex(stglm.StglmInputError, "C must be C-contiguous"):
                    stglm.fit(x, view, case_labels, y, copy="never")
                with self.assertRaisesRegex(stglm.StglmInputError, "C must be C-contiguous"):
                    stglm.prepare_permutation_fit(x, view, y, copy="never")
            # The wrapper has its own check, so call the extension directly as well.
            with self.subTest(case=name, layer="extension"):
                with self.assertRaisesRegex(stglm.StglmInputError, "before entering Rust"):
                    _native.fit_normalized(
                        x, view, case_labels, y, rank_tol=1e-10, voxel_chunk_size=256
                    )
                with self.assertRaisesRegex(stglm.StglmInputError, "before entering Rust"):
                    _native.prepare_permutation_fit_normalized(
                        x, view, y, rank_tol=1e-10, voxel_chunk_size=256
                    )

    def test_extension_rejects_non_contiguous_matrices_and_labels(self) -> None:
        x, c, labels, y = _random_fixture()
        options = {"rank_tol": 1e-10, "voxel_chunk_size": 256}
        strided_x = np.ones((2 * x.shape[0], 1), order="F")[::2]
        strided_labels = np.repeat(labels, 2)[::2]

        with self.assertRaisesRegex(stglm.StglmInputError, "X must be Fortran-contiguous"):
            _native.fit_normalized(strided_x, c, labels, y, **options)
        with self.assertRaisesRegex(stglm.StglmInputError, "Y must be Fortran-contiguous"):
            _native.fit_normalized(x, c, labels, np.ascontiguousarray(y), **options)
        with self.assertRaisesRegex(stglm.StglmInputError, "labels must be contiguous"):
            _native.fit_normalized(x, c, strided_labels, y, **options)

    def test_extension_rejects_empty_arrays(self) -> None:
        # NumPy flags every empty array as contiguous, so these need their own check.
        x, c, labels, y = _random_fixture()
        options = {"rank_tol": 1e-10, "voxel_chunk_size": 256}

        with self.assertRaisesRegex(stglm.StglmInputError, "X must not be empty"):
            _native.fit_normalized(x[:, :0], c, labels, y, **options)
        with self.assertRaisesRegex(stglm.StglmInputError, "C must not be empty"):
            _native.fit_normalized(x, c[:, np.newaxis][:, :0], labels, y, **options)
        with self.assertRaisesRegex(stglm.StglmInputError, "labels must not be empty"):
            _native.fit_normalized(x, c, labels[:0], y, **options)

    def test_output_layout_is_v_b_n(self) -> None:
        x, c, labels, y = small_fixture(basis=2)

        result = stglm.fit(x, c, labels, y)

        self.assertEqual(result.betas.shape, (2, 2, 4))
        self.assertTrue(result.betas.flags.c_contiguous)


if __name__ == "__main__":
    unittest.main()
