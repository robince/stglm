from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

import stglm
from stglm import (
    FitDiagnostics,
    FitResult,
    PermutationBatchResult,
    PermutationFitDiagnostics,
    PermutationNpyResult,
    ProblemDims,
)

from ._fixtures import direct_trialwise_ols, small_fixture


class ApiTests(unittest.TestCase):
    def test_import_exposes_public_api(self) -> None:
        self.assertTrue(callable(stglm.fit))
        self.assertTrue(callable(stglm.prepare_permutation_fit))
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

    def test_prepared_fit_matches_one_shot_api(self) -> None:
        x, c, labels, y = small_fixture(basis=2)

        prepared = stglm.prepare_permutation_fit(x, c, y)
        observed = prepared.fit(labels)
        direct = stglm.fit(x, c, labels, y)

        self.assertIsInstance(observed, FitResult)
        np.testing.assert_allclose(observed.betas, direct.betas)
        self.assertEqual(observed.diagnostics, direct.diagnostics)
        self.assertEqual(observed.dims, direct.dims)

    def test_prepared_batch_returns_stacked_betas_and_permutation_diagnostics(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        prepared = stglm.prepare_permutation_fit(x, c, y)
        labelings = np.array(
            [
                labels,
                np.array([1, 0, 1, 0], dtype=np.int32),
                np.array([0, 0, 1, 1], dtype=np.int32),
            ],
            dtype=np.int32,
        )

        batch = prepared.fit_many(labelings)

        self.assertIsInstance(batch, PermutationBatchResult)
        self.assertEqual(batch.betas.shape, (3, 2, 2, 4))
        self.assertEqual(len(batch.diagnostics), 3)
        self.assertIsInstance(batch.diagnostics[0], PermutationFitDiagnostics)
        self.assertEqual(batch.diagnostics[0].status, 0)
        np.testing.assert_allclose(batch.betas[0], direct_trialwise_ols(x, c, labels, y))

    def test_prepared_batch_keeps_going_after_relabel_local_failure(self) -> None:
        x = np.ones((6, 1), dtype=np.float64, order="F")
        c = np.zeros((4, 2, 6), dtype=np.float64, order="C")
        # This handcrafted C tensor is chosen so ordinary two-class relabelings
        # succeed, but the all-distinct labeling [0, 1, 2, 3] becomes locally
        # rank-deficient in the relabeled setup. That permutation should report
        # an error while the surrounding permutations still produce valid output.
        c[0, 0, :] = [1.0, 0.1, 0.0, 0.0, 0.0, 0.0]
        c[0, 1, :] = [0.0, 1.0, 0.2, 0.0, 0.0, 0.0]
        c[1, 0, :] = [0.0, 0.0, 1.0, 0.1, 0.0, 0.0]
        c[1, 1, :] = [0.0, 0.0, 0.0, 1.0, 0.2, 0.0]
        c[2, 0, :] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.1]
        c[2, 1, :] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        c[3, 0, :] = [0.5, 0.0, 0.1, 0.0, 0.0, 0.0]
        c[3, 1, :] = [0.0, 0.5, 0.0, 0.1, 0.0, 0.0]
        y = np.asfortranarray(np.arange(6, dtype=np.float64).reshape(6, 1) + 0.25)

        prepared = stglm.prepare_permutation_fit(x, c, y)
        batch = prepared.fit_many(
            np.array(
                [
                    [0, 1, 0, 1],
                    [0, 1, 2, 3],
                    [1, 0, 1, 0],
                ],
                dtype=np.int32,
            )
        )

        self.assertIsNone(batch.diagnostics[0].error)
        self.assertIsNotNone(batch.diagnostics[1].error)
        self.assertIsNone(batch.diagnostics[2].error)
        self.assertEqual(batch.diagnostics[0].status, 0)
        self.assertNotEqual(batch.diagnostics[1].status, 0)
        self.assertEqual(batch.diagnostics[2].status, 0)
        self.assertTrue(np.isnan(batch.betas[1]).all())

    def test_prepared_batch_allows_zero_permutations(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        prepared = stglm.prepare_permutation_fit(x, c, y)

        empty = np.empty((0, labels.shape[0]), dtype=np.int32)
        batch = prepared.fit_many(empty)

        self.assertIsInstance(batch, PermutationBatchResult)
        self.assertEqual(batch.betas.shape, (0, 2, 2, 4))
        self.assertEqual(len(batch.diagnostics), 0)

    def test_prepared_batch_can_write_npy_output_and_open_it_by_mmap(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        prepared = stglm.prepare_permutation_fit(x, c, y)
        labelings = np.array(
            [
                labels,
                np.array([1, 0, 1, 0], dtype=np.int32),
                np.array([0, 0, 1, 1], dtype=np.int32),
            ],
            dtype=np.int32,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "null_betas.npy"
            result = prepared.fit_many(labelings, output="npy", path=path)

            self.assertIsInstance(result, PermutationNpyResult)
            self.assertEqual(result.shape, (3, 2, 2, 4))
            self.assertEqual(result.dtype, "float64")
            self.assertFalse(result.fortran_order)

            batch = prepared.fit_many(labelings)
            mapped = stglm.open_permutation_npy(result.path, mmap_mode="r")
            diagnostics = stglm.load_permutation_diagnostics(result.diagnostics_path)

            self.assertEqual(mapped.shape, result.shape)
            self.assertIsInstance(mapped, np.memmap)
            np.testing.assert_allclose(np.asarray(mapped), batch.betas)
            self.assertEqual([diag.status for diag in diagnostics], [0, 0, 0])
            np.testing.assert_allclose(np.asarray(mapped).mean(axis=0), batch.betas.mean(axis=0))

    def test_prepared_batch_accepts_bytes_output_path(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        prepared = stglm.prepare_permutation_fit(x, c, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "null_betas.npy"
            result = prepared.fit_many(
                np.array([labels], dtype=np.int32),
                output="npy",
                path=os.fsencode(path),
            )

            self.assertIsInstance(result, PermutationNpyResult)
            self.assertEqual(result.path, str(path))

    def test_prepared_batch_options_preserve_parallel_equality(self) -> None:
        x, c, labels, y = small_fixture(basis=2)
        prepared = stglm.prepare_permutation_fit(x, c, y)
        labelings = np.array(
            [
                labels,
                np.array([1, 0, 1, 0], dtype=np.int32),
                np.array([0, 0, 1, 1], dtype=np.int32),
                np.array([0, 1, 1, 0], dtype=np.int32),
            ],
            dtype=np.int32,
        )

        serial = prepared.fit_many(labelings, num_threads=1, block_size=2)
        parallel = prepared.fit_many(labelings, num_threads=2, block_size=2)

        np.testing.assert_allclose(serial.betas, parallel.betas)
        self.assertEqual(serial.diagnostics, parallel.diagnostics)

    def test_prepared_batch_rejects_invalid_threading_options(self) -> None:
        x, c, labels, y = small_fixture(basis=1)
        prepared = stglm.prepare_permutation_fit(x, c, y)
        labelings = np.array([labels], dtype=np.int32)

        with self.assertRaisesRegex(stglm.StglmInputError, "num_threads must be a positive integer"):
            prepared.fit_many(labelings, num_threads=0)

        with self.assertRaisesRegex(stglm.StglmInputError, "block_size must be a positive integer"):
            prepared.fit_many(labelings, block_size=0)

        with self.assertRaisesRegex(stglm.StglmInputError, "num_threads must be an integer or None"):
            prepared.fit_many(labelings, num_threads=np.bool_(True))

    def test_open_permutation_npy_rejects_fortran_order_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "fortran.npy"
            array = np.asfortranarray(np.arange(24, dtype=np.float64).reshape(2, 3, 2, 2))
            np.save(path, array)

            with self.assertRaisesRegex(
                stglm.StglmInputError,
                "C-contiguous float64 .npy array",
            ):
                stglm.open_permutation_npy(path)


if __name__ == "__main__":
    unittest.main()
