from __future__ import annotations

import argparse

import numpy as np

import stglm


def simulated_data(
    *,
    timepoints: int = 48,
    trial_count: int = 6,
    basis_count: int = 2,
    voxel_count: int = 4,
    class_count: int | None = None,
    noise_std: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if class_count is None:
        class_count = min(2, trial_count)
    class_count = min(class_count, trial_count)
    required_timepoints = trial_count * basis_count + 2
    if timepoints < required_timepoints:
        raise ValueError(
            f"timepoints={timepoints} is too small for trial_count={trial_count} and basis_count={basis_count}; "
            f"need at least {required_timepoints}"
        )
    if class_count < 1:
        raise ValueError("class_count must be at least 1")

    x = np.ones((timepoints, 1), dtype=np.float64, order="F")
    c = np.zeros((trial_count, basis_count, timepoints), dtype=np.float64, order="C")
    labels = np.zeros(trial_count, dtype=np.int32)
    true_betas = np.zeros((voxel_count, basis_count, trial_count), dtype=np.float64)

    for trial in range(trial_count):
        labels[trial] = np.int32(trial % class_count)
        trial_offset = trial * basis_count
        for basis in range(basis_count):
            row = trial_offset + basis
            c[trial, basis, row] = 1.0
            true_betas[:, basis, trial] = 0.25 * (trial + 1) + 0.1 * (basis + 1) + 0.05 * np.arange(1, voxel_count + 1)

    y = np.zeros((timepoints, voxel_count), dtype=np.float64, order="F")
    y += 0.2 * np.arange(1, voxel_count + 1, dtype=np.float64)
    for voxel in range(voxel_count):
        for trial in range(trial_count):
            for basis in range(basis_count):
                y[:, voxel] += c[trial, basis, :] * true_betas[voxel, basis, trial]

    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        y += rng.normal(scale=noise_std, size=y.shape)

    if basis_count == 1:
        c_public = c[:, 0, :].copy(order="C")
    else:
        c_public = c
    return x, c_public, labels, np.asfortranarray(y), true_betas


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a simulated Python-side stglm smoke fit.")
    parser.add_argument("--timepoints", type=int, default=48)
    parser.add_argument("--trial-count", type=int, default=6)
    parser.add_argument("--basis-count", type=int, default=2)
    parser.add_argument("--voxel-count", type=int, default=4)
    parser.add_argument("--class-count", type=int, default=None)
    parser.add_argument("--noise-std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    x, c, labels, y, true_betas = simulated_data(
        timepoints=args.timepoints,
        trial_count=args.trial_count,
        basis_count=args.basis_count,
        voxel_count=args.voxel_count,
        class_count=args.class_count,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    result = stglm.fit(x, c, labels, y)

    max_abs_err = float(np.max(np.abs(result.betas - true_betas)))
    print("stglm simulated smoke")
    print(f"X shape: {x.shape}")
    print(f"C shape: {c.shape}")
    print(f"labels shape: {labels.shape}")
    print(f"Y shape: {y.shape}")
    print(f"betas shape: {result.betas.shape}")
    print(f"diagnostics: invalid_trial_count={result.diagnostics.invalid_trial_count}, rank={result.diagnostics.rank}, rcond_estimate={result.diagnostics.rcond_estimate:.6g}")
    print(f"max_abs_error_vs_true_betas: {max_abs_err:.6g}")


if __name__ == "__main__":
    main()
