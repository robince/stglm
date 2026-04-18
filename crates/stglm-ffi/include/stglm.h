#ifndef STGLM_H
#define STGLM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STGLM_STATUS_OK 0
#define STGLM_STATUS_SHAPE_MISMATCH 1
#define STGLM_STATUS_INVALID_LABEL 2
#define STGLM_STATUS_NONFINITE_INPUT 3
#define STGLM_STATUS_INVALID_OPTION 4
#define STGLM_STATUS_INVALID_INPUT 5
#define STGLM_STATUS_INTERNAL_ERROR 100

typedef struct {
    size_t t;
    size_t p;
    size_t n;
    size_t b;
    size_t k;
    size_t v;
} StglmDims;

typedef struct {
    double rank_tol;
    size_t voxel_chunk_size;
    uint8_t use_reduced_apply;
    uint8_t reserved[7];
} StglmOptions;

typedef struct {
    uint64_t invalid_trial_count;
    uint64_t rank;
    double rcond_estimate;
} StglmDiag;

typedef struct {
    uint64_t invalid_trial_count;
    uint64_t rank;
    double rcond_estimate;
    uint64_t class_count;
    int32_t status;
} StglmPermDiag;

typedef struct {
    size_t num_threads;
    size_t block_size;
    uint8_t has_num_threads;
    uint8_t has_block_size;
    uint8_t reserved[6];
} StglmPermBatchOptions;

typedef struct stglm_perm_handle stglm_perm_handle;

int32_t stglm_fit_class_lss(
    const double* x,
    const double* c,
    const int32_t* labels,
    const double* y,
    StglmDims dims,
    StglmOptions opts,
    double* out_betas,
    StglmDiag* out_diag
);

int32_t stglm_perm_prepare(
    const double* x,
    const double* c,
    const double* y,
    StglmDims dims,
    StglmOptions opts,
    stglm_perm_handle** out_handle
);

int32_t stglm_perm_fit(
    const stglm_perm_handle* handle,
    const int32_t* labels,
    double* out_betas,
    StglmDiag* out_diag
);

int32_t stglm_perm_fit_many(
    const stglm_perm_handle* handle,
    const int32_t* labelings,
    size_t permutation_count,
    double* out_betas,
    StglmPermDiag* out_diags
);

int32_t stglm_perm_fit_many_with_options(
    const stglm_perm_handle* handle,
    const int32_t* labelings,
    size_t permutation_count,
    double* out_betas,
    StglmPermDiag* out_diags,
    const StglmPermBatchOptions* batch_opts
);

int32_t stglm_perm_fit_many_to_npy(
    const stglm_perm_handle* handle,
    const int32_t* labelings,
    size_t permutation_count,
    const char* output_path
);

int32_t stglm_perm_fit_many_to_npy_with_options(
    const stglm_perm_handle* handle,
    const int32_t* labelings,
    size_t permutation_count,
    const char* output_path,
    const StglmPermBatchOptions* batch_opts
);

void stglm_perm_free(stglm_perm_handle* handle);

/* Canonical C ABI layout:
 *   X: T x p, column-major
 *   C: flatten one T-length column per (trial, basis) block
 *      column index = trial * B + basis
 *   labels: N int32 entries
 *   Y: T x V, column-major
 *   out_betas: N x B x V, flattened with trial as the fastest index
 *   out_diag: optional; may be NULL
 *
 * Canonical C input layout for C:
 * flatten one T-length column per (trial, basis) block
 * column index = trial * B + basis
 *
 * Prepared permutation API:
 *   stglm_perm_prepare captures fixed X/C/Y state by borrowing the caller's
 *   buffers. dims.k is ignored.
 *   The caller must keep X/C/Y allocated, readable, and unchanged until
 *   stglm_perm_free(handle) is called.
 *   stglm_perm_fit expects N labels from the prepared problem.
 *   stglm_perm_fit_many expects labelings in row-major (permutation, trial)
 *   order and writes one StglmPermDiag per permutation when out_diags != NULL.
 *   stglm_perm_fit_many_to_npy writes the same batch layout to a C-order
 *   float64 .npy file with shape (M, V, B, N) and a sidecar diagnostics file
 *   named "<stem>.status.npy" when output_path ends with ".npy" (for example,
 *   "null_betas.status.npy"), with shape (M, 5).
 */

#ifdef __cplusplus
}
#endif

#endif
