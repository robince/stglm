#ifndef STGLM_H
#define STGLM_H

#include <stddef.h>
#include <stdint.h>

#define STGLM_STATUS_OK 0
#define STGLM_STATUS_INVALID_INPUT 1
#define STGLM_STATUS_INTERNAL_ERROR 2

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
} StglmOptions;

typedef struct {
    uint64_t invalid_trial_count;
    uint64_t rank;
    double rcond_estimate;
} StglmDiag;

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

/* Canonical C input layout for C:
 * flatten one T-length column per (trial, basis) block
 * column index = trial * B + basis
 */

#endif
