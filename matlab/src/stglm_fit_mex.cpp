#include "mex.h"
#include "matrix.h"

extern "C" {
#include "stglm.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kDefaultRankTol = 1e-10;
constexpr std::size_t kDefaultVoxelChunkSize = 256;

void require(bool condition, const char* id, const char* message) {
    if (!condition) {
        mexErrMsgIdAndTxt(id, "%s", message);
    }
}

void require_real_double_matrix(const mxArray* value, const char* id, const char* name) {
    if (!mxIsDouble(value) || mxIsComplex(value) || mxIsSparse(value)) {
        mexErrMsgIdAndTxt(id, "%s must be a real full double array.", name);
    }
}

void require_int32_vector(const mxArray* value, const char* id, const char* name) {
    if (!mxIsInt32(value) || mxIsComplex(value) || mxIsSparse(value)) {
        mexErrMsgIdAndTxt(id, "%s must be a real int32 vector.", name);
    }

    const mwSize ndims = mxGetNumberOfDimensions(value);
    const mwSize* dims = mxGetDimensions(value);
    require(ndims == 2 && (dims[0] == 1 || dims[1] == 1), id, "labels must be a vector.");
}

double get_optional_scalar_field(const mxArray* opts, const char* name, double default_value) {
    mxArray* field = mxGetField(opts, 0, name);
    if (field == nullptr || mxIsEmpty(field)) {
        return default_value;
    }
    if (!mxIsDouble(field) || mxIsComplex(field) || mxGetNumberOfElements(field) != 1) {
        mexErrMsgIdAndTxt("stglm_fit:opts", "opts.%s must be a real scalar double.", name);
    }
    return mxGetScalar(field);
}

std::size_t parse_voxel_chunk_size(double value) {
    if (!mxIsFinite(value) || value <= 0.0 || value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        mexErrMsgIdAndTxt("stglm_fit:opts", "opts.voxel_chunk_size must be a positive finite scalar.");
    }
    const double integral = std::floor(value);
    if (integral != value) {
        mexErrMsgIdAndTxt("stglm_fit:opts", "opts.voxel_chunk_size must be an integer-valued scalar.");
    }
    return static_cast<std::size_t>(integral);
}

StglmOptions parse_options(const mxArray* opts_in) {
    require(mxIsStruct(opts_in) && mxGetNumberOfElements(opts_in) == 1, "stglm_fit:opts", "opts must be a scalar struct.");

    StglmOptions opts{};
    opts.rank_tol = get_optional_scalar_field(opts_in, "rank_tol", kDefaultRankTol);
    opts.voxel_chunk_size = parse_voxel_chunk_size(
        get_optional_scalar_field(opts_in, "voxel_chunk_size", static_cast<double>(kDefaultVoxelChunkSize))
    );
    opts.use_reduced_apply = static_cast<uint8_t>(get_optional_scalar_field(opts_in, "use_reduced_apply", 0.0) != 0.0);
    return opts;
}

void infer_c_dims(
    const mxArray* c_in,
    mwSize expected_rows,
    std::size_t label_count,
    std::size_t& out_b,
    std::size_t& out_n
) {
    const mwSize ndims = mxGetNumberOfDimensions(c_in);
    const mwSize* dims = mxGetDimensions(c_in);

    require(ndims == 2 || ndims == 3, "stglm_fit:cShape", "C must be a T x N matrix or T x B x N array.");
    require(dims[0] == expected_rows, "stglm_fit:cShape", "C must have the same number of rows as X.");

    // MATLAB drops trailing singleton dimensions, so T x B x 1 arrives as T x B.
    if (ndims == 2 && label_count == 1) {
        out_b = dims[1];
        out_n = 1;
        return;
    }

    if (ndims == 2) {
        out_b = 1;
        out_n = dims[1];
        return;
    }

    out_b = dims[1];
    out_n = dims[2];
}

std::size_t derive_k_from_labels(const int32_t* labels_ptr, std::size_t label_count) {
    require(label_count > 0, "stglm_fit:labelsLength", "labels must contain one entry per trial.");

    int32_t max_label = labels_ptr[0];
    for (std::size_t idx = 0; idx < label_count; ++idx) {
        const int32_t label = labels_ptr[idx];
        if (label < 0) {
            mexErrMsgIdAndTxt("stglm_fit:labels", "labels must be nonnegative int32 values.");
        }
        if (label > max_label) {
            max_label = label;
        }
    }

    return static_cast<std::size_t>(max_label) + 1;
}

mxArray* create_diag_struct(const StglmDiag& diag) {
    const char* fields[] = {"invalid_trial_count", "rank", "rcond_estimate"};
    mxArray* out = mxCreateStructMatrix(1, 1, 3, fields);

    mxArray* invalid_trial_count = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    *static_cast<std::uint64_t*>(mxGetData(invalid_trial_count)) = diag.invalid_trial_count;
    mxSetField(out, 0, "invalid_trial_count", invalid_trial_count);

    mxArray* rank = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    *static_cast<std::uint64_t*>(mxGetData(rank)) = diag.rank;
    mxSetField(out, 0, "rank", rank);

    mxSetField(out, 0, "rcond_estimate", mxCreateDoubleScalar(diag.rcond_estimate));
    return out;
}

const char* status_message(int32_t status) {
    switch (status) {
        case STGLM_STATUS_SHAPE_MISMATCH:
            return "shape mismatch";
        case STGLM_STATUS_INVALID_LABEL:
            return "invalid label";
        case STGLM_STATUS_NONFINITE_INPUT:
            return "non-finite input";
        case STGLM_STATUS_INVALID_OPTION:
            return "invalid option";
        case STGLM_STATUS_INVALID_INPUT:
            return "invalid input";
        case STGLM_STATUS_INTERNAL_ERROR:
            return "internal error";
        default:
            return "unknown error";
    }
}

}  // namespace

extern "C" void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs == 5, "stglm_fit:nrhs", "Expected X, C, labels, Y, opts.");
    require(nlhs <= 2, "stglm_fit:nlhs", "stglm_fit returns at most two outputs.");

    const mxArray* x_in = prhs[0];
    const mxArray* c_in = prhs[1];
    const mxArray* labels_in = prhs[2];
    const mxArray* y_in = prhs[3];
    const mxArray* opts_in = prhs[4];

    require_real_double_matrix(x_in, "stglm_fit:xType", "X");
    require_real_double_matrix(c_in, "stglm_fit:cType", "C");
    require_real_double_matrix(y_in, "stglm_fit:yType", "Y");
    require_int32_vector(labels_in, "stglm_fit:labelsType", "labels");

    require(mxGetNumberOfDimensions(x_in) == 2, "stglm_fit:xShape", "X must be a 2-D matrix.");
    require(mxGetNumberOfDimensions(y_in) == 2, "stglm_fit:yShape", "Y must be a 2-D matrix.");

    StglmDims dims{};
    dims.t = static_cast<std::size_t>(mxGetM(x_in));
    dims.p = static_cast<std::size_t>(mxGetN(x_in));
    dims.v = static_cast<std::size_t>(mxGetN(y_in));

    require(static_cast<std::size_t>(mxGetM(y_in)) == dims.t, "stglm_fit:yShape", "Y must have the same number of rows as X.");

    const std::size_t label_count = static_cast<std::size_t>(mxGetNumberOfElements(labels_in));
    infer_c_dims(c_in, static_cast<mwSize>(dims.t), label_count, dims.b, dims.n);
    require(label_count == dims.n, "stglm_fit:labelsLength", "labels must have one entry per trial.");
    dims.k = derive_k_from_labels(static_cast<const int32_t*>(mxGetData(labels_in)), label_count);

    StglmOptions opts = parse_options(opts_in);

    mwSize out_dims[3] = {
        static_cast<mwSize>(dims.n),
        static_cast<mwSize>(dims.b),
        static_cast<mwSize>(dims.v)
    };
    plhs[0] = mxCreateNumericArray(3, out_dims, mxDOUBLE_CLASS, mxREAL);

    StglmDiag diag{};
    const int32_t status = stglm_fit_class_lss(
        mxGetPr(x_in),
        mxGetPr(c_in),
        static_cast<const int32_t*>(mxGetData(labels_in)),
        mxGetPr(y_in),
        dims,
        opts,
        mxGetPr(plhs[0]),
        &diag
    );

    if (status != STGLM_STATUS_OK) {
        mexErrMsgIdAndTxt(
            "stglm_fit:solver",
            "stglm_fit_class_lss failed with status %d (%s).",
            status,
            status_message(status)
        );
    }

    if (nlhs > 1) {
        plhs[1] = create_diag_struct(diag);
    }
}
