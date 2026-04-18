#include "mex.h"
#include "matrix.h"

extern "C" {
#include "stglm.h"
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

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

void require_int32_matrix(const mxArray* value, const char* id, const char* name) {
    if (!mxIsInt32(value) || mxIsComplex(value) || mxIsSparse(value) || mxGetNumberOfDimensions(value) != 2) {
        mexErrMsgIdAndTxt(id, "%s must be a real full 2-D int32 array.", name);
    }
}

double get_optional_scalar_field(const mxArray* opts, const char* name, double default_value) {
    mxArray* field = mxGetField(opts, 0, name);
    if (field == nullptr || mxIsEmpty(field)) {
        return default_value;
    }
    if (!mxIsDouble(field) || mxIsComplex(field) || mxGetNumberOfElements(field) != 1) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.%s must be a real scalar double.", name);
    }
    return mxGetScalar(field);
}

std::size_t parse_voxel_chunk_size(double value) {
    if (!mxIsFinite(value) || value <= 0.0 || value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.voxel_chunk_size must be a positive finite scalar.");
    }
    const double integral = std::floor(value);
    if (integral != value) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.voxel_chunk_size must be an integer-valued scalar.");
    }
    return static_cast<std::size_t>(integral);
}

std::size_t parse_optional_positive_size_field(const mxArray* opts, const char* name, std::size_t default_value) {
    mxArray* field = mxGetField(opts, 0, name);
    if (field == nullptr || mxIsEmpty(field)) {
        return default_value;
    }
    if (!mxIsDouble(field) || mxIsComplex(field) || mxGetNumberOfElements(field) != 1) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.%s must be a real scalar double.", name);
    }
    const double value = mxGetScalar(field);
    if (!mxIsFinite(value) || value <= 0.0 || value > static_cast<double>(std::numeric_limits<std::size_t>::max())) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.%s must be a positive finite scalar.", name);
    }
    const double integral = std::floor(value);
    if (integral != value) {
        mexErrMsgIdAndTxt("stglm_perm:opts", "opts.%s must be an integer-valued scalar.", name);
    }
    return static_cast<std::size_t>(integral);
}

StglmOptions parse_options(const mxArray* opts_in) {
    require(mxIsStruct(opts_in) && mxGetNumberOfElements(opts_in) == 1, "stglm_perm:opts", "opts must be a scalar struct.");

    StglmOptions opts{};
    opts.rank_tol = get_optional_scalar_field(opts_in, "rank_tol", kDefaultRankTol);
    opts.voxel_chunk_size = parse_voxel_chunk_size(
        get_optional_scalar_field(opts_in, "voxel_chunk_size", static_cast<double>(kDefaultVoxelChunkSize))
    );
    opts.use_reduced_apply = static_cast<uint8_t>(get_optional_scalar_field(opts_in, "use_reduced_apply", 0.0) != 0.0);
    return opts;
}

std::string get_optional_string_field(const mxArray* opts, const char* name, const char* default_value) {
    mxArray* field = mxGetField(opts, 0, name);
    if (field == nullptr || mxIsEmpty(field)) {
        return std::string(default_value);
    }
    require(mxIsChar(field), "stglm_perm:opts", "opts string fields must be character arrays.");
    char* raw = mxArrayToString(field);
    require(raw != nullptr, "stglm_perm:opts", "failed to decode string option.");
    std::string out(raw);
    mxFree(raw);
    return out;
}

struct BatchOutputOptions {
    bool write_npy;
    std::string path;
    StglmPermBatchOptions batch_opts;
};

BatchOutputOptions parse_batch_output_options(const mxArray* opts_in) {
    require(mxIsStruct(opts_in) && mxGetNumberOfElements(opts_in) == 1, "stglm_perm:opts", "opts must be a scalar struct.");

    StglmPermBatchOptions batch_opts{};
    mxArray* num_threads = mxGetField(opts_in, 0, "num_threads");
    if (num_threads != nullptr && !mxIsEmpty(num_threads)) {
        batch_opts.num_threads = parse_optional_positive_size_field(opts_in, "num_threads", 1);
        batch_opts.has_num_threads = 1;
    }
    mxArray* block_size = mxGetField(opts_in, 0, "block_size");
    if (block_size != nullptr && !mxIsEmpty(block_size)) {
        batch_opts.block_size = parse_optional_positive_size_field(opts_in, "block_size", 1);
        batch_opts.has_block_size = 1;
    }

    const std::string output = get_optional_string_field(opts_in, "output", "memory");
    if (output == "memory") {
        return BatchOutputOptions{false, std::string(), batch_opts};
    }
    if (output == "npy") {
        const std::string path = get_optional_string_field(opts_in, "path", "");
        require(!path.empty(), "stglm_perm:opts", "opts.path must be provided when opts.output is 'npy'.");
        return BatchOutputOptions{true, path, batch_opts};
    }

    mexErrMsgIdAndTxt("stglm_perm:opts", "opts.output must be 'memory' or 'npy'.");
    return BatchOutputOptions{false, std::string(), batch_opts};
}

void infer_c_dims(const mxArray* c_in, mwSize expected_rows, std::size_t& out_b, std::size_t& out_n) {
    const mwSize ndims = mxGetNumberOfDimensions(c_in);
    const mwSize* dims = mxGetDimensions(c_in);

    require(ndims == 2 || ndims == 3, "stglm_perm:cShape", "C must be a T x N matrix or T x B x N array.");
    require(dims[0] == expected_rows, "stglm_perm:cShape", "C must have the same number of rows as X.");

    if (ndims == 2) {
        out_b = 1;
        out_n = dims[1];
        return;
    }

    out_b = dims[1];
    out_n = dims[2];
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

std::uint64_t parse_handle(const mxArray* handle_in) {
    require(mxIsUint64(handle_in) && mxGetNumberOfElements(handle_in) == 1, "stglm_perm:handle", "handle must be a uint64 scalar.");
    return *static_cast<const std::uint64_t*>(mxGetData(handle_in));
}

std::size_t parse_size_field(const mxArray* meta, const char* field) {
    mxArray* value = mxGetField(meta, 0, field);
    require(value != nullptr && mxIsDouble(value) && mxGetNumberOfElements(value) == 1, "stglm_perm:meta", "meta fields must be scalar doubles.");
    const double scalar = mxGetScalar(value);
    require(mxIsFinite(scalar) && scalar >= 0.0, "stglm_perm:meta", "meta fields must be finite non-negative scalars.");
    return static_cast<std::size_t>(scalar);
}

void parse_meta(const mxArray* meta, std::size_t& n, std::size_t& b, std::size_t& v) {
    require(mxIsStruct(meta) && mxGetNumberOfElements(meta) == 1, "stglm_perm:meta", "meta must be a scalar struct.");
    n = parse_size_field(meta, "trial_count");
    b = parse_size_field(meta, "basis_count");
    v = parse_size_field(meta, "voxel_count");
}

mxArray* create_meta_struct(std::size_t n, std::size_t b, std::size_t v) {
    const char* fields[] = {"trial_count", "basis_count", "voxel_count"};
    mxArray* out = mxCreateStructMatrix(1, 1, 3, fields);
    mxSetField(out, 0, "trial_count", mxCreateDoubleScalar(static_cast<double>(n)));
    mxSetField(out, 0, "basis_count", mxCreateDoubleScalar(static_cast<double>(b)));
    mxSetField(out, 0, "voxel_count", mxCreateDoubleScalar(static_cast<double>(v)));
    return out;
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

mxArray* create_perm_diag_struct_array(const std::vector<StglmPermDiag>& diags) {
    const char* fields[] = {"invalid_trial_count", "rank", "rcond_estimate", "class_count", "status"};
    mxArray* out = mxCreateStructMatrix(1, static_cast<mwSize>(diags.size()), 5, fields);

    for (mwIndex idx = 0; idx < diags.size(); ++idx) {
        mxArray* invalid_trial_count = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
        *static_cast<std::uint64_t*>(mxGetData(invalid_trial_count)) = diags[idx].invalid_trial_count;
        mxSetField(out, idx, "invalid_trial_count", invalid_trial_count);

        mxArray* rank = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
        *static_cast<std::uint64_t*>(mxGetData(rank)) = diags[idx].rank;
        mxSetField(out, idx, "rank", rank);

        mxSetField(out, idx, "rcond_estimate", mxCreateDoubleScalar(diags[idx].rcond_estimate));

        mxArray* class_count = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
        *static_cast<std::uint64_t*>(mxGetData(class_count)) = diags[idx].class_count;
        mxSetField(out, idx, "class_count", class_count);

        mxSetField(out, idx, "status", mxCreateDoubleScalar(static_cast<double>(diags[idx].status)));
    }

    return out;
}

std::string diagnostics_path_for(const std::string& output_path) {
    if (output_path.size() >= 4 && output_path.substr(output_path.size() - 4) == ".npy") {
        return output_path.substr(0, output_path.size() - 4) + ".status.npy";
    }
    return output_path + ".status.npy";
}

mxArray* create_npy_descriptor(
    const std::string& path,
    const std::string& diagnostics_path,
    std::size_t permutation_count,
    std::size_t v,
    std::size_t b,
    std::size_t n
) {
    const char* fields[] = {"path", "diagnostics_path", "shape", "dtype", "fortran_order"};
    mxArray* out = mxCreateStructMatrix(1, 1, 5, fields);
    mxSetField(out, 0, "path", mxCreateString(path.c_str()));
    mxSetField(out, 0, "diagnostics_path", mxCreateString(diagnostics_path.c_str()));

    mxArray* shape = mxCreateDoubleMatrix(1, 4, mxREAL);
    double* shape_ptr = mxGetPr(shape);
    shape_ptr[0] = static_cast<double>(permutation_count);
    shape_ptr[1] = static_cast<double>(v);
    shape_ptr[2] = static_cast<double>(b);
    shape_ptr[3] = static_cast<double>(n);
    mxSetField(out, 0, "shape", shape);

    mxSetField(out, 0, "dtype", mxCreateString("float64"));
    mxSetField(out, 0, "fortran_order", mxCreateLogicalScalar(false));
    return out;
}

void do_prepare(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs == 5, "stglm_perm:nrhs", "Expected command, X, C, Y, opts.");
    require(nlhs <= 2, "stglm_perm:nlhs", "prepare returns at most two outputs.");

    const mxArray* x_in = prhs[1];
    const mxArray* c_in = prhs[2];
    const mxArray* y_in = prhs[3];
    const mxArray* opts_in = prhs[4];

    require_real_double_matrix(x_in, "stglm_perm:xType", "X");
    require_real_double_matrix(c_in, "stglm_perm:cType", "C");
    require_real_double_matrix(y_in, "stglm_perm:yType", "Y");
    require(mxGetNumberOfDimensions(x_in) == 2, "stglm_perm:xShape", "X must be a 2-D matrix.");
    require(mxGetNumberOfDimensions(y_in) == 2, "stglm_perm:yShape", "Y must be a 2-D matrix.");

    StglmDims dims{};
    dims.t = static_cast<std::size_t>(mxGetM(x_in));
    dims.p = static_cast<std::size_t>(mxGetN(x_in));
    dims.v = static_cast<std::size_t>(mxGetN(y_in));
    require(static_cast<std::size_t>(mxGetM(y_in)) == dims.t, "stglm_perm:yShape", "Y must have the same number of rows as X.");
    infer_c_dims(c_in, static_cast<mwSize>(dims.t), dims.b, dims.n);
    dims.k = 0;

    StglmOptions opts = parse_options(opts_in);
    stglm_perm_handle* handle = nullptr;
    const int32_t status = stglm_perm_prepare(
        mxGetPr(x_in),
        mxGetPr(c_in),
        mxGetPr(y_in),
        dims,
        opts,
        &handle
    );
    if (status != STGLM_STATUS_OK) {
        mexErrMsgIdAndTxt(
            "stglm_perm:prepare",
            "stglm_perm_prepare failed with status %d (%s).",
            status,
            status_message(status)
        );
    }

    plhs[0] = mxCreateNumericMatrix(1, 1, mxUINT64_CLASS, mxREAL);
    *static_cast<std::uint64_t*>(mxGetData(plhs[0])) = reinterpret_cast<std::uint64_t>(handle);
    if (nlhs > 1) {
        plhs[1] = create_meta_struct(dims.n, dims.b, dims.v);
    }
}

void do_fit(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs == 4, "stglm_perm:nrhs", "Expected command, handle, meta, labels.");
    require(nlhs <= 2, "stglm_perm:nlhs", "fit returns at most two outputs.");

    std::size_t n = 0;
    std::size_t b = 0;
    std::size_t v = 0;
    parse_meta(prhs[2], n, b, v);
    require_int32_vector(prhs[3], "stglm_perm:labelsType", "labels");
    require(static_cast<std::size_t>(mxGetNumberOfElements(prhs[3])) == n, "stglm_perm:labelsLength", "labels must have one entry per trial.");

    mwSize out_dims[3] = {
        static_cast<mwSize>(n),
        static_cast<mwSize>(b),
        static_cast<mwSize>(v)
    };
    plhs[0] = mxCreateNumericArray(3, out_dims, mxDOUBLE_CLASS, mxREAL);

    StglmDiag diag{};
    const auto* handle = reinterpret_cast<stglm_perm_handle*>(parse_handle(prhs[1]));
    const int32_t status = stglm_perm_fit(
        handle,
        static_cast<const int32_t*>(mxGetData(prhs[3])),
        mxGetPr(plhs[0]),
        &diag
    );
    if (status != STGLM_STATUS_OK) {
        mexErrMsgIdAndTxt(
            "stglm_perm:fit",
            "stglm_perm_fit failed with status %d (%s).",
            status,
            status_message(status)
        );
    }

    if (nlhs > 1) {
        plhs[1] = create_diag_struct(diag);
    }
}

void do_fit_many(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs == 4 || nrhs == 5, "stglm_perm:nrhs", "Expected command, handle, meta, labelings, optional opts.");
    require(nlhs <= 2, "stglm_perm:nlhs", "fit_many returns at most two outputs.");

    std::size_t n = 0;
    std::size_t b = 0;
    std::size_t v = 0;
    parse_meta(prhs[2], n, b, v);
    require_int32_matrix(prhs[3], "stglm_perm:labelingsType", "labelings");
    require(static_cast<std::size_t>(mxGetM(prhs[3])) == n, "stglm_perm:labelingsShape", "labelings must be N x M with one column per relabeling.");

    const std::size_t permutation_count = static_cast<std::size_t>(mxGetN(prhs[3]));
    std::vector<int32_t> labelings_row_major(n * permutation_count);
    const int32_t* labelings_ptr = static_cast<const int32_t*>(mxGetData(prhs[3]));
    for (std::size_t permutation_index = 0; permutation_index < permutation_count; ++permutation_index) {
        const int32_t* src = labelings_ptr + permutation_index * n;
        std::copy(src, src + n, labelings_row_major.data() + permutation_index * n);
    }

    const auto* handle = reinterpret_cast<stglm_perm_handle*>(parse_handle(prhs[1]));
    BatchOutputOptions output_opts{false, std::string(), StglmPermBatchOptions{}};
    if (nrhs == 5) {
        output_opts = parse_batch_output_options(prhs[4]);
    }

    if (!output_opts.write_npy) {
        mwSize out_dims[4] = {
            static_cast<mwSize>(n),
            static_cast<mwSize>(b),
            static_cast<mwSize>(v),
            static_cast<mwSize>(permutation_count)
        };
        plhs[0] = mxCreateNumericArray(4, out_dims, mxDOUBLE_CLASS, mxREAL);

        std::vector<StglmPermDiag> diags(permutation_count);
        const int32_t status = (output_opts.batch_opts.has_num_threads || output_opts.batch_opts.has_block_size)
            ? stglm_perm_fit_many_with_options(
                handle,
                labelings_row_major.data(),
                permutation_count,
                mxGetPr(plhs[0]),
                diags.empty() ? nullptr : diags.data(),
                &output_opts.batch_opts
            )
            : stglm_perm_fit_many(
                handle,
                labelings_row_major.data(),
                permutation_count,
                mxGetPr(plhs[0]),
                diags.empty() ? nullptr : diags.data()
            );
        if (status != STGLM_STATUS_OK) {
            mexErrMsgIdAndTxt(
                "stglm_perm:fitMany",
                "stglm_perm_fit_many failed with status %d (%s).",
                status,
                status_message(status)
            );
        }

        if (nlhs > 1) {
            plhs[1] = create_perm_diag_struct_array(diags);
        }
        return;
    }

    const int32_t status = (output_opts.batch_opts.has_num_threads || output_opts.batch_opts.has_block_size)
        ? stglm_perm_fit_many_to_npy_with_options(
            handle,
            labelings_row_major.data(),
            permutation_count,
            output_opts.path.c_str(),
            &output_opts.batch_opts
        )
        : stglm_perm_fit_many_to_npy(
            handle,
            labelings_row_major.data(),
            permutation_count,
            output_opts.path.c_str()
        );
    if (status != STGLM_STATUS_OK) {
        mexErrMsgIdAndTxt(
            "stglm_perm:fitManyNpy",
            "stglm_perm_fit_many_to_npy failed with status %d (%s).",
            status,
            status_message(status)
        );
    }

    plhs[0] = create_npy_descriptor(
        output_opts.path,
        diagnostics_path_for(output_opts.path),
        permutation_count,
        v,
        b,
        n
    );
    if (nlhs > 1) {
        plhs[1] = mxCreateDoubleMatrix(0, 0, mxREAL);
    }
}

void do_free(int nlhs, const mxArray* prhs[], int nrhs) {
    require(nrhs == 2, "stglm_perm:nrhs", "Expected command and handle.");
    require(nlhs == 0, "stglm_perm:nlhs", "free returns no outputs.");
    auto* handle = reinterpret_cast<stglm_perm_handle*>(parse_handle(prhs[1]));
    stglm_perm_free(handle);
}

}  // namespace

extern "C" void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    require(nrhs >= 1, "stglm_perm:nrhs", "Expected a command string.");
    require(mxIsChar(prhs[0]), "stglm_perm:command", "First argument must be a command string.");

    char command_buffer[32];
    require(mxGetString(prhs[0], command_buffer, sizeof(command_buffer)) == 0, "stglm_perm:command", "Command string is too long.");
    const std::string command(command_buffer);

    if (command == "prepare") {
        do_prepare(nlhs, plhs, nrhs, prhs);
        return;
    }
    if (command == "fit") {
        do_fit(nlhs, plhs, nrhs, prhs);
        return;
    }
    if (command == "fit_many") {
        do_fit_many(nlhs, plhs, nrhs, prhs);
        return;
    }
    if (command == "free") {
        do_free(nlhs, prhs, nrhs);
        return;
    }

    mexErrMsgIdAndTxt("stglm_perm:command", "Unknown command '%s'.", command.c_str());
}
