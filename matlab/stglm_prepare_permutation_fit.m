function perm = stglm_prepare_permutation_fit(X, C, Y, opts)
%STGLM_PREPARE_PERMUTATION_FIT  Prepare a fixed problem for repeated relabeling.
%   perm = STGLM_PREPARE_PERMUTATION_FIT(X, C, Y)
%   perm = STGLM_PREPARE_PERMUTATION_FIT(X, C, Y, opts)

if nargin < 4
    opts = struct();
end

if exist('stglm_perm_mex', 'file') ~= 3
    error('stglm_prepare_permutation_fit:notBuilt', 'Compile the MEX targets with build_mex first.');
end

[handle, meta] = stglm_perm_mex('prepare', X, C, Y, opts);
perm = StglmPreparedPermutationFit(handle, meta, X, C, Y);
end
