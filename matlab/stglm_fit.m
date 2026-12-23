function varargout = stglm_fit(varargin)
%STGLM_FIT  Class-aware structured LSS GLM fit.
%   betas = STGLM_FIT(X, C, labels, Y)
%   betas = STGLM_FIT(X, C, labels, Y, opts)
%   [betas, diag] = STGLM_FIT(...)
%
%   Inputs:
%     X      - (T x p) double, nuisance/fixed regressors
%     C      - (T x B x N) double for multi-basis (B > 1), or
%              (T x N) double for scalar (B = 1). A single trial with B > 1
%              arrives as T x B, which is recognised from numel(labels) = 1.
%              Trial basis blocks in trial-major basis-block column order.
%     labels - (N-element) int32 vector, 0-based class label per trial, values in 0..K-1
%     Y      - (T x V) double, voxel time series
%     opts   - (optional) struct with fields:
%                rank_tol          - rank tolerance (default 1e-10)
%                voxel_chunk_size  - voxel processing chunk size (default 256)
%                use_reduced_apply - logical/scalar flag selecting the
%                                    reduced-apply path for one-shot fits
%                                    (default false)
%
%   Outputs:
%     betas  - (N x B x V) double, per-trial basis coefficient estimates
%     diag   - struct with fields: invalid_trial_count, rank, rcond_estimate

if exist('stglm_fit_mex', 'file') ~= 3
    error('stglm_fit:notBuilt', 'Compile the MEX target with build_mex first.');
end

[varargout{1:nargout}] = stglm_fit_mex(varargin{:});
end
