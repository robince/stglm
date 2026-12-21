function [betas, info] = stglm_fit_condition_glm(X, S, Y, B, opts)
%STGLM_FIT_CONDITION_GLM  Condition-level ordinary least squares fit.
%   betas = STGLM_FIT_CONDITION_GLM(X, S, Y, B)
%   betas = STGLM_FIT_CONDITION_GLM(X, S, Y, B, opts)
%   [betas, info] = STGLM_FIT_CONDITION_GLM(...)
%
%   Fits Y = X*gamma + sum_k S(:,:,k)*alpha_k + error jointly for all
%   conditions. This is the base model of the single-trial estimator in
%   STGLM_FIT: a trial's betas are its condition's alpha_k plus a
%   trial-specific correction. It needs no MEX files. The Python function
%   stglm.fit_condition_glm follows the same steps, and both are tested
%   against tests/fixtures/condition_glm.json.
%
%   Inputs:
%     X    - (T x P) double, nuisance regressors (intercept, drift, motion)
%     S    - (T x B x K) double condition blocks. MATLAB drops a trailing
%            singleton dimension, so a pooled fit (K = 1) may be passed as
%            T x B. Use T x 1 x K for K scalar conditions.
%     Y    - (T x V) double, voxel time series
%     B    - number of basis functions per condition. Required, because the
%            number of dimensions of S cannot distinguish the two cases above.
%     opts - (optional) struct with fields:
%              rank_tol         - relative rank tolerance (default 1e-10)
%              voxel_chunk_size - voxels per chunk when computing residuals
%                                 (default 1024)
%
%   Outputs:
%     betas - (K x B x V) double condition coefficients
%     info  - struct with fields:
%               gamma           - (P x V) nuisance coefficients
%               rss             - (V x 1) residual sum of squares per voxel
%               rank            - numerical rank of the scaled design
%               column_count    - P + K*B
%               rcond           - reciprocal condition number of the scaled
%                                 design (smallest over largest singular value)
%               row_count       - T
%               rows_minus_rank - T minus rank; not an inferential degrees
%                                 of freedom
%
%   Each design column is scaled to unit norm before factorizing, so the rank
%   decision does not depend on column units. Rank-deficient designs raise
%   stglm_fit_condition_glm:rankDeficient with a message naming the columns
%   involved, counted from 1.
%
%   See also STGLM_SUM_CONDITION_BLOCKS, STGLM_FIT.

if nargin < 4
    error('stglm_fit_condition_glm:nargin', ...
        'Expected X, S, Y and B. B (basis functions per condition) is required.');
end
if nargin < 5 || isempty(opts)
    opts = struct();
end
if ~isstruct(opts) || ~isscalar(opts)
    error('stglm_fit_condition_glm:opts', 'opts must be a scalar struct.');
end
rankTol = getOption(opts, 'rank_tol', 1e-10);
chunk = getOption(opts, 'voxel_chunk_size', 1024);
if chunk ~= round(chunk)
    error('stglm_fit_condition_glm:opts', 'opts.voxel_chunk_size must be a positive integer.');
end

requireRealDouble(X, 'X', 'xType');
requireRealDouble(S, 'S', 'sType');
requireRealDouble(Y, 'Y', 'yType');
if ~ismatrix(X) || ~ismatrix(Y) || ndims(S) > 3
    error('stglm_fit_condition_glm:shape', ...
        'X must be T x P, Y must be T x V and S must be T x B x K.');
end
if ~isnumeric(B) || ~isscalar(B) || ~isreal(B) || ~isfinite(B) || B < 1 || B ~= round(B)
    error('stglm_fit_condition_glm:basisCount', 'B must be a positive integer scalar.');
end
B = double(B);
[T, P] = size(X);
V = size(Y, 2);
K = size(S, 3);
if size(S, 1) ~= T || size(Y, 1) ~= T
    error('stglm_fit_condition_glm:shape', ...
        'X, S and Y must share the time axis: got %d, %d and %d rows.', T, size(S, 1), size(Y, 1));
end
if size(S, 2) ~= B
    error('stglm_fit_condition_glm:basisCount', ...
        ['size(S, 2) is %d but B is %d. S must be T x B x K; ' ...
        'use T x 1 x K for scalar conditions.'], size(S, 2), B);
end
if min([T, P, K, V]) < 1
    error('stglm_fit_condition_glm:shape', 'All dimensions must be positive.');
end
Q = P + K * B;
if T < Q
    error('stglm_fit_condition_glm:shape', 'Need at least P + K*B = %d time points, got %d.', Q, T);
end
if ~all(isfinite(X(:))) || ~all(isfinite(S(:))) || ~all(isfinite(Y(:)))
    error('stglm_fit_condition_glm:nonFinite', 'X, S and Y must contain only finite values.');
end

% A = [X, S(:,:,1), ..., S(:,:,K)], one column per condition and basis function.
A = [X, reshape(S, T, K * B)];
scale = sqrt(sum(A .^ 2, 1));
if any(scale == 0)
    error('stglm_fit_condition_glm:rankDeficient', ...
        ['design is rank deficient: all-zero columns: %s. ' ...
        'Remove them, or drop conditions with no events'], describeColumns(find(scale == 0), P, B));
end
[Qmat, R] = qr(A ./ scale, 0);

% R has the singular values and right singular vectors of the scaled design.
% Columns with weight in a null vector are the ones that are dependent.
[~, D, W] = svd(R);
singular = diag(D);
isNull = singular <= rankTol * singular(1);
rankA = Q - nnz(isNull);
if rankA < Q
    involved = find(any(abs(W(:, isNull)) > 1e-6, 2))';
    error('stglm_fit_condition_glm:rankDeficient', ...
        ['design is rank deficient (rank %d for %d columns): these columns are ' ...
        'linearly dependent: %s. Check for overlap between X and S, regularly spaced ' ...
        'events, or FIR windows longer than the gaps between runs'], ...
        rankA, Q, describeColumns(involved, P, B));
end

QtY = Qmat' * Y;
coeffs = (R \ QtY) ./ scale';
betas = permute(reshape(coeffs(P + 1:end, :), B, K, V), [2, 1, 3]);

if nargout > 1
    rss = zeros(V, 1);
    for first = 1:chunk:V
        voxels = first:min(first + chunk - 1, V);
        rss(voxels) = sum((Y(:, voxels) - Qmat * QtY(:, voxels)) .^ 2, 1);
    end
    info = struct( ...
        'gamma', coeffs(1:P, :), ...
        'rss', rss, ...
        'rank', rankA, ...
        'column_count', Q, ...
        'rcond', singular(end) / singular(1), ...
        'row_count', T, ...
        'rows_minus_rank', T - rankA);
end
end

function value = getOption(opts, name, default)
value = default;
if isfield(opts, name) && ~isempty(opts.(name))
    value = opts.(name);
end
if ~isnumeric(value) || ~isscalar(value) || ~isreal(value) || ~isfinite(value) || value <= 0
    error('stglm_fit_condition_glm:opts', 'opts.%s must be a positive finite scalar.', name);
end
value = double(value);
end

function requireRealDouble(value, name, id)
if ~isa(value, 'double') || ~isreal(value) || issparse(value)
    error(['stglm_fit_condition_glm:' id], '%s must be a real full double array.', name);
end
end

function text = describeColumns(columns, P, B)
maxListed = 8;
names = cell(1, min(numel(columns), maxListed));
for i = 1:numel(names)
    col = columns(i);
    if col <= P
        names{i} = sprintf('X column %d', col);
    else
        names{i} = sprintf('S condition %d basis %d', ...
            floor((col - P - 1) / B) + 1, mod(col - P - 1, B) + 1);
    end
end
if numel(columns) > maxListed
    names{end + 1} = sprintf('and %d more', numel(columns) - maxListed);
end
text = strjoin(names, ', ');
end
