function basis = stglm_bspline_basis(window, n_basis, opts)
%STGLM_BSPLINE_BASIS  Smooth basis of cubic B-splines with evenly spaced knots.
%   basis = STGLM_BSPLINE_BASIS(window, n_basis)
%   basis = STGLM_BSPLINE_BASIS(window, n_basis, opts)
%
%   Inputs:
%     window  - [start, end] in seconds after onset
%     n_basis - number of functions returned, which is the number of
%               coefficients per condition or trial whichever ends are fixed
%     opts    - (optional) struct with fields:
%                 zero_start - true forces the curve to zero at window(1)
%                              (default false, free)
%                 zero_end   - true forces the curve to zero at window(2)
%                              (default false, free)
%
%   Output:
%     basis - struct for STGLM_TRIAL_REGRESSORS and STGLM_HRF_CURVE
%
%   See also STGLM_FIR_BASIS, STGLM_TEMPLATE_BASIS, STGLM_TRIAL_REGRESSORS.

narginchk(2, 3);
if nargin < 3 || isempty(opts)
    opts = struct();
end
if ~isstruct(opts) || ~isscalar(opts)
    error('stglm_bspline_basis:opts', 'opts must be a scalar struct.');
end
unknown = setdiff(fieldnames(opts), {'zero_start', 'zero_end'});
if ~isempty(unknown)
    error('stglm_bspline_basis:opts', ...
        'Unknown option opts.%s. Use zero_start or zero_end.', unknown{1});
end
if ~isnumeric(window) || ~isreal(window) || numel(window) ~= 2 || ...
        ~all(isfinite(window(:))) || window(1) >= window(2)
    error('stglm_bspline_basis:window', ...
        'window must be [start, end] in seconds, with start before end.');
end
if ~isnumeric(n_basis) || ~isreal(n_basis) || ~isscalar(n_basis) || ...
        ~isfinite(n_basis) || n_basis ~= round(n_basis)
    error('stglm_bspline_basis:basisCount', 'n_basis must be an integer.');
end
zeroStart = getFlag(opts, 'zero_start');
zeroEnd = getFlag(opts, 'zero_end');

degree = 3;
window = double(window(:)');
n_basis = double(n_basis);
nSplines = n_basis + zeroStart + zeroEnd;
if n_basis < 1 || nSplines < degree + 1
    error('stglm_bspline_basis:basisCount', ...
        'n_basis must be at least %d with these end conditions.', ...
        max(1, degree + 1 - zeroStart - zeroEnd));
end
breaks = linspace(window(1), window(2), nSplines - degree + 1);
% Only the first spline is non-zero at the start, and only the last at the end.
weights = eye(nSplines);
weights = weights(:, 1 + zeroStart:nSplines - zeroEnd);
basis = struct( ...
    'kind', 'bspline', ...
    'window', window, ...
    'n_basis', n_basis, ...
    'degree', degree, ...
    'knots', [repmat(window(1), 1, degree), breaks, repmat(window(2), 1, degree)], ...
    'weights', weights);
end

function value = getFlag(opts, name)
value = false;
if isfield(opts, name)
    value = opts.(name);
end
if ~islogical(value) || ~isscalar(value)
    error('stglm_bspline_basis:opts', 'opts.%s must be true or false.', name);
end
value = double(value);
end
