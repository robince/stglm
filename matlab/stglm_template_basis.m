function basis = stglm_template_basis(lags, values)
%STGLM_TEMPLATE_BASIS  Basis from known response shapes, such as an estimated HRF.
%   basis = STGLM_TEMPLATE_BASIS(lags, values)
%
%   Inputs:
%     lags   - L increasing times in seconds after onset
%     values - L-element vector for one shape, or (L x B) for several, such as
%              an HRF and its derivative
%
%   Output:
%     basis - struct for STGLM_TRIAL_REGRESSORS and STGLM_HRF_CURVE
%
%   Shapes are linearly interpolated between lags and zero outside them. Their
%   scale is left as given, and it sets the units of the betas.
%
%   See also STGLM_FIR_BASIS, STGLM_BSPLINE_BASIS, STGLM_TRIAL_REGRESSORS.

narginchk(2, 2);
if ~isnumeric(lags) || ~isreal(lags) || ~isvector(lags) || numel(lags) < 2 || ...
        ~all(isfinite(lags)) || any(diff(double(lags)) <= 0)
    error('stglm_template_basis:lags', ...
        'lags must hold at least two strictly increasing times.');
end
lags = double(lags(:)');
if isvector(values)
    values = values(:);
end
if ~isnumeric(values) || ~isreal(values) || ~ismatrix(values) || ...
        size(values, 1) ~= numel(lags) || ~all(isfinite(values(:)))
    error('stglm_template_basis:values', ...
        'values must be finite and real, with one row for each of the %d lags.', numel(lags));
end
basis = struct( ...
    'kind', 'template', ...
    'window', lags([1, end]), ...
    'n_basis', size(values, 2), ...
    'degree', 1, ...
    'knots', [lags(1), lags, lags(end)], ...
    'weights', double(full(values)));
end
