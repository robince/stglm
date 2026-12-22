function values = stglm_evaluate_basis(basis, lags)
%STGLM_EVALUATE_BASIS  Value of each basis function at each lag.
%   values = STGLM_EVALUATE_BASIS(basis, lags)
%
%   Inputs:
%     basis - struct from STGLM_FIR_BASIS, STGLM_BSPLINE_BASIS or
%             STGLM_TEMPLATE_BASIS
%     lags  - L times in seconds after onset
%
%   Output:
%     values - (L x B) double, zero outside basis.window
%
%   See also STGLM_HRF_CURVE, STGLM_TRIAL_REGRESSORS.

narginchk(2, 2);
if ~isstruct(basis) || ~isscalar(basis) || ...
        ~all(isfield(basis, {'kind', 'window', 'n_basis', 'degree', 'knots', 'weights'}))
    error('stglm_evaluate_basis:basis', ['basis must come from stglm_fir_basis, ' ...
        'stglm_bspline_basis or stglm_template_basis.']);
end
if ~isnumeric(lags) || ~isreal(lags) || ~isvector(lags) || ~all(isfinite(lags))
    error('stglm_evaluate_basis:lags', 'lags must be a non-empty vector of finite times.');
end
x = double(lags(:));
knots = basis.knots;
nKnots = numel(knots);
breaks = unique(knots);

% A lag that should fall exactly on a knot can miss it by rounding error, which
% would put a frame in the wrong FIR bin.
nearest = interp1(breaks, 1:numel(breaks), x, 'nearest', 'extrap');
nearest = min(max(nearest, 1), numel(breaks));
snapped = reshape(breaks(nearest), [], 1);
onKnot = abs(x - snapped) <= 1e-6 * min(diff(breaks));
x(onKnot) = snapped(onKnot);

% Degree 0: which knot interval holds each lag. The last interval of a
% continuous basis includes its end point; FIR bins do not.
interval = sum(x >= knots, 2);
if basis.degree > 0
    interval(x == breaks(end)) = nKnots - basis.degree - 1;
end
inside = find(interval >= 1 & interval < nKnots);
values = zeros(numel(x), nKnots - 1);
values(sub2ind(size(values), inside, interval(inside))) = 1;

% Cox-de Boor recursion up to the requested degree.
for d = 1:basis.degree
    left = knots(1:end - d - 1);
    right = knots(d + 2:end);
    rise = divide(x - left, knots(d + 1:end - 1) - left);
    fall = divide(right - x, right - knots(2:end - d));
    values = rise .* values(:, 1:end - 1) + fall .* values(:, 2:end);
end
values = values * basis.weights;
end

function out = divide(numerator, denominator)
% Zero-width intervals of repeated knots contribute 0.
isZero = denominator <= 0;
denominator(isZero) = 1;
out = numerator ./ denominator;
out(:, isZero) = 0;
end
