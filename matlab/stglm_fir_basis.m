function basis = stglm_fir_basis(window, bin_width)
%STGLM_FIR_BASIS  Finite impulse response basis: one coefficient per time bin.
%   basis = STGLM_FIR_BASIS(window, bin_width)
%
%   Inputs:
%     window    - [start, end] in seconds after onset. May start before zero.
%     bin_width - bin width in seconds. Must divide the window exactly. Bins
%                 narrower than the frame interval are often left unsampled.
%
%   Output:
%     basis - struct for STGLM_TRIAL_REGRESSORS and STGLM_HRF_CURVE. Function i
%             is 1 for start + (i-1)*bin_width <= lag < start + i*bin_width and
%             0 elsewhere. basis.n_basis is the number of bins.
%
%   See also STGLM_BSPLINE_BASIS, STGLM_TEMPLATE_BASIS, STGLM_TRIAL_REGRESSORS.

narginchk(2, 2);
if ~isnumeric(window) || ~isreal(window) || numel(window) ~= 2 || ...
        ~all(isfinite(window(:))) || window(1) >= window(2)
    error('stglm_fir_basis:window', ...
        'window must be [start, end] in seconds, with start before end.');
end
if ~isnumeric(bin_width) || ~isreal(bin_width) || ~isscalar(bin_width) || ...
        ~isfinite(bin_width) || bin_width <= 0
    error('stglm_fir_basis:binWidth', 'bin_width must be a positive number of seconds.');
end
window = double(window(:)');
bin_width = double(bin_width);
ratio = diff(window) / bin_width;
n_basis = round(ratio);
if n_basis < 1 || abs(ratio - n_basis) > 1e-6
    error('stglm_fir_basis:binWidth', ...
        'window length %g s must be a whole number of bins of %g s.', diff(window), bin_width);
end
basis = struct( ...
    'kind', 'fir', ...
    'window', window, ...
    'n_basis', n_basis, ...
    'degree', 0, ...
    'knots', linspace(window(1), window(2), n_basis + 1), ...
    'weights', eye(n_basis));
end
