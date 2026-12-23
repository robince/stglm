function curves = stglm_hrf_curve(basis, betas, lags)
%STGLM_HRF_CURVE  Turn basis coefficients into response curves over time.
%   curves = STGLM_HRF_CURVE(basis, betas, lags)
%
%   Inputs:
%     basis - the struct used to build the regressors
%     betas - (K x B x V) from STGLM_FIT_CONDITION_GLM or (N x B x V) from
%             STGLM_FIT, made with the same basis
%     lags  - L times in seconds after onset
%
%   Output:
%     curves - betas with the basis dimension replaced by lags: (K x L x V)
%
%   See also STGLM_FIT_CONDITION_GLM, STGLM_FIT, STGLM_TEMPLATE_BASIS.

narginchk(3, 3);
values = stglm_evaluate_basis(basis, lags);
if ~isnumeric(betas) || ~isreal(betas) || size(betas, 2) ~= size(values, 2)
    error('stglm_hrf_curve:betas', ...
        'betas must have %d basis functions on dimension 2, got %d.', ...
        size(values, 2), size(betas, 2));
end
% Multiply along dimension 2, keeping every other dimension.
shape = size(betas);
rest = prod(shape(3:end));
byBasis = reshape(permute(reshape(double(betas), shape(1), shape(2), rest), [2, 1, 3]), shape(2), []);
curves = permute(reshape(values * byBasis, size(values, 1), shape(1), rest), [2, 1, 3]);
curves = reshape(curves, [shape(1), size(values, 1), shape(3:end)]);
end
