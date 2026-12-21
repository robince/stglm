function result = stglm_smoke_real_data(input_data)
%STGLM_SMOKE_REAL_DATA  Run STGLM_FIT on a dataset and summarise the result.
%   result = STGLM_SMOKE_REAL_DATA(data) takes a struct, or a path to a .mat
%   file, with X, C, labels, Y and optional opts and reference_betas.
%
%   When reference_betas is given, result.comparison reports the agreement.
%   STGLM_FIT returns NaN betas for trials it cannot estimate, such as the
%   only trial of a class. Betas that are NaN in both arrays agree that the
%   trial is invalid; they are left out of the errors and counted in
%   both_nan_count. Betas that are NaN in only one array are a disagreement;
%   they are counted in nan_mismatch_count and make both errors NaN. The
%   errors are also NaN if there is nothing left to compare.

data = normalize_input(input_data);
opts = get_field_or_default(data, 'opts', struct());

[betas, diag] = stglm_fit(data.X, data.C, data.labels, data.Y, opts);

result = struct();
result.betas = betas;
result.diag = diag;
result.summary = struct( ...
    'timepoints', double(size(data.X, 1)), ...
    'trial_count', double(numel(data.labels)), ...
    'basis_count', double(size(betas, 2)), ...
    'voxel_count', double(size(betas, 3)));
result.comparison = build_comparison(betas, data);

if nargout == 0
    print_summary(result);
end
end

function data = normalize_input(input_data)
if isstruct(input_data)
    data = input_data;
elseif ischar(input_data) || (isstring(input_data) && isscalar(input_data))
    loaded = load(char(input_data));
    data = loaded;
else
    error('stglm_smoke_real_data:inputType', ...
        'Expected a struct or a path to a .mat file containing X, C, labels, and Y.');
end

require_field(data, 'X');
require_field(data, 'C');
require_field(data, 'labels');
require_field(data, 'Y');
end

function require_field(data, name)
if ~isfield(data, name)
    error('stglm_smoke_real_data:missingField', ...
        'Required field "%s" was not found in the smoke-test input.', name);
end
end

function value = get_field_or_default(data, name, default_value)
if isfield(data, name)
    value = data.(name);
else
    value = default_value;
end
end

function comparison = build_comparison(betas, data)
comparison = struct( ...
    'has_reference', false, ...
    'max_abs_error', [], ...
    'rmse', [], ...
    'compared_count', [], ...
    'both_nan_count', [], ...
    'nan_mismatch_count', [], ...
    'reference_size', []);

if ~isfield(data, 'reference_betas')
    return;
end

reference = data.reference_betas;
if ~isequal(size(reference), size(betas))
    error('stglm_smoke_real_data:referenceShape', ...
        'reference_betas size %s does not match solver output size %s.', ...
        mat2str(size(reference)), mat2str(size(betas)));
end

both_nan = isnan(betas) & isnan(reference);
delta = betas(~both_nan) - reference(~both_nan);
comparison.has_reference = true;
if isempty(delta)
    comparison.max_abs_error = NaN;
    comparison.rmse = NaN;
else
    % max skips NaN by default, which would hide a NaN mismatch.
    comparison.max_abs_error = max(abs(delta), [], 'includenan');
    comparison.rmse = sqrt(mean(delta .^ 2));
end
comparison.compared_count = numel(delta);
comparison.both_nan_count = nnz(both_nan);
comparison.nan_mismatch_count = nnz(xor(isnan(betas), isnan(reference)));
comparison.reference_size = double(size(reference));
end

function print_summary(result)
fprintf('stglm smoke result\n');
fprintf('  trials: %d\n', result.summary.trial_count);
fprintf('  basis:  %d\n', result.summary.basis_count);
fprintf('  voxels: %d\n', result.summary.voxel_count);
fprintf('  invalid trials: %d\n', result.diag.invalid_trial_count);
fprintf('  rank: %d\n', result.diag.rank);
fprintf('  rcond estimate: %.6g\n', result.diag.rcond_estimate);

if result.comparison.has_reference
    fprintf('  betas compared: %d\n', result.comparison.compared_count);
    fprintf('  betas NaN in both: %d\n', result.comparison.both_nan_count);
    fprintf('  betas NaN in only one: %d\n', result.comparison.nan_mismatch_count);
    fprintf('  max abs error: %.6g\n', result.comparison.max_abs_error);
    fprintf('  rmse: %.6g\n', result.comparison.rmse);
end
end
