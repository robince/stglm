function diag = stglm_load_permutation_diagnostics(filename)
%STGLM_LOAD_PERMUTATION_DIAGNOSTICS Load permutation status sidecar rows.

[mapped, info] = stglm_npy_mmap(filename, 'r');
if numel(info.raw_shape) ~= 2 || info.raw_shape(2) ~= 5
    error('stglm_load_permutation_diagnostics:shape', ...
        'Expected diagnostics sidecar shape (m, 5), got [%s].', num2str(info.raw_shape));
end

rows = mapped';
diag = repmat(struct( ...
    'status', 0, ...
    'invalid_trial_count', uint64(0), ...
    'rank', uint64(0), ...
    'rcond_estimate', NaN, ...
    'class_count', uint64(0)), 1, size(rows, 1));

for idx = 1:size(rows, 1)
    diag(idx).status = rows(idx, 1);
    diag(idx).invalid_trial_count = uint64(rows(idx, 2));
    diag(idx).rank = uint64(rows(idx, 3));
    diag(idx).rcond_estimate = rows(idx, 4);
    diag(idx).class_count = uint64(rows(idx, 5));
end
