function summary = compare_real_solve_formulations(data_path, opts)
% compare_real_solve_formulations
% Benchmark alternative solve formulations for the class-aware LSS setup on
% real session data loaded from processes_session.mat.
%
% This companion benchmark focuses on the stglm-style dense linear algebra:
%   1. build class sums S from labels
%   2. solve the shared class-aware least-squares problem
%   3. form V, scalar corrections r, and apply to Y
%
% Formulations compared:
%   - full_pivoted_qr
%   - full_qr
%   - full_chol
%   - projected_pivoted_qr
%   - projected_chol
%
% Inputs:
%   data_path : optional path to a .mat file with X, C, Y, labels
%   opts      : struct with optional fields:
%       rank_tol
%       n_timing_runs
%       n_perms
%       permutation_seed
%       run_permutations
%
% The input is expected to contain:
%   X      (T x p)
%   C      (T x N)      single-basis per-trial design
%   Y      (T x V)
%   labels (N x 1) int32, 0-based

if nargin < 1 || isempty(data_path)
    data_path = default_data_path();
end
if nargin < 2
    opts = struct();
end
opts = normalize_opts(opts);

input_data = load(data_path, 'X', 'C', 'Y', 'labels');
validate_input(input_data, data_path);

X = double(input_data.X);
C = double(input_data.C);
Y = double(input_data.Y);
labels = int32(input_data.labels(:));

[t, p] = size(X);
[tc, n] = size(C);
[ty, v] = size(Y);
if tc ~= t || ty ~= t
    error('compare_real_solve_formulations:shapeMismatch', ...
        'Expected X, C, and Y to share the same row count.');
end

n_classes = double(max(labels)) + 1;
label_idx = double(labels) + 1;
if any(label_idx < 1) || any(label_idx > n_classes)
    error('compare_real_solve_formulations:labelRange', ...
        'labels must be 0-based and lie in 0..%d.', n_classes - 1);
end

support_cache = build_support_cache(C, opts.c_support_tol);

fprintf('=== Real Solve Formulation Comparison ===\n');
fprintf('  data:    %s\n', data_path);
fprintf('  shape:   T=%d, p=%d, N=%d, K=%d, V=%d\n', t, p, n, n_classes, v);
fprintf('  support: %.1f nnz/trial on average (%.3f%% dense, tol=%.1e)\n', ...
    support_cache.mean_nnz_per_trial, ...
    100 * support_cache.density, ...
    opts.c_support_tol);
fprintf('  runs:    %d observed timing runs\n', opts.n_timing_runs);
fprintf('  perms:   %d permutation runs\n\n', opts.n_perms);

projected_cache = prepare_projected_cache(X, C, Y);
formulations = build_formulations(projected_cache);
builder_bench = benchmark_class_sum_builders(C, support_cache, labels, n_classes, opts);

fprintf('--- Class Sum Builders ---\n');
fprintf('  observed:\n');
for i = 1:numel(builder_bench.observed)
    entry = builder_bench.observed{i};
    fprintf('    %-18s %.4f ± %.4f s  max|ΔS| %.3e  RMSE %.3e\n', ...
        entry.name, entry.time_mean, entry.time_std, entry.max_abs_error, entry.rmse);
end
fprintf('  permutations:\n');
for i = 1:numel(builder_bench.permutations)
    entry = builder_bench.permutations{i};
    fprintf('    %-18s %.4f ± %.4f s  max|ΔS| %.3e  RMSE %.3e\n', ...
        entry.name, entry.time_mean, entry.time_std, entry.max_abs_error, entry.rmse);
end
fprintf('\n');

observed = cell(numel(formulations), 1);
permuted = cell(numel(formulations), 1);

ref_betas_observed = [];
ref_betas_last_perm = [];

fprintf('--- Observed Fit ---\n');
for fi = 1:numel(formulations)
    formulation = formulations(fi);
    observed{fi} = benchmark_observed(formulation, X, C, Y, labels, n_classes, opts);
    fprintf('  %-22s total %.3f ± %.3f s  [build S %.3f, setup %.3f, apply %.3f]\n', ...
        formulation.name, ...
        observed{fi}.timings.total_mean, observed{fi}.timings.total_std, ...
        observed{fi}.timings.build_s_mean, ...
        observed{fi}.timings.setup_mean, ...
        observed{fi}.timings.apply_mean);
    if formulation.is_reference
        ref_betas_observed = observed{fi}.betas;
    end
end
fprintf('\n');

fprintf('--- Observed Beta Comparison (vs full_pivoted_qr) ---\n');
for fi = 1:numel(formulations)
    observed{fi}.comparison = compare_betas(observed{fi}.betas, ref_betas_observed);
    fprintf('  %-22s max|Δ| %.3e  RMSE %.3e  corr %.10f\n', ...
        formulations(fi).name, ...
        observed{fi}.comparison.max_abs_error, ...
        observed{fi}.comparison.rmse, ...
        observed{fi}.comparison.correlation);
end
fprintf('\n');

perm_indices = [];
perm_labelings = [];
if opts.run_permutations
    rng(opts.permutation_seed);
    perm_indices = zeros(n, opts.n_perms);
    for pi = 1:opts.n_perms
        perm_indices(:, pi) = randperm(n)';
    end
    perm_labelings = int32(labels(perm_indices));

    fprintf('--- Permutations ---\n');
    for fi = 1:numel(formulations)
        formulation = formulations(fi);
        permuted{fi} = benchmark_permutations(formulation, X, C, Y, perm_labelings, n_classes, opts);
        fprintf('  %-22s prepare %.3f s  per-perm %.3f ± %.3f s\n', ...
            formulation.name, ...
            formulation.prepare_time, ...
            permuted{fi}.timings.total_mean, ...
            permuted{fi}.timings.total_std);
        if formulation.is_reference
            ref_betas_last_perm = permuted{fi}.last_betas;
        end
    end
    fprintf('\n');

    fprintf('--- Last Permutation Beta Comparison (vs full_pivoted_qr) ---\n');
    for fi = 1:numel(formulations)
        permuted{fi}.comparison = compare_betas(permuted{fi}.last_betas, ref_betas_last_perm);
        fprintf('  %-22s max|Δ| %.3e  RMSE %.3e  corr %.10f\n', ...
            formulations(fi).name, ...
            permuted{fi}.comparison.max_abs_error, ...
            permuted{fi}.comparison.rmse, ...
            permuted{fi}.comparison.correlation);
    end
    fprintf('\n');
end

summary = struct();
summary.data_path = data_path;
summary.opts = opts;
summary.shape = struct('timepoints', t, 'nuisance_count', p, 'trial_count', n, ...
    'class_count', n_classes, 'voxel_count', v);
summary.formulations = formulations;
summary.class_sum_builders = builder_bench;
summary.observed = observed;
summary.permuted = permuted;
summary.permutation_indices = perm_indices;
end

function result = benchmark_observed(formulation, X, C, Y, labels, n_classes, opts)
run_results = cell(opts.n_timing_runs, 1);
for run_idx = 1:opts.n_timing_runs
    run_results{run_idx} = fit_formulation(formulation, X, C, Y, labels, n_classes, opts.rank_tol);
end

result = struct();
result.timings = summarize_timing(run_results);
result.diagnostics = run_results{end}.diagnostics;
result.betas = run_results{end}.betas;
end

function result = benchmark_permutations(formulation, X, C, Y, perm_labelings, n_classes, opts)
n_perms = size(perm_labelings, 2);
run_results = cell(n_perms, 1);
for pi = 1:n_perms
    run_results{pi} = fit_formulation( ...
        formulation, X, C, Y, perm_labelings(:, pi), n_classes, opts.rank_tol);
end

result = struct();
result.timings = summarize_timing(run_results);
result.last_betas = run_results{end}.betas;
result.last_diagnostics = run_results{end}.diagnostics;
end

function result = fit_formulation(formulation, X, C, Y, labels, n_classes, rank_tol)
label_idx = double(labels(:)) + 1;
p = size(X, 2);
n = numel(labels);

tic_build = tic;
S = build_class_sums(C, label_idx, n_classes);
t_build = toc(tic_build);

switch formulation.kind
    case 'full_pivoted_qr'
        setup = setup_full_pivoted_qr(X, S, C, rank_tol, p, label_idx);
        tic_apply = tic;
        coeff_y = zeros(size(setup.A, 2), size(Y, 2));
        coeff_y(setup.pivot, :) = setup.R \ (setup.Q' * Y);
        alpha_proj = coeff_y(p + (1:n_classes), :);
        p_flat = setup.V' * Y;
        betas = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
        t_apply = toc(tic_apply);

    case 'full_qr'
        setup = setup_full_qr(X, S, C, rank_tol, p, label_idx);
        tic_apply = tic;
        coeff_y = setup.R \ (setup.Q' * Y);
        alpha_proj = coeff_y(p + (1:n_classes), :);
        p_flat = setup.V' * Y;
        betas = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
        t_apply = toc(tic_apply);

    case 'full_chol'
        setup = setup_full_chol(X, S, C, rank_tol, p, label_idx);
        tic_apply = tic;
        rhs_y = setup.A' * Y;
        coeff_y = setup.solve(rhs_y);
        alpha_proj = coeff_y(p + (1:n_classes), :);
        p_flat = setup.V' * Y;
        betas = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
        t_apply = toc(tic_apply);

    case 'projected_pivoted_qr'
        setup = setup_projected_pivoted_qr(formulation.projected, S, rank_tol, label_idx);
        tic_apply = tic;
        coeff_y = zeros(size(setup.S_res, 2), size(formulation.projected.Y_res, 2));
        coeff_y(setup.pivot, :) = setup.R \ (setup.Q' * formulation.projected.Y_res);
        alpha_proj = coeff_y(1:n_classes, :);
        p_flat = setup.V' * formulation.projected.Y_res;
        betas = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
        t_apply = toc(tic_apply);

    case 'projected_chol'
        setup = setup_projected_chol(formulation.projected, S, rank_tol, label_idx);
        tic_apply = tic;
        rhs_y = setup.S_res' * formulation.projected.Y_res;
        alpha_proj = setup.solve(rhs_y);
        p_flat = setup.V' * formulation.projected.Y_res;
        betas = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
        t_apply = toc(tic_apply);

    otherwise
        error('compare_real_solve_formulations:unknownFormulation', ...
            'Unknown formulation "%s".', formulation.kind);
end

result = struct();
result.timing = struct( ...
    'build_s', t_build, ...
    'setup', setup.timing.setup, ...
    'apply', t_apply, ...
    'total', t_build + setup.timing.setup + t_apply);
result.diagnostics = setup.diagnostics;
result.betas = betas;
result.r = setup.r;
result.valid = setup.valid;
result.label_count = n;
end

function setup = setup_full_pivoted_qr(X, S, C, rank_tol, p, label_idx)
tic_setup = tic;
A = [X, S];
[Q, R, pivot] = qr(A, 'econ', 'vector');
coeff_c = zeros(size(A, 2), size(C, 2));
coeff_c(pivot, :) = R \ (Q' * C);
V = C - A * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, p, label_idx, rank_tol);
setup = struct();
setup.A = A;
setup.Q = Q;
setup.R = R;
setup.pivot = pivot;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.timing = struct('setup', toc(tic_setup));
setup.diagnostics = qr_diagnostics(R, rank_tol);
end

function setup = setup_full_qr(X, S, C, rank_tol, p, label_idx)
tic_setup = tic;
A = [X, S];
[Q, R] = qr(A, 0);
coeff_c = R \ (Q' * C);
V = C - A * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, p, label_idx, rank_tol);
setup = struct();
setup.Q = Q;
setup.R = R;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.timing = struct('setup', toc(tic_setup));
setup.diagnostics = qr_diagnostics(R, rank_tol);
end

function setup = setup_full_chol(X, S, C, rank_tol, p, label_idx)
tic_setup = tic;
A = [X, S];
G = A' * A;
rhs_c = A' * C;
[L, chol_flag] = chol(G, 'lower');
if chol_flag ~= 0
    [Q, R] = qr(A, 0);
    coeff_c = R \ (Q' * C);
    solve_rhs = @(rhs) (R \ (Q' * rhs));
    method_note = 'qr_fallback';
    cond_est = rcond(R);
else
    coeff_c = L' \ (L \ rhs_c);
    solve_rhs = @(rhs) (L' \ (L \ rhs));
    method_note = 'chol';
    cond_est = rcond(G);
end
V = C - A * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, p, label_idx, rank_tol);
setup = struct();
setup.A = A;
setup.solve = solve_rhs;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.timing = struct('setup', toc(tic_setup));
setup.diagnostics = struct( ...
    'rank', rank(A, rank_tol), ...
    'rcond_estimate', cond_est, ...
    'note', method_note);
end

function setup = setup_projected_pivoted_qr(projected, S, rank_tol, label_idx)
tic_setup = tic;
S_res = residualize_with_q(projected.Qx, S);
[Q, R, pivot] = qr(S_res, 'econ', 'vector');
coeff_c = zeros(size(S_res, 2), size(projected.C_res, 2));
coeff_c(pivot, :) = R \ (Q' * projected.C_res);
V = projected.C_res - S_res * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, 0, label_idx, rank_tol);
setup = struct();
setup.S_res = S_res;
setup.Q = Q;
setup.R = R;
setup.pivot = pivot;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.timing = struct('setup', toc(tic_setup));
setup.diagnostics = qr_diagnostics(R, rank_tol);
end

function setup = setup_projected_chol(projected, S, rank_tol, label_idx)
tic_setup = tic;
S_res = residualize_with_q(projected.Qx, S);
G = S_res' * S_res;
rhs_c = S_res' * projected.C_res;
[L, chol_flag] = chol(G, 'lower');
if chol_flag ~= 0
    [Q, R] = qr(S_res, 0);
    coeff_c = R \ (Q' * projected.C_res);
    solve_rhs = @(rhs) (R \ (Q' * rhs));
    method_note = 'qr_fallback';
    cond_est = rcond(R);
else
    coeff_c = L' \ (L \ rhs_c);
    solve_rhs = @(rhs) (L' \ (L \ rhs));
    method_note = 'chol';
    cond_est = rcond(G);
end
V = projected.C_res - S_res * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, 0, label_idx, rank_tol);
setup = struct();
setup.S_res = S_res;
setup.solve = solve_rhs;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.timing = struct('setup', toc(tic_setup));
setup.diagnostics = struct( ...
    'rank', rank(S_res, rank_tol), ...
    'rcond_estimate', cond_est, ...
    'note', method_note);
end

function projected = prepare_projected_cache(X, C, Y)
tic_prepare = tic;
[Qx, ~] = qr(X, 0);
projected = struct();
projected.Qx = Qx;
projected.C_res = residualize_with_q(Qx, C);
projected.Y_res = residualize_with_q(Qx, Y);
projected.prepare_time = toc(tic_prepare);
end

function formulations = build_formulations(projected_cache)
formulations = [ ...
    struct('name', 'full_pivoted_qr',      'kind', 'full_pivoted_qr',      'is_reference', true,  'prepare_time', 0,                          'projected', []), ...
    struct('name', 'full_qr',              'kind', 'full_qr',              'is_reference', false, 'prepare_time', 0,                          'projected', []), ...
    struct('name', 'full_chol',            'kind', 'full_chol',            'is_reference', false, 'prepare_time', 0,                          'projected', []), ...
    struct('name', 'projected_pivoted_qr', 'kind', 'projected_pivoted_qr', 'is_reference', false, 'prepare_time', projected_cache.prepare_time, 'projected', projected_cache), ...
    struct('name', 'projected_chol',       'kind', 'projected_chol',       'is_reference', false, 'prepare_time', projected_cache.prepare_time, 'projected', projected_cache) ...
];
end

function benchmark = benchmark_class_sum_builders(C, support_cache, labels, n_classes, opts)
observed_builders = build_builder_specs(C, support_cache);
observed_result = benchmark_builders(observed_builders, labels, n_classes, opts.n_timing_runs);

rng(opts.permutation_seed);
n = numel(labels);
perm_labelings = zeros(n, opts.n_perms, 'int32');
for pi = 1:opts.n_perms
    perm_labelings(:, pi) = labels(randperm(n));
end

perm_result = benchmark_builders_on_permutations(observed_builders, perm_labelings, n_classes);
benchmark = struct('observed', {observed_result}, 'permutations', {perm_result});
end

function builders = build_builder_specs(C, support_cache)
builders = [ ...
    struct('name', 'dense_selector', 'build', @(label_idx, n_classes) build_class_sums(C, label_idx, n_classes)), ...
    struct('name', 'sparse_matrix', 'build', @(label_idx, n_classes) build_class_sums_sparse_matrix(support_cache.C_sparse, label_idx, n_classes)), ...
    struct('name', 'support_scatter', 'build', @(label_idx, n_classes) build_class_sums_support_scatter(support_cache, label_idx, n_classes)) ...
];
end

function result = benchmark_builders(builders, labels, n_classes, n_runs)
label_idx = double(labels(:)) + 1;
reference = [];
entries = cell(numel(builders), 1);
for bi = 1:numel(builders)
    timings = zeros(n_runs, 1);
    last_s = [];
    for run_idx = 1:n_runs
        tic_build = tic;
        last_s = builders(bi).build(label_idx, n_classes);
        timings(run_idx) = toc(tic_build);
    end
    if isempty(reference)
        reference = last_s;
    end
    entries{bi} = struct( ...
        'name', builders(bi).name, ...
        'time_mean', mean(timings), ...
        'time_std', std(timings), ...
        'max_abs_error', max(abs(last_s - reference), [], 'all'), ...
        'rmse', sqrt(mean((last_s - reference) .^ 2, 'all')));
end
result = entries;
end

function result = benchmark_builders_on_permutations(builders, perm_labelings, n_classes)
n_builders = numel(builders);
n_perms = size(perm_labelings, 2);
entries = cell(n_builders, 1);
reference_last = [];

for bi = 1:n_builders
    timings = zeros(n_perms, 1);
    last_s = [];
    for pi = 1:n_perms
        label_idx = double(perm_labelings(:, pi)) + 1;
        tic_build = tic;
        last_s = builders(bi).build(label_idx, n_classes);
        timings(pi) = toc(tic_build);
    end
    if isempty(reference_last)
        reference_last = last_s;
    end
    entries{bi} = struct( ...
        'name', builders(bi).name, ...
        'time_mean', mean(timings), ...
        'time_std', std(timings), ...
        'max_abs_error', max(abs(last_s - reference_last), [], 'all'), ...
        'rmse', sqrt(mean((last_s - reference_last) .^ 2, 'all')));
end
result = entries;
end

function S = build_class_sums(C, label_idx, n_classes)
n = size(C, 2);
selector = sparse(1:n, label_idx, 1, n, n_classes);
S = C * selector;
end

function S = build_class_sums_sparse_matrix(C_sparse, label_idx, n_classes)
n = size(C_sparse, 2);
selector = sparse(1:n, label_idx, 1, n, n_classes);
S = full(C_sparse * selector);
end

function S = build_class_sums_support_scatter(support_cache, label_idx, n_classes)
S = zeros(support_cache.timepoints, n_classes);
for trial = 1:support_cache.trial_count
    class_idx = label_idx(trial);
    rows = support_cache.rows{trial};
    if isempty(rows)
        continue;
    end
    S(rows, class_idx) = S(rows, class_idx) + support_cache.values{trial};
end
end

function residual = residualize_with_q(Q, rhs)
residual = rhs - Q * (Q' * rhs);
end

function [r, valid] = scalar_corrections(coeff_c, V, p, label_idx, rank_tol)
n = numel(label_idx);
trial_cols = (1:n)';
class_rows = p + label_idx(:);
uc = coeff_c(sub2ind(size(coeff_c), class_rows, trial_cols));
gram = sum(V .* V, 1)';
pivot_floor = max(rank_tol * max(gram, 1), eps(class(gram)));
valid = gram > pivot_floor;
r = nan(n, 1);
r(valid) = (1 - uc(valid)) ./ gram(valid);
end

function betas = assemble_betas(alpha_proj, label_idx, r, p_flat)
alpha_by_trial = alpha_proj(label_idx, :);
betas = alpha_by_trial + r .* p_flat;
betas(~isfinite(r), :) = NaN;
end

function diagnostics = qr_diagnostics(R, rank_tol)
diag_abs = abs(diag(R));
if isempty(diag_abs)
    diagnostics = struct('rank', 0, 'rcond_estimate', NaN, 'note', '');
    return;
end
threshold = max(diag_abs) * rank_tol;
diagnostics = struct( ...
    'rank', sum(diag_abs > threshold), ...
    'rcond_estimate', rcond(R), ...
    'note', '');
end

function comparison = compare_betas(betas, reference)
delta = betas - reference;
valid = all(isfinite(betas), 2) & all(isfinite(reference), 2);
if ~any(valid)
    comparison = struct('max_abs_error', NaN, 'rmse', NaN, 'correlation', NaN);
    return;
end

betas_valid = betas(valid, :);
ref_valid = reference(valid, :);
delta_valid = betas_valid - ref_valid;
comparison = struct();
comparison.max_abs_error = max(abs(delta_valid), [], 'all');
comparison.rmse = sqrt(mean(delta_valid .^ 2, 'all'));
comparison.correlation = corr(betas_valid(:), ref_valid(:));
end

function timings = summarize_timing(run_results)
build_s = cellfun(@(s) s.timing.build_s, run_results);
setup = cellfun(@(s) s.timing.setup, run_results);
apply = cellfun(@(s) s.timing.apply, run_results);
total = cellfun(@(s) s.timing.total, run_results);

timings = struct( ...
    'build_s_mean', mean(build_s), ...
    'build_s_std', std(build_s), ...
    'setup_mean', mean(setup), ...
    'setup_std', std(setup), ...
    'apply_mean', mean(apply), ...
    'apply_std', std(apply), ...
    'total_mean', mean(total), ...
    'total_std', std(total));
end

function validate_input(data, data_path)
required = {'X', 'C', 'Y', 'labels'};
for i = 1:numel(required)
    if ~isfield(data, required{i})
        error('compare_real_solve_formulations:missingField', ...
            'Field "%s" was not found in %s.', required{i}, data_path);
    end
end
end

function opts = normalize_opts(opts)
opts = set_default(opts, 'rank_tol', 1e-10);
opts = set_default(opts, 'n_timing_runs', 3);
opts = set_default(opts, 'n_perms', 10);
opts = set_default(opts, 'permutation_seed', 42);
opts = set_default(opts, 'run_permutations', true);
opts = set_default(opts, 'c_support_tol', 0);
end

function opts = set_default(opts, field_name, default_value)
if ~isfield(opts, field_name)
    opts.(field_name) = default_value;
end
end

function data_path = default_data_path()
candidate = getenv('STGLM_REAL_DATA_PATH');
if ~isempty(candidate)
    if isfile(candidate)
        data_path = candidate;
        return;
    end
    error('compare_real_solve_formulations:missingDefaultData', ...
        'STGLM_REAL_DATA_PATH=%s does not exist. Provide data_path explicitly or point STGLM_REAL_DATA_PATH at a valid .mat file.', ...
        candidate);
end
error('compare_real_solve_formulations:missingDefaultData', ...
    'Provide data_path explicitly or set STGLM_REAL_DATA_PATH to a valid .mat file.');
end

function support_cache = build_support_cache(C, tol)
[t, n] = size(C);
rows = cell(n, 1);
values = cell(n, 1);
nnz_per_trial = zeros(n, 1);

for trial = 1:n
    col = C(:, trial);
    if tol > 0
        mask = abs(col) > tol;
    else
        mask = col ~= 0;
    end
    rows{trial} = find(mask);
    values{trial} = col(mask);
    nnz_per_trial(trial) = numel(rows{trial});
end

if tol > 0
    C_sparse = sparse(C .* (abs(C) > tol));
else
    C_sparse = sparse(C);
end

support_cache = struct();
support_cache.timepoints = t;
support_cache.trial_count = n;
support_cache.rows = rows;
support_cache.values = values;
support_cache.nnz_per_trial = nnz_per_trial;
support_cache.mean_nnz_per_trial = mean(nnz_per_trial);
support_cache.density = mean(nnz_per_trial) / t;
support_cache.C_sparse = C_sparse;
end
