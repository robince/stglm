function summary = compare_real_apply_reformulations(data_source, opts)
% compare_real_apply_reformulations
% Benchmark apply-side reformulations on the real processes_session.mat
% dataset without revisiting the QR/Cholesky factorization comparison.
%
% The key identity tested here is:
%   V'Y = C'Y - XC' * (A'Y)
% where XC solves A * XC ≈ C.
%
% That lets us replace the large dense product V'Y with:
%   1. fixed precomputes C'Y and X'Y
%   2. cheap per-permutation class sums over C'Y
%   3. a small XC' * A'Y multiply
%
% Benchmarked variants:
%   - full_chol_dense_apply
%   - full_chol_reduced_apply
%   - full_chol_estimator_apply
%   - projected_chol_dense_apply
%   - projected_chol_reduced_apply
%   - projected_chol_estimator_apply
%
% Inputs:
%   data_source : optional path to a .mat file with X, C, Y, labels, or a
%                 struct already containing those fields.
%   opts        : struct with optional fields:
%       rank_tol
%       n_timing_runs
%       n_perms
%       permutation_seed
%       voxel_chunk_size

if nargin < 1 || isempty(data_source)
    data_source = default_data_path();
end
if nargin < 2
    opts = struct();
end
opts = normalize_opts(opts);

[input_data, data_label] = load_input_data(data_source);

X = double(input_data.X);
C = double(input_data.C);
Y = double(input_data.Y);
labels = int32(input_data.labels(:));

[t, p] = size(X);
[tc, n] = size(C);
[ty, v] = size(Y);
if tc ~= t || ty ~= t
    error('compare_real_apply_reformulations:shapeMismatch', ...
        'Expected X, C, and Y to share the same row count.');
end

n_classes = double(max(labels)) + 1;
label_idx = double(labels) + 1;
voxel_chunk_size = resolve_voxel_chunk_size(opts.voxel_chunk_size, v);

fprintf('=== Real Apply Reformulation Comparison ===\n');
fprintf('  data:    %s\n', data_label);
fprintf('  shape:   T=%d, p=%d, N=%d, K=%d, V=%d\n', t, p, n, n_classes, v);
fprintf('  runs:    %d observed timing runs\n', opts.n_timing_runs);
fprintf('  perms:   %d permutation runs\n', opts.n_perms);
fprintf('  chunk:   %d voxels per apply/precompute chunk\n\n', voxel_chunk_size);

full_cache = struct();
tic_full = tic;
full_cache.XTY = zeros(p, v);
full_cache.CTY = zeros(n, v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_chunk = Y(:, idx);
    full_cache.XTY(:, idx) = X' * y_chunk;
    full_cache.CTY(:, idx) = C' * y_chunk;
end
full_cache.prepare_time = toc(tic_full);

projected_cache = prepare_projected_cache(X, C, Y, voxel_chunk_size);

fprintf('--- Fixed Precompute ---\n');
fprintf('  full cache:       %.3f s  (X''Y, C''Y)\n', full_cache.prepare_time);
fprintf('  projected cache:  %.3f s  (Qx, C_res, C_res''Y_res)\n\n', ...
    projected_cache.prepare_time);

observed = struct();
observed.full_dense = benchmark_observed(@() run_full_variant(X, C, Y, full_cache, labels, n_classes, opts.rank_tol, false, voxel_chunk_size), opts.n_timing_runs);
observed.full_reduced = benchmark_observed(@() run_full_variant(X, C, Y, full_cache, labels, n_classes, opts.rank_tol, true, voxel_chunk_size), opts.n_timing_runs);
observed.full_estimator = benchmark_observed(@() run_full_estimator_variant(X, C, Y, labels, n_classes, opts.rank_tol, voxel_chunk_size), opts.n_timing_runs);
observed.projected_dense = benchmark_observed(@() run_projected_variant(projected_cache, Y, labels, n_classes, opts.rank_tol, false, voxel_chunk_size), opts.n_timing_runs);
observed.projected_reduced = benchmark_observed(@() run_projected_variant(projected_cache, Y, labels, n_classes, opts.rank_tol, true, voxel_chunk_size), opts.n_timing_runs);
observed.projected_estimator = benchmark_observed(@() run_projected_estimator_variant(projected_cache, Y, labels, n_classes, opts.rank_tol, voxel_chunk_size), opts.n_timing_runs);

fprintf('--- Observed Fit ---\n');
print_variant('full_chol_dense_apply', observed.full_dense);
print_variant('full_chol_reduced_apply', observed.full_reduced);
print_variant('full_chol_estimator_apply', observed.full_estimator);
print_variant('projected_chol_dense_apply', observed.projected_dense);
print_variant('projected_chol_reduced_apply', observed.projected_reduced);
print_variant('projected_chol_estimator_apply', observed.projected_estimator);
fprintf('\n');

ref_betas_observed = observed.full_dense.betas;
fprintf('--- Observed Beta Comparison (vs full_chol_dense_apply) ---\n');
print_beta_compare('full_chol_dense_apply', compare_betas(observed.full_dense.betas, ref_betas_observed));
print_beta_compare('full_chol_reduced_apply', compare_betas(observed.full_reduced.betas, ref_betas_observed));
print_beta_compare('full_chol_estimator_apply', compare_betas(observed.full_estimator.betas, ref_betas_observed));
print_beta_compare('projected_chol_dense_apply', compare_betas(observed.projected_dense.betas, ref_betas_observed));
print_beta_compare('projected_chol_reduced_apply', compare_betas(observed.projected_reduced.betas, ref_betas_observed));
print_beta_compare('projected_chol_estimator_apply', compare_betas(observed.projected_estimator.betas, ref_betas_observed));
fprintf('\n');

rng(opts.permutation_seed);
perm_labelings = zeros(n, opts.n_perms, 'int32');
for pi = 1:opts.n_perms
    perm_labelings(:, pi) = labels(randperm(n));
end

permuted = struct();
permuted.full_dense = benchmark_permutations(@(perm_labels) run_full_variant(X, C, Y, full_cache, perm_labels, n_classes, opts.rank_tol, false, voxel_chunk_size), perm_labelings);
permuted.full_reduced = benchmark_permutations(@(perm_labels) run_full_variant(X, C, Y, full_cache, perm_labels, n_classes, opts.rank_tol, true, voxel_chunk_size), perm_labelings);
permuted.full_estimator = benchmark_permutations(@(perm_labels) run_full_estimator_variant(X, C, Y, perm_labels, n_classes, opts.rank_tol, voxel_chunk_size), perm_labelings);
permuted.projected_dense = benchmark_permutations(@(perm_labels) run_projected_variant(projected_cache, Y, perm_labels, n_classes, opts.rank_tol, false, voxel_chunk_size), perm_labelings);
permuted.projected_reduced = benchmark_permutations(@(perm_labels) run_projected_variant(projected_cache, Y, perm_labels, n_classes, opts.rank_tol, true, voxel_chunk_size), perm_labelings);
permuted.projected_estimator = benchmark_permutations(@(perm_labels) run_projected_estimator_variant(projected_cache, Y, perm_labels, n_classes, opts.rank_tol, voxel_chunk_size), perm_labelings);

fprintf('--- Permutations ---\n');
print_variant('full_chol_dense_apply', permuted.full_dense);
print_variant('full_chol_reduced_apply', permuted.full_reduced);
print_variant('full_chol_estimator_apply', permuted.full_estimator);
print_variant('projected_chol_dense_apply', permuted.projected_dense, projected_cache.prepare_time);
print_variant('projected_chol_reduced_apply', permuted.projected_reduced, projected_cache.prepare_time);
print_variant('projected_chol_estimator_apply', permuted.projected_estimator, projected_cache.prepare_time);
fprintf('\n');

ref_betas_perm = permuted.full_dense.last_betas;
fprintf('--- Last Permutation Beta Comparison (vs full_chol_dense_apply) ---\n');
print_beta_compare('full_chol_dense_apply', compare_betas(permuted.full_dense.last_betas, ref_betas_perm));
print_beta_compare('full_chol_reduced_apply', compare_betas(permuted.full_reduced.last_betas, ref_betas_perm));
print_beta_compare('full_chol_estimator_apply', compare_betas(permuted.full_estimator.last_betas, ref_betas_perm));
print_beta_compare('projected_chol_dense_apply', compare_betas(permuted.projected_dense.last_betas, ref_betas_perm));
print_beta_compare('projected_chol_reduced_apply', compare_betas(permuted.projected_reduced.last_betas, ref_betas_perm));
print_beta_compare('projected_chol_estimator_apply', compare_betas(permuted.projected_estimator.last_betas, ref_betas_perm));
fprintf('\n');

summary = struct();
summary.data_path = data_label;
summary.opts = opts;
summary.full_cache = full_cache;
summary.projected_cache = rmfield(projected_cache, {'Qx', 'C_res', 'CTY_res'});
summary.observed = observed;
summary.permuted = permuted;
end

function result = benchmark_observed(run_fn, n_runs)
runs = cell(n_runs, 1);
for i = 1:n_runs
    runs{i} = run_fn();
end
result = struct();
result.timings = summarize_timings(runs);
result.betas = runs{end}.betas;
result.diagnostics = runs{end}.diagnostics;
end

function result = benchmark_permutations(run_fn, perm_labelings)
n_perms = size(perm_labelings, 2);
runs = cell(n_perms, 1);
for pi = 1:n_perms
    runs{pi} = run_fn(perm_labelings(:, pi));
end
result = struct();
result.timings = summarize_timings(runs);
result.last_betas = runs{end}.betas;
result.last_diagnostics = runs{end}.diagnostics;
end

function run = run_full_variant(X, C, Y, cache, labels, n_classes, rank_tol, use_reduced_apply, voxel_chunk_size)
label_idx = double(labels(:)) + 1;

tic_build = tic;
S = build_class_sums(C, label_idx, n_classes);
t_build = toc(tic_build);

tic_setup = tic;
setup = setup_full_chol(X, S, C, rank_tol, size(X, 2), label_idx);
t_setup = toc(tic_setup);

tic_apply = tic;
if use_reduced_apply
    betas = apply_full_reduced(setup, cache, label_idx, n_classes, size(X, 2), voxel_chunk_size);
else
    betas = apply_full_dense(setup, Y, label_idx, size(X, 2), voxel_chunk_size);
end
t_apply = toc(tic_apply);

run = struct();
run.betas = betas;
run.diagnostics = setup.diagnostics;
run.timing = struct('build_s', t_build, 'setup', t_setup, 'apply', t_apply, 'total', t_build + t_setup + t_apply);
end

function run = run_full_estimator_variant(X, C, Y, labels, n_classes, rank_tol, voxel_chunk_size)
label_idx = double(labels(:)) + 1;

tic_build = tic;
S = build_class_sums(C, label_idx, n_classes);
t_build = toc(tic_build);

tic_setup = tic;
setup = setup_full_chol(X, S, C, rank_tol, size(X, 2), label_idx);
t_setup = toc(tic_setup);

tic_apply = tic;
betas = apply_full_estimator(setup, Y, label_idx, n_classes, size(X, 2), voxel_chunk_size);
t_apply = toc(tic_apply);

run = struct();
run.betas = betas;
run.diagnostics = setup.diagnostics;
run.timing = struct('build_s', t_build, 'setup', t_setup, 'apply', t_apply, 'total', t_build + t_setup + t_apply);
end

function run = run_projected_variant(projected_cache, Y, labels, n_classes, rank_tol, use_reduced_apply, voxel_chunk_size)
label_idx = double(labels(:)) + 1;

tic_build = tic;
S_res = build_class_sums(projected_cache.C_res, label_idx, n_classes);
t_build = toc(tic_build);

tic_setup = tic;
setup = setup_projected_chol(projected_cache.C_res, S_res, rank_tol, label_idx);
t_setup = toc(tic_setup);

tic_apply = tic;
if use_reduced_apply
    betas = apply_projected_reduced(setup, projected_cache, label_idx, n_classes, voxel_chunk_size);
else
    betas = apply_projected_dense(setup, Y, projected_cache.Qx, label_idx, voxel_chunk_size);
end
t_apply = toc(tic_apply);

run = struct();
run.betas = betas;
run.diagnostics = setup.diagnostics;
run.timing = struct('build_s', t_build, 'setup', t_setup, 'apply', t_apply, 'total', t_build + t_setup + t_apply);
end

function run = run_projected_estimator_variant(projected_cache, Y, labels, n_classes, rank_tol, voxel_chunk_size)
label_idx = double(labels(:)) + 1;

tic_build = tic;
S_res = build_class_sums(projected_cache.C_res, label_idx, n_classes);
t_build = toc(tic_build);

tic_setup = tic;
setup = setup_projected_chol(projected_cache.C_res, S_res, rank_tol, label_idx);
t_setup = toc(tic_setup);

tic_apply = tic;
betas = apply_projected_estimator(setup, Y, projected_cache.Qx, label_idx, n_classes, voxel_chunk_size);
t_apply = toc(tic_apply);

run = struct();
run.betas = betas;
run.diagnostics = setup.diagnostics;
run.timing = struct('build_s', t_build, 'setup', t_setup, 'apply', t_apply, 'total', t_build + t_setup + t_apply);
end

function setup = setup_full_chol(X, S, C, rank_tol, p, label_idx)
A = [X, S];
G = A' * A;
rhs_c = A' * C;
[L, chol_flag] = chol(G, 'lower');
if chol_flag ~= 0
    [Q, R] = qr(A, 0);
    coeff_c = R \ (Q' * C);
    solve_rhs = @(rhs) (R \ (Q' * rhs));
    solve_gram = @(rhs) (R \ (R' \ rhs));
    cond_est = rcond(R);
    note = 'qr_fallback';
else
    coeff_c = L' \ (L \ rhs_c);
    solve_rhs = @(rhs) (L' \ (L \ rhs));
    solve_gram = @(rhs) (L' \ (L \ rhs));
    cond_est = rcond(G);
    note = 'chol';
end
V = C - A * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, p, label_idx, rank_tol);
setup = struct();
setup.A = A;
setup.coeff_c = coeff_c;
setup.solve = solve_rhs;
setup.solve_gram = solve_gram;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.diagnostics = struct('rank', rank(A, rank_tol), 'rcond_estimate', cond_est, 'note', note);
end

function setup = setup_projected_chol(C_res, S_res, rank_tol, label_idx)
G = S_res' * S_res;
rhs_c = S_res' * C_res;
[L, chol_flag] = chol(G, 'lower');
if chol_flag ~= 0
    [Q, R] = qr(S_res, 0);
    coeff_c = R \ (Q' * C_res);
    solve_rhs = @(rhs) (R \ (Q' * rhs));
    solve_gram = @(rhs) (R \ (R' \ rhs));
    cond_est = rcond(R);
    note = 'qr_fallback';
else
    coeff_c = L' \ (L \ rhs_c);
    solve_rhs = @(rhs) (L' \ (L \ rhs));
    solve_gram = @(rhs) (L' \ (L \ rhs));
    cond_est = rcond(G);
    note = 'chol';
end
V = C_res - S_res * coeff_c;
[r, valid] = scalar_corrections(coeff_c, V, 0, label_idx, rank_tol);
setup = struct();
setup.S_res = S_res;
setup.coeff_c = coeff_c;
setup.solve = solve_rhs;
setup.solve_gram = solve_gram;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.diagnostics = struct('rank', rank(S_res, rank_tol), 'rcond_estimate', cond_est, 'note', note);
end

function betas = apply_full_dense(setup, Y, label_idx, p, voxel_chunk_size)
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_chunk = Y(:, idx);
    rhs_y = setup.A' * y_chunk;
    coeff_y = setup.solve(rhs_y);
    alpha_proj = coeff_y(p + (1:size(coeff_y, 1) - p), :);
    p_flat = setup.V' * y_chunk;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
end

function betas = apply_full_reduced(setup, cache, label_idx, n_classes, p, voxel_chunk_size)
v = size(cache.CTY, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    cty_chunk = cache.CTY(:, idx);
    STY = build_class_sum_rows(cty_chunk, label_idx, n_classes);
    ATY = [cache.XTY(:, idx); STY];
    coeff_y = setup.solve(ATY);
    alpha_proj = coeff_y(p + (1:n_classes), :);
    p_flat = cty_chunk - setup.coeff_c' * ATY;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
end

function betas = apply_full_estimator(setup, Y, label_idx, n_classes, p, voxel_chunk_size)
u_rows = class_estimator_rows(setup.solve_gram, setup.A', p, n_classes);
w = u_rows(label_idx, :) + setup.r .* (setup.V');
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    betas(:, idx) = w * Y(:, idx);
end
betas(~setup.valid, :) = NaN;
end

function betas = apply_projected_dense(setup, Y, Qx, label_idx, voxel_chunk_size)
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_res = residualize_with_q(Qx, Y(:, idx));
    rhs_y = setup.S_res' * y_res;
    alpha_proj = setup.solve(rhs_y);
    p_flat = setup.V' * y_res;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
end

function betas = apply_projected_reduced(setup, cache, label_idx, n_classes, voxel_chunk_size)
v = size(cache.CTY_res, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    cty_res_chunk = cache.CTY_res(:, idx);
    STY = build_class_sum_rows(cty_res_chunk, label_idx, n_classes);
    alpha_proj = setup.solve(STY);
    p_flat = cty_res_chunk - setup.coeff_c' * STY;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
end

function betas = apply_projected_estimator(setup, Y, Qx, label_idx, n_classes, voxel_chunk_size)
u_rows = class_estimator_rows(setup.solve_gram, setup.S_res', 0, n_classes);
w = u_rows(label_idx, :) + setup.r .* (setup.V');
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_res = residualize_with_q(Qx, Y(:, idx));
    betas(:, idx) = w * y_res;
end
betas(~setup.valid, :) = NaN;
end

function cache = prepare_projected_cache(X, C, Y, voxel_chunk_size)
tic_prepare = tic;
[Qx, ~] = qr(X, 0);
C_res = residualize_with_q(Qx, C);
CTY_res = zeros(size(C, 2), size(Y, 2));
for chunk = chunk_ranges(size(Y, 2), voxel_chunk_size)
    idx = chunk{1};
    y_res = residualize_with_q(Qx, Y(:, idx));
    CTY_res(:, idx) = C_res' * y_res;
end
cache = struct();
cache.Qx = Qx;
cache.C_res = C_res;
cache.CTY_res = CTY_res;
cache.prepare_time = toc(tic_prepare);
end

function S = build_class_sums(C, label_idx, n_classes)
n = size(C, 2);
selector = sparse(1:n, label_idx, 1, n, n_classes);
S = C * selector;
end

function rowsum = build_class_sum_rows(trial_by_voxel, label_idx, n_classes)
n = size(trial_by_voxel, 1);
selector = sparse(1:n, label_idx, 1, n, n_classes);
rowsum = selector' * trial_by_voxel;
end

function residual = residualize_with_q(Q, rhs)
residual = rhs - Q * (Q' * rhs);
end

function u_rows = class_estimator_rows(solve_gram, design_t, p, n_classes)
q = size(design_t, 1);
rhs = zeros(q, n_classes);
rhs(p + (1:n_classes), :) = eye(n_classes);
z = solve_gram(rhs);
u_rows = z' * design_t;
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

function comparison = compare_betas(betas, reference)
delta = betas - reference;
valid = all(isfinite(betas), 2) & all(isfinite(reference), 2);
betas_valid = betas(valid, :);
ref_valid = reference(valid, :);
delta_valid = betas_valid - ref_valid;
comparison = struct();
comparison.max_abs_error = max(abs(delta_valid), [], 'all');
comparison.rmse = sqrt(mean(delta_valid .^ 2, 'all'));
comparison.correlation = corr(betas_valid(:), ref_valid(:));
end

function timings = summarize_timings(runs)
build_s = cellfun(@(s) s.timing.build_s, runs);
setup = cellfun(@(s) s.timing.setup, runs);
apply = cellfun(@(s) s.timing.apply, runs);
total = cellfun(@(s) s.timing.total, runs);
timings = struct( ...
    'build_s_mean', mean(build_s), 'build_s_std', std(build_s), ...
    'setup_mean', mean(setup), 'setup_std', std(setup), ...
    'apply_mean', mean(apply), 'apply_std', std(apply), ...
    'total_mean', mean(total), 'total_std', std(total));
end

function print_variant(name, result, prepare_time)
if nargin < 3
    prepare_time = 0;
end
fprintf('  %-26s prepare %.3f s  total %.3f ± %.3f s  [build S %.3f, setup %.3f, apply %.3f]\n', ...
    name, prepare_time, ...
    result.timings.total_mean, result.timings.total_std, ...
    result.timings.build_s_mean, result.timings.setup_mean, result.timings.apply_mean);
end

function print_beta_compare(name, cmp)
fprintf('  %-26s max|Δ| %.3e  RMSE %.3e  corr %.10f\n', ...
    name, cmp.max_abs_error, cmp.rmse, cmp.correlation);
end

function validate_input(data, data_label)
required = {'X', 'C', 'Y', 'labels'};
for i = 1:numel(required)
    if ~isfield(data, required{i})
        error('compare_real_apply_reformulations:missingField', ...
            'Field "%s" was not found in %s.', required{i}, data_label);
    end
end
end

function opts = normalize_opts(opts)
opts = set_default(opts, 'rank_tol', 1e-10);
opts = set_default(opts, 'n_timing_runs', 3);
opts = set_default(opts, 'n_perms', 10);
opts = set_default(opts, 'permutation_seed', 42);
opts = set_default(opts, 'voxel_chunk_size', 8192);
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
    error('compare_real_apply_reformulations:missingDefaultData', ...
        'STGLM_REAL_DATA_PATH=%s does not exist. Provide data_source explicitly or point STGLM_REAL_DATA_PATH at a valid .mat file.', ...
        candidate);
end
error('compare_real_apply_reformulations:missingDefaultData', ...
    'Provide data_source explicitly or set STGLM_REAL_DATA_PATH to a valid .mat file.');
end

function [data, data_label] = load_input_data(data_source)
if isstruct(data_source)
    data = data_source;
    data_label = '[in-memory struct]';
else
    data_label = char(data_source);
    data = load(data_label, 'X', 'C', 'Y', 'labels');
end
validate_input(data, data_label);
end

function chunk_size = resolve_voxel_chunk_size(requested_chunk_size, voxel_count)
if isempty(requested_chunk_size) || ~isfinite(requested_chunk_size) || requested_chunk_size <= 0
    chunk_size = voxel_count;
else
    chunk_size = min(voxel_count, max(1, floor(double(requested_chunk_size))));
end
end

function ranges = chunk_ranges(total_count, chunk_size)
starts = 1:chunk_size:total_count;
ranges = cell(numel(starts), 1);
for i = 1:numel(starts)
    first_col = starts(i);
    last_col = min(total_count, first_col + chunk_size - 1);
    ranges{i} = first_col:last_col;
end
end
