function compare_real_setup_backends(data_path, opts)
% compare_real_setup_backends
%
% Benchmark setup backends for the fully reduced apply formulation on a
% real saved dataset containing X, C, Y, labels.
%
% Variants:
%   - pinv(A)
%   - pivoted QR
%   - unpivoted QR
%   - normal equations + Cholesky
%
% The reduced apply is held fixed for all MATLAB variants so this isolates
% setup-side differences. Rust/MEX timings are reported as references.

if nargin < 1 || isempty(data_path)
    data_path = default_data_path();
end
if nargin < 2
    opts = struct();
end
opts = normalize_opts(opts);

[data, data_label] = load_input_data(data_path);
X = double(data.X);
C = double(data.C);
Y = double(data.Y);
labels0 = int32(data.labels(:));
labels1 = double(labels0) + 1;

[t, p] = size(X);
n = size(C, 2);
v = size(Y, 2);
k = max(labels1);

fprintf('=== Real Setup Backend Comparison ===\n');
fprintf('  data:    %s\n', data_label);
fprintf('  shape:   T=%d, p=%d, N=%d, K=%d, V=%d\n', t, p, n, k, v);
fprintf('  runs:    %d observed timing runs\n', opts.n_timing_runs);
fprintf('  perms:   %d permutation runs\n\n', opts.n_perms);

fprintf('--- Fixed Precompute ---\n');
tic_prepare = tic;
cache = prepare_full_cache(X, C, Y, opts.voxel_chunk_size);
t_prepare = toc(tic_prepare);
fprintf('  cache: %.3f s  (X''Y, C''Y)\n\n', t_prepare);

variants = {
    struct('name', 'pinv', 'fn', @setup_full_pinv)
    struct('name', 'pivoted_qr', 'fn', @setup_full_pivoted_qr)
    struct('name', 'qr', 'fn', @setup_full_qr)
    struct('name', 'chol', 'fn', @setup_full_chol)
};

%% Rust reference timings
fprintf('--- Rust Reference ---\n');
have_rust = exist('stglm_fit', 'file') == 2 && exist('stglm_prepare_permutation_fit', 'file') == 2;
rust = struct();
if have_rust
    rust.observed_dense = time_rust_observed(X, C, labels0, Y, opts, false);
    rust.observed_reduced = time_rust_observed(X, C, labels0, Y, opts, true);
    rust.perm = time_rust_permutations(X, C, labels0, Y, opts);
    fprintf('  observed dense:   %.3f ± %.3f s\n', ...
        rust.observed_dense.mean, rust.observed_dense.std);
    fprintf('  observed reduced: %.3f ± %.3f s\n', ...
        rust.observed_reduced.mean, rust.observed_reduced.std);
    fprintf('  perms reduced:    %.3f ± %.3f s  (+ %.3f s prepare)\n\n', ...
        rust.perm.mean, rust.perm.std, rust.perm.prepare_time);
else
    fprintf('  Rust/MEX not available; skipping Rust reference timings.\n\n');
end

%% Observed
fprintf('--- Observed Fit ---\n');
observed_results = cell(numel(variants), 1);
for vi = 1:numel(variants)
    observed_results{vi} = benchmark_observed_variant( ...
        variants{vi}, X, C, Y, labels1, k, p, cache, opts);
    print_variant(variants{vi}.name, observed_results{vi}, t_prepare);
end
fprintf('\n');

%% Observed beta comparison
fprintf('--- Observed Beta Comparison (vs pinv) ---\n');
ref_observed = observed_results{1}.last_betas;
for vi = 1:numel(variants)
    cmp = compare_betas(observed_results{vi}.last_betas, ref_observed);
    print_beta_compare(variants{vi}.name, cmp);
end
fprintf('\n');

%% Permutations
perm_indices = build_perm_indices(n, opts.n_perms, opts.permutation_seed);
fprintf('--- Permutations ---\n');
perm_results = cell(numel(variants), 1);
for vi = 1:numel(variants)
    perm_results{vi} = benchmark_permutation_variant( ...
        variants{vi}, X, C, Y, labels1, k, p, cache, perm_indices, opts);
    fprintf('  %-14s prepare %.3f s  per-perm %.3f ± %.3f s  [build %.3f, setup %.3f, apply %.3f]\n', ...
        variants{vi}.name, ...
        t_prepare, ...
        perm_results{vi}.timings.total_mean, perm_results{vi}.timings.total_std, ...
        perm_results{vi}.timings.build_mean, ...
        perm_results{vi}.timings.setup_mean, ...
        perm_results{vi}.timings.apply_mean);
end
fprintf('\n');

%% Last permutation beta comparison
fprintf('--- Last Permutation Beta Comparison (vs pinv) ---\n');
ref_perm = perm_results{1}.last_betas;
for vi = 1:numel(variants)
    cmp = compare_betas(perm_results{vi}.last_betas, ref_perm);
    print_beta_compare(variants{vi}.name, cmp);
end
fprintf('\n');

%% Summary
fprintf('=== TIMING SUMMARY ===\n');
fprintf('  Observed fit (%d runs):\n', opts.n_timing_runs);
if have_rust
    fprintf('    Rust dense:             %.3f ± %.3f s\n', ...
        rust.observed_dense.mean, rust.observed_dense.std);
    fprintf('    Rust reduced:           %.3f ± %.3f s\n', ...
        rust.observed_reduced.mean, rust.observed_reduced.std);
end
for vi = 1:numel(variants)
    fprintf('    MATLAB %-10s fit-only: %.3f ± %.3f s\n', ...
        variants{vi}.name, ...
        observed_results{vi}.timings.total_mean, ...
        observed_results{vi}.timings.total_std);
    fprintf('    MATLAB %-10s prep+fit: %.3f s\n', ...
        variants{vi}.name, ...
        t_prepare + observed_results{vi}.timings.total_mean);
end

fprintf('\n  Permutations (%d perms):\n', opts.n_perms);
if have_rust
    fprintf('    Rust reduced:           %.3f ± %.3f s  (+ %.3f s prepare)\n', ...
        rust.perm.mean, rust.perm.std, rust.perm.prepare_time);
end
for vi = 1:numel(variants)
    fprintf('    MATLAB %-10s per-perm: %.3f ± %.3f s  (+ %.3f s prepare)\n', ...
        variants{vi}.name, ...
        perm_results{vi}.timings.total_mean, ...
        perm_results{vi}.timings.total_std, ...
        t_prepare);
end
end

function result = benchmark_observed_variant(variant, X, C, ~, label_idx, n_classes, p, cache, opts)
runs = cell(opts.n_timing_runs, 1);
for ri = 1:opts.n_timing_runs
    tic_build = tic;
    S = build_class_sums(C, label_idx, n_classes);
    t_build = toc(tic_build);

    tic_setup = tic;
    setup = variant.fn(X, S, C, opts.rank_tol, p, label_idx);
    t_setup = toc(tic_setup);

    tic_apply = tic;
    betas = apply_full_reduced(setup, cache, label_idx, n_classes, p, opts.voxel_chunk_size);
    t_apply = toc(tic_apply);

    runs{ri} = struct( ...
        'timing', struct( ...
            'build', t_build, ...
            'setup', t_setup, ...
            'apply', t_apply, ...
            'total', t_build + t_setup + t_apply), ...
        'betas', betas, ...
        'diagnostics', setup.diagnostics);
end
result = struct();
result.timings = summarize_timings(runs);
result.last_betas = runs{end}.betas;
result.diagnostics = runs{end}.diagnostics;
end

function result = benchmark_permutation_variant(variant, X, C, ~, base_label_idx, n_classes, p, cache, perm_indices, opts)
n_perms = size(perm_indices, 2);
runs = cell(n_perms, 1);
for pi = 1:n_perms
    perm_label_idx = base_label_idx(perm_indices(:, pi));

    tic_build = tic;
    S = build_class_sums(C, perm_label_idx, n_classes);
    t_build = toc(tic_build);

    tic_setup = tic;
    setup = variant.fn(X, S, C, opts.rank_tol, p, perm_label_idx);
    t_setup = toc(tic_setup);

    tic_apply = tic;
    betas = apply_full_reduced(setup, cache, perm_label_idx, n_classes, p, opts.voxel_chunk_size);
    t_apply = toc(tic_apply);

    runs{pi} = struct( ...
        'timing', struct( ...
            'build', t_build, ...
            'setup', t_setup, ...
            'apply', t_apply, ...
            'total', t_build + t_setup + t_apply), ...
        'betas', betas, ...
        'diagnostics', setup.diagnostics);
end
result = struct();
result.timings = summarize_timings(runs);
result.last_betas = runs{end}.betas;
result.diagnostics = runs{end}.diagnostics;
end

function cache = prepare_full_cache(X, C, Y, voxel_chunk_size)
cache = struct();
cache.XTY = zeros(size(X, 2), size(Y, 2));
cache.CTY = zeros(size(C, 2), size(Y, 2));
for chunk = chunk_ranges(size(Y, 2), voxel_chunk_size)
    idx = chunk{1};
    y_chunk = Y(:, idx);
    cache.XTY(:, idx) = X' * y_chunk;
    cache.CTY(:, idx) = C' * y_chunk;
end
end

function setup = setup_full_pinv(X, S, C, rank_tol, p, label_idx)
A = [X, S];
tic_factor = tic;
A_pinv = pinv(A);
t_factor = toc(tic_factor);

tic_solve = tic;
coeff_c = A_pinv * C;
ata_inv = A_pinv * A_pinv';
u_rows = A_pinv(p + (1:size(S, 2)), :);
t_solve = toc(tic_solve);

tic_corr = tic;
V = C - A * coeff_c;
[r, valid] = scalar_corrections(u_rows, C, V, label_idx, rank_tol);
t_corr = toc(tic_corr);

setup = build_setup_struct(A, coeff_c, ata_inv, u_rows, V, r, valid, rank_tol, ...
    'pinv', rcond(A' * A), t_factor, t_solve, t_corr);
end

function setup = setup_full_qr(X, S, C, rank_tol, p, label_idx)
A = [X, S];
tic_factor = tic;
[Q, R] = qr(A, 0);
t_factor = toc(tic_factor);

tic_solve = tic;
A_pinv = R \ Q';
coeff_c = A_pinv * C;
ata_inv = A_pinv * A_pinv';
u_rows = A_pinv(p + (1:size(S, 2)), :);
t_solve = toc(tic_solve);

tic_corr = tic;
V = C - A * coeff_c;
[r, valid] = scalar_corrections(u_rows, C, V, label_idx, rank_tol);
t_corr = toc(tic_corr);

setup = build_setup_struct(A, coeff_c, ata_inv, u_rows, V, r, valid, rank_tol, ...
    'qr', rcond(R), t_factor, t_solve, t_corr);
end

function setup = setup_full_pivoted_qr(X, S, C, rank_tol, p, label_idx)
A = [X, S];
tic_factor = tic;
[Q, R, E] = qr(A, 0);
t_factor = toc(tic_factor);

tic_solve = tic;
rhs = R \ Q';
if isvector(E)
    A_pinv = zeros(size(A, 2), size(A, 1));
    A_pinv(E, :) = rhs;
else
    A_pinv = E * rhs;
end
coeff_c = A_pinv * C;
ata_inv = A_pinv * A_pinv';
u_rows = A_pinv(p + (1:size(S, 2)), :);
t_solve = toc(tic_solve);

tic_corr = tic;
V = C - A * coeff_c;
[r, valid] = scalar_corrections(u_rows, C, V, label_idx, rank_tol);
t_corr = toc(tic_corr);

setup = build_setup_struct(A, coeff_c, ata_inv, u_rows, V, r, valid, rank_tol, ...
    'pivoted_qr', rcond(R), t_factor, t_solve, t_corr);
end

function setup = setup_full_chol(X, S, C, rank_tol, p, label_idx)
A = [X, S];
q = size(A, 2);
tic_factor = tic;
G = A' * A;
[L, flag] = chol(G, 'lower');
t_factor = toc(tic_factor);
if flag ~= 0
    error('compare_real_setup_backends:cholFailed', ...
        'Cholesky failed for this design.');
end

tic_solve = tic;
ata_inv = L' \ (L \ eye(q));
rhs_c = A' * C;
coeff_c = L' \ (L \ rhs_c);
a_pinv = ata_inv * A';
u_rows = a_pinv(p + (1:size(S, 2)), :);
t_solve = toc(tic_solve);

tic_corr = tic;
V = C - A * coeff_c;
[r, valid] = scalar_corrections(u_rows, C, V, label_idx, rank_tol);
t_corr = toc(tic_corr);

setup = build_setup_struct(A, coeff_c, ata_inv, u_rows, V, r, valid, rank_tol, ...
    'chol', rcond(G), t_factor, t_solve, t_corr);
end

function setup = build_setup_struct(A, coeff_c, ata_inv, u_rows, V, r, valid, rank_tol, note, rcond_est, t_factor, t_solve, t_corr)
setup = struct();
setup.A = A;
setup.coeff_c = coeff_c;
setup.ata_inv = ata_inv;
setup.u_rows = u_rows;
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.diagnostics = struct( ...
    'rank', rank(A, rank_tol), ...
    'rcond_estimate', rcond_est, ...
    'note', note, ...
    'factor_time', t_factor, ...
    'solve_time', t_solve, ...
    'correction_time', t_corr);
end

function betas = apply_full_reduced(setup, cache, label_idx, n_classes, p, voxel_chunk_size)
v = size(cache.CTY, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    cty_chunk = cache.CTY(:, idx);
    sty_chunk = build_class_sum_rows(cty_chunk, label_idx, n_classes);
    aty_chunk = [cache.XTY(:, idx); sty_chunk];
    coeff_y = setup.ata_inv * aty_chunk;
    alpha_proj = coeff_y(p + (1:n_classes), :);
    p_flat = cty_chunk - setup.coeff_c' * aty_chunk;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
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

function [r, valid] = scalar_corrections(u_rows, C, V, label_idx, rank_tol)
n = numel(label_idx);
gram = sum(V .* V, 1)';
pivot_floor = max(rank_tol * max(gram, 1), eps(class(gram)));
valid = gram > pivot_floor;
r = nan(n, 1);
for trial = 1:n
    if ~valid(trial)
        continue;
    end
    cls = label_idx(trial);
    uc = u_rows(cls, :) * C(:, trial);
    r(trial) = (1 - uc) / gram(trial);
end
end

function betas = assemble_betas(alpha_proj, label_idx, r, p_flat)
alpha_by_trial = alpha_proj(label_idx, :);
betas = alpha_by_trial + r .* p_flat;
betas(~isfinite(r), :) = NaN;
end

function rust = time_rust_observed(X, C, labels0, Y, opts, use_reduced)
times = zeros(opts.n_timing_runs, 1);
for ri = 1:opts.n_timing_runs
    tic_run = tic;
    stglm_fit(X, C, labels0, Y, ...
        struct('use_reduced_apply', double(use_reduced), ...
               'voxel_chunk_size', opts.voxel_chunk_size));
    times(ri) = toc(tic_run);
end
rust = struct('mean', mean(times), 'std', std(times), 'times', times);
end

function rust = time_rust_permutations(X, C, labels0, Y, opts)
tic_prepare = tic;
perm_handle = stglm_prepare_permutation_fit(X, C, Y, ...
    struct('voxel_chunk_size', opts.voxel_chunk_size));
prepare_time = toc(tic_prepare);

perm_indices = build_perm_indices(size(C, 2), opts.n_perms, opts.permutation_seed);
perm_labelings = labels0(perm_indices);
times = zeros(opts.n_perms, 1);
for pi = 1:opts.n_perms
    tic_run = tic;
    perm_handle.fit(perm_labelings(:, pi));
    times(pi) = toc(tic_run);
end
delete(perm_handle);

rust = struct('mean', mean(times), 'std', std(times), 'times', times, ...
    'prepare_time', prepare_time);
end

function perm_indices = build_perm_indices(n, n_perms, seed)
rng(seed);
perm_indices = zeros(n, n_perms);
for pi = 1:n_perms
    perm_indices(:, pi) = randperm(n)';
end
end

function timings = summarize_timings(runs)
build = cellfun(@(s) s.timing.build, runs);
setup = cellfun(@(s) s.timing.setup, runs);
apply = cellfun(@(s) s.timing.apply, runs);
total = cellfun(@(s) s.timing.total, runs);
timings = struct( ...
    'build_mean', mean(build), 'build_std', std(build), ...
    'setup_mean', mean(setup), 'setup_std', std(setup), ...
    'apply_mean', mean(apply), 'apply_std', std(apply), ...
    'total_mean', mean(total), 'total_std', std(total));
end

function print_variant(name, result, prepare_time)
fprintf('  %-14s prepare %.3f s  total %.3f ± %.3f s  [build %.3f, setup %.3f, apply %.3f]\n', ...
    name, prepare_time, ...
    result.timings.total_mean, result.timings.total_std, ...
    result.timings.build_mean, ...
    result.timings.setup_mean, ...
    result.timings.apply_mean);
fprintf('                 diag rank=%d rcond=%.3g backend=%s\n', ...
    result.diagnostics.rank, ...
    result.diagnostics.rcond_estimate, ...
    result.diagnostics.note);
end

function cmp = compare_betas(betas, reference)
delta = betas - reference;
cmp = struct();
cmp.max_abs_error = max(abs(delta(:)));
cmp.rmse = sqrt(mean(delta(:) .^ 2));
cmp.correlation = corr(betas(:), reference(:));
end

function print_beta_compare(name, cmp)
fprintf('  %-14s max|Δ| %.3e  RMSE %.3e  corr %.10f\n', ...
    name, cmp.max_abs_error, cmp.rmse, cmp.correlation);
end

function opts = normalize_opts(opts)
opts = set_default(opts, 'rank_tol', 1e-10);
opts = set_default(opts, 'n_timing_runs', 3);
opts = set_default(opts, 'n_perms', 10);
opts = set_default(opts, 'permutation_seed', 42);
opts = set_default(opts, 'voxel_chunk_size', 4096);
end

function opts = set_default(opts, field_name, default_value)
if ~isfield(opts, field_name)
    opts.(field_name) = default_value;
end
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

function validate_input(data, data_label)
required = {'X', 'C', 'Y', 'labels'};
for i = 1:numel(required)
    if ~isfield(data, required{i})
        error('compare_real_setup_backends:missingField', ...
            'Field "%s" was not found in %s.', required{i}, data_label);
    end
end
end

function data_path = default_data_path()
candidate = getenv('STGLM_REAL_DATA_PATH');
if ~isempty(candidate)
    if isfile(candidate)
        data_path = candidate;
        return;
    end
    error('compare_real_setup_backends:missingDefaultData', ...
        'STGLM_REAL_DATA_PATH=%s does not exist. Provide data_path explicitly or point STGLM_REAL_DATA_PATH at a valid .mat file.', ...
        candidate);
end
error('compare_real_setup_backends:missingDefaultData', ...
    'Provide data_path explicitly or set STGLM_REAL_DATA_PATH to a valid .mat file.');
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
