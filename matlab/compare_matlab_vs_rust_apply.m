%% compare_matlab_vs_rust_apply.m
% Compare the current MATLAB baseline, the current Rust/MEX stglm path,
% and three MATLAB apply variants on a single real session.
%
% Benchmark modes:
%
%   1. scientific_end_to_end
%      - full session preprocessing
%      - observed-fit comparisons
%      - permutation comparisons
%      - intended for scientific workflow decisions
%
%   2. kernel_microbenchmark
%      - full session preprocessing
%      - prepared Rust permutation thread sweep only
%      - intended for kernel/runtime tuning, not end-to-end comparisons
%
%   1. Current MATLAB baseline
%      - build N per-trial pseudoinverse rows
%      - one (N x T) * (T x V) GEMM
%
%   2. Rust/MEX stglm
%      - stglm_fit for observed fits
%      - stglm_prepare_permutation_fit(...).fit(labels) for permutations
%
%   3. MATLAB dense apply
%      - shared setup on A = [X | S] via column-pivoted QR
%      - class term via U * Y
%      - correction term via V' * Y
%
%   4. MATLAB semi-reduced apply
%      - shared setup on A = [X | S] via column-pivoted QR
%      - class term via U * Y using class rows of pinv(A)
%      - correction term via C'Y - XC' * (A'Y)
%
%   5. MATLAB fully reduced apply
%      - shared setup on A = [X | S] via column-pivoted QR
%      - class term from coeff_y = (A'A)^(-1) * (A'Y), derived from A'Y
%      - correction term via C'Y - XC' * (A'Y)
%
% The dense path mirrors Rust's non-reduced apply logic.
% The semi-reduced path mirrors the earlier Rust prepared implementation.
% The fully reduced path mirrors the current Rust reduced apply logic.
% The MATLAB setup uses column-pivoted QR (matching Rust's dgeqp3) instead
% of the SVD-based pinv, which was numerically equivalent but algorithmically
% heavier. The normal-equation Cholesky path was also tested but proved
% numerically unstable on the real dataset.

clear; clc; close all;

%% Paths
stglm_matlab = fileparts(mfilename('fullpath'));
addpath(stglm_matlab);

if exist('stglm_fit_mex', 'file') ~= 3
    error('stglm_fit_mex MEX not found. Run build_mex from %s', stglm_matlab);
end

ppc_repo = '/Users/robince/Documents/git/PPC_directional_tuning/robince';
ensure_external_repo_on_path(ppc_repo);

project_record_filename = 'ProjectRecord_paper.json';
benchmark_mode = 'scientific_end_to_end'; % 'scientific_end_to_end' or 'kernel_microbenchmark'
n_timing_runs = 3;
n_perms       = 10;
rank_tol      = 1e-10;
voxel_chunk_size = 4096;
matlab_cache_chunk_size = Inf; % Set to Inf (or <= 0) for monolithic X'Y/C'Y cache GEMMs.
time_current_baseline = false; % Set true to re-time the legacy MATLAB baseline phases.
run_threading_sweep = true; % Used in scientific_end_to_end mode only.
threading_sweep_perms = 40;
threading_sweep_threads = [1, 2, 4, 8];
threading_sweep_block_size = 1; % Fix block size so the sweep isolates num_threads rather than the auto heuristic.
threading_sweep_output = 'npy'; % Use 'npy' to avoid returning a huge in-memory MATLAB tensor during the sweep.
threading_sweep_prepare_repeats = 3;
threading_sweep_limit_matlab_threads = true; % Clamp MATLAB BLAS/LAPACK threads during the outer thread sweep.
threading_sweep_matlab_threads = 1;

run_scientific_end_to_end = strcmp(benchmark_mode, 'scientific_end_to_end');
run_kernel_microbenchmark = strcmp(benchmark_mode, 'kernel_microbenchmark');
if ~(run_scientific_end_to_end || run_kernel_microbenchmark)
    error('compare_matlab_vs_rust_apply:mode', ...
        'benchmark_mode must be ''scientific_end_to_end'' or ''kernel_microbenchmark''.');
end

%% Select a single GLM file to define the session
glm_output_dir = get_user_data_path('pathType', 'glm');
glm_files = dir(fullfile(glm_output_dir, 'glm_data_*.mat'));
if isempty(glm_files)
    error('No GLM files found in %s', glm_output_dir);
end
glm_filenames = {glm_files.name};

[file_indx, tf] = listdlg(...
    'PromptString', 'Select ONE session for MATLAB vs Rust apply comparison:', ...
    'ListString', glm_filenames, ...
    'SelectionMode', 'single', ...
    'ListSize', [700, 200], ...
    'Name', 'MATLAB vs Rust apply');
if ~tf
    error('No file selected.');
end

glm_result = load(fullfile(glm_output_dir, glm_filenames{file_indx}), ...
    'sessionRunList', 'analysis_parameters');
sessionRunList = glm_result.sessionRunList;
analysis_parameters = glm_result.analysis_parameters;

fprintf('Session: %s\n\n', sprintf('S%dR%d ', sessionRunList'));

%% Load Doppler data
clear data Session Run ProjectRecord
loadDopplerDataContinuous(whos, 'multiple', false, ...
    'SessionRunList', flipud(sessionRunList), ...
    'mc_method', 'normcorre', ...
    'project_record_filename', project_record_filename);

dop = data.dop;
behavior = data.behavior;
timestamps = data.timestamps(:, 1);

%% Analysis settings (mirror run_single_trial_beta_glm defaults)
hrf = get_analysis_parameter(analysis_parameters, 'hrf', ...
    generate_boynton_hrf(16, 'tau', 1, 'delta', 1, 'n', 3, 'Fs', 1000));
FWHM           = get_analysis_parameter(analysis_parameters, 'FWHM', 0);
highpass_freq  = get_analysis_parameter(analysis_parameters, 'highpass_freq', 1/128);
scaling_method = get_analysis_parameter(analysis_parameters, 'scaling_method', 'voxelwise_mean');

%% =========================================================================
%% PHASE 1 (untimed): preprocessing — shared by all approaches
%% =========================================================================
fprintf('--- Phase 1: preprocessing (untimed) ---\n');
fprintf('  Benchmark mode: %s\n', benchmark_mode);
if isfinite(matlab_cache_chunk_size) && matlab_cache_chunk_size > 0
    fprintf('  MATLAB cache chunk size: %d voxels\n', matlab_cache_chunk_size);
else
    fprintf('  MATLAB cache chunk size: monolithic\n');
end
if time_current_baseline
    fprintf('  Legacy baseline timing: enabled\n');
else
fprintf('  Legacy baseline timing: disabled\n');
end
if run_kernel_microbenchmark
    fprintf('  Scientific comparison phases: skipped in kernel_microbenchmark mode\n');
    fprintf('  Kernel microbenchmark thread sweep: enabled (%d perms, threads = [%s], block_size = %d, output = %s)\n', ...
        threading_sweep_perms, num2str(threading_sweep_threads), threading_sweep_block_size, threading_sweep_output);
elseif run_threading_sweep
    fprintf('  Threading sweep: enabled (%d perms, threads = [%s], block_size = %d, output = %s)\n', ...
        threading_sweep_perms, num2str(threading_sweep_threads), threading_sweep_block_size, threading_sweep_output);
    if threading_sweep_limit_matlab_threads
        fprintf('  Threading sweep MATLAB BLAS threads: forced to %d\n', threading_sweep_matlab_threads);
    else
        fprintf('  Threading sweep MATLAB BLAS threads: unchanged\n');
    end
else
    fprintf('  Threading sweep: disabled\n');
end
preproc = run_single_trial_beta_glm(dop, behavior, timestamps, ...
    'verbose', false, ...
    'hrf', hrf, ...
    'scaling_method', scaling_method, ...
    'FWHM', FWHM, ...
    'highpass_freq', highpass_freq, ...
    'include_hrf_gradient', false, ...
    'require_parallel', false);

iDop_scaled                = preproc.preprocessing_data.dop_scaled;
nuisance_regressors        = preproc.preprocessing_data.nuisance_regressors;
modeled_trial_ids          = preproc.modeled_trial_ids;
modeled_trial_dirs         = preproc.modeled_trial_dirs;
trial_regressors_canonical = preproc.trial_regressors_canonical;

[n_depth, n_width, n_timepoints] = size(iDop_scaled);
n_voxels  = n_depth * n_width;
n_modeled = numel(modeled_trial_ids);
n_dirs    = max(modeled_trial_dirs);

Y = double(reshape(permute(iDop_scaled, [3, 1, 2]), n_timepoints, n_voxels));
nan_voxels = any(~isfinite(Y), 1);
if any(nan_voxels)
    fprintf('  Warning: %d / %d voxels have NaN/Inf — zeroing\n', nnz(nan_voxels), n_voxels);
    Y(:, nan_voxels) = 0;
end

X_stglm      = [nuisance_regressors, ones(n_timepoints, 1)];
C_stglm      = double(trial_regressors_canonical);
labels_stglm = int32(modeled_trial_dirs - 1);
label_idx_obs = double(labels_stglm) + 1;

fprintf('  T=%d, N_modeled=%d, n_dirs=%d, n_voxels=%d\n\n', ...
    n_timepoints, n_modeled, n_dirs, n_voxels);

%% =========================================================================
%% PHASE 2 (timed): current approach — observed fit
%% =========================================================================
if run_scientific_end_to_end
    design_pinv_row = build_pinv_rows(modeled_trial_dirs, ...
        trial_regressors_canonical, nuisance_regressors, n_dirs);
    current_betas = design_pinv_row * Y;

    fprintf('--- Phase 2: current approach, observed fit ---\n');
    if time_current_baseline
        t_current = zeros(n_timing_runs, 1);
        for run_idx = 1:n_timing_runs
            tic_build = tic;
            design_pinv_row = build_pinv_rows(modeled_trial_dirs, ...
                trial_regressors_canonical, nuisance_regressors, n_dirs);
            t_build = toc(tic_build);

            tic_fit = tic;
            current_betas = design_pinv_row * Y;
            t_fit = toc(tic_fit);

            t_current(run_idx) = t_build + t_fit;
            fprintf('  Run %d: %.2f s  (build: %.2f s, GEMM: %.2f s)\n', ...
                run_idx, t_current(run_idx), t_build, t_fit);
        end
        fprintf('  Mean: %.2f s  Std: %.2f s\n\n', mean(t_current), std(t_current));
    else
        t_current = nan(n_timing_runs, 1);
        fprintf('  Skipped timed legacy baseline runs (time_current_baseline=false)\n\n');
    end

    %% =========================================================================
    %% PHASE 3 (timed): Rust/MEX stglm observed fit
    %% =========================================================================
    [betas_stglm, diag_stglm] = stglm_fit(X_stglm, C_stglm, labels_stglm, Y, struct('voxel_chunk_size', voxel_chunk_size));
    [betas_stglm_reduced, ~] = stglm_fit(X_stglm, C_stglm, labels_stglm, Y, ...
        struct('use_reduced_apply', 1.0, 'voxel_chunk_size', voxel_chunk_size));

    fprintf('--- Phase 3: stglm (Rust/MEX), observed fit ---\n');
    t_stglm = zeros(n_timing_runs, 1);
    t_stglm_reduced = zeros(n_timing_runs, 1);
    for run_idx = 1:n_timing_runs
        tic_stglm = tic;
        [betas_stglm, diag_stglm] = stglm_fit(X_stglm, C_stglm, labels_stglm, Y, struct('voxel_chunk_size', voxel_chunk_size));
        t_stglm(run_idx) = toc(tic_stglm);
        tic_stglm = tic;
        [betas_stglm_reduced, diag_stglm_reduced] = stglm_fit(...
            X_stglm, C_stglm, labels_stglm, Y, ...
            struct('use_reduced_apply', 1.0, 'voxel_chunk_size', voxel_chunk_size));
        t_stglm_reduced(run_idx) = toc(tic_stglm);
        fprintf('  Run %d: dense %.2f s, reduced %.2f s\n', ...
            run_idx, t_stglm(run_idx), t_stglm_reduced(run_idx));
    end
    fprintf('  Dense mean: %.2f s  Std: %.2f s\n', mean(t_stglm), std(t_stglm));
    fprintf('  Reduced mean: %.2f s  Std: %.2f s\n', mean(t_stglm_reduced), std(t_stglm_reduced));
    fprintf('  Dense diagnostics: invalid_trials=%d, rank=%d, rcond=%.3g\n', ...
        diag_stglm.invalid_trial_count, diag_stglm.rank, diag_stglm.rcond_estimate);
    fprintf('  Reduced diagnostics: invalid_trials=%d, rank=%d, rcond=%.3g\n\n', ...
        diag_stglm_reduced.invalid_trial_count, diag_stglm_reduced.rank, diag_stglm_reduced.rcond_estimate);

%% =========================================================================
%% PHASE 4 (timed): MATLAB apply variants — observed fit
%% =========================================================================
S = build_class_sums(C_stglm, label_idx_obs, n_dirs);
dense_setup = setup_full_pinv_dense(X_stglm, S, C_stglm, rank_tol, size(X_stglm, 2), label_idx_obs);
reduced_setup = setup_full_pinv_reduced(X_stglm, S, C_stglm, rank_tol, size(X_stglm, 2), label_idx_obs);
matlab_betas_dense = apply_full_dense(dense_setup, Y, label_idx_obs, voxel_chunk_size);
matlab_cache = prepare_full_cache(X_stglm, C_stglm, Y, matlab_cache_chunk_size);
matlab_betas_semi_reduced = apply_full_semi_reduced(reduced_setup, Y, matlab_cache, label_idx_obs, n_dirs, size(X_stglm, 2), voxel_chunk_size);
matlab_betas_reduced = apply_full_reduced(reduced_setup, matlab_cache, label_idx_obs, n_dirs, size(X_stglm, 2), voxel_chunk_size);

fprintf('--- Phase 4: MATLAB apply variants, observed fit ---\n');

t_matlab_dense = zeros(n_timing_runs, 1);
t_matlab_semi_reduced = zeros(n_timing_runs, 1);
t_matlab_reduced = zeros(n_timing_runs, 1);

for run_idx = 1:n_timing_runs
    tic_setup = tic;
    S = build_class_sums(C_stglm, label_idx_obs, n_dirs);
    dense_setup = setup_full_pinv_dense(X_stglm, S, C_stglm, rank_tol, size(X_stglm, 2), label_idx_obs);
    t_dense_setup = toc(tic_setup);

    tic_apply = tic;
    matlab_betas_dense = apply_full_dense(dense_setup, Y, label_idx_obs, voxel_chunk_size);
    t_dense_apply = toc(tic_apply);
    t_matlab_dense(run_idx) = t_dense_setup + t_dense_apply;
    fprintf('  Dense run %d: %.2f s  (setup %.2f s + apply %.2f s)\n', ...
        run_idx, t_matlab_dense(run_idx), t_dense_setup, t_dense_apply);

    tic_setup = tic;
    reduced_setup = setup_full_pinv_reduced(X_stglm, S, C_stglm, rank_tol, size(X_stglm, 2), label_idx_obs);
    t_reduced_setup = toc(tic_setup);

    tic_cache = tic;
    matlab_cache = prepare_full_cache(X_stglm, C_stglm, Y, matlab_cache_chunk_size);
    t_cache = toc(tic_cache);

    tic_apply = tic;
    matlab_betas_semi_reduced = apply_full_semi_reduced(reduced_setup, Y, matlab_cache, label_idx_obs, n_dirs, size(X_stglm, 2), voxel_chunk_size);
    t_semi_apply = toc(tic_apply);
    t_matlab_semi_reduced(run_idx) = t_reduced_setup + t_cache + t_semi_apply;
    fprintf('  Semi-reduced run %d: %.2f s  (setup %.2f s + cache %.2f s + apply %.2f s)\n', ...
        run_idx, t_matlab_semi_reduced(run_idx), t_reduced_setup, t_cache, t_semi_apply);

    tic_apply = tic;
    matlab_betas_reduced = apply_full_reduced(reduced_setup, matlab_cache, label_idx_obs, n_dirs, size(X_stglm, 2), voxel_chunk_size);
    t_reduced_apply = toc(tic_apply);
    t_matlab_reduced(run_idx) = t_reduced_setup + t_cache + t_reduced_apply;
    fprintf('  Reduced run %d: %.2f s  (setup %.2f s + cache %.2f s + apply %.2f s)\n', ...
        run_idx, t_matlab_reduced(run_idx), t_reduced_setup, t_cache, t_reduced_apply);
end
fprintf('  Dense mean: %.2f s  Std: %.2f s\n', mean(t_matlab_dense), std(t_matlab_dense));
fprintf('  Semi-reduced mean: %.2f s  Std: %.2f s\n', mean(t_matlab_semi_reduced), std(t_matlab_semi_reduced));
fprintf('  Reduced mean: %.2f s  Std: %.2f s\n', mean(t_matlab_reduced), std(t_matlab_reduced));
fprintf('  Diagnostics: invalid_trials=%d, rank=%d, rcond=%.3g\n\n', ...
    sum(~reduced_setup.valid), reduced_setup.diagnostics.rank, reduced_setup.diagnostics.rcond_estimate);

%% =========================================================================
%% BETA COMPARISON (observed)
%% =========================================================================
fprintf('--- Beta comparison (observed, canonical 1-beta) ---\n');

stglm_betas          = squeeze(betas_stglm(:, 1, :));
matlab_dense_betas   = double(matlab_betas_dense);
matlab_semi_reduced_betas  = double(matlab_betas_semi_reduced);
matlab_reduced_betas = double(matlab_betas_reduced);

valid_voxels = all(isfinite(current_betas), 1) ...
    & all(isfinite(stglm_betas), 1) ...
    & all(isfinite(matlab_dense_betas), 1) ...
    & all(isfinite(matlab_semi_reduced_betas), 1) ...
    & all(isfinite(matlab_reduced_betas), 1);
n_valid = nnz(valid_voxels);
fprintf('  Valid voxels: %d / %d\n', n_valid, n_voxels);

if n_valid > 0
    cur_v = current_betas(:, valid_voxels);
    stg_v = stglm_betas(:, valid_voxels);
    stg_r = squeeze(betas_stglm_reduced(:, 1, valid_voxels));
    mat_d = matlab_dense_betas(:, valid_voxels);
    mat_s = matlab_semi_reduced_betas(:, valid_voxels);
    mat_r = matlab_reduced_betas(:, valid_voxels);

    print_beta_compare('Rust stglm dense', cur_v, stg_v);
    print_beta_compare('Rust stglm reduced', cur_v, stg_r);
    print_beta_compare('MATLAB dense', cur_v, mat_d);
    print_beta_compare('MATLAB semi-reduced', cur_v, mat_s);
    print_beta_compare('MATLAB reduced', cur_v, mat_r);
    fprintf('\n');
end

%% =========================================================================
%% PHASE 5 (timed): current approach — permutations
%% =========================================================================
fprintf('--- Phase 5: current approach, %d permutations ---\n', n_perms);

rng(42);
perm_indices = zeros(n_modeled, n_perms);
for pi = 1:n_perms
    perm_indices(:, pi) = randperm(n_modeled)';
end

perm_dirs_last = modeled_trial_dirs(perm_indices(:, end));
design_pinv_row = build_pinv_rows(perm_dirs_last, ...
    trial_regressors_canonical, nuisance_regressors, n_dirs);
perm_betas_current = design_pinv_row * Y;

if time_current_baseline
    t_current_perms = zeros(n_perms, 1);
    for pi = 1:n_perms
        tic_perm = tic;
        perm_dirs = modeled_trial_dirs(perm_indices(:, pi));
        design_pinv_row = build_pinv_rows(perm_dirs, ...
            trial_regressors_canonical, nuisance_regressors, n_dirs);
        perm_betas_current = design_pinv_row * Y;
        t_current_perms(pi) = toc(tic_perm);
    end
    fprintf('  Per-perm: %.2f ± %.2f s  Total: %.2f s\n\n', ...
        mean(t_current_perms), std(t_current_perms), sum(t_current_perms));
else
    t_current_perms = nan(n_perms, 1);
    fprintf('  Skipped timed legacy baseline permutation runs (time_current_baseline=false)\n\n');
end

%% =========================================================================
%% PHASE 6 (timed): stglm — permutations (prepared Rust/MEX)
%% =========================================================================
fprintf('--- Phase 6: stglm (Rust/MEX), %d permutations (prepared) ---\n', n_perms);

perm_labelings = int32(modeled_trial_dirs(perm_indices) - 1);

perm_handle = stglm_prepare_permutation_fit(X_stglm, C_stglm, Y, struct('voxel_chunk_size', voxel_chunk_size));
[~, ~] = perm_handle.fit(perm_labelings(:, 1));
delete(perm_handle);

tic_prepare = tic;
perm_handle = stglm_prepare_permutation_fit(X_stglm, C_stglm, Y, struct('voxel_chunk_size', voxel_chunk_size));
t_prepare = toc(tic_prepare);
fprintf('  Prepare time: %.2f s\n', t_prepare);

t_stglm_perms = zeros(n_perms, 1);
for pi = 1:n_perms
    tic_perm = tic;
    [perm_betas_stglm, ~] = perm_handle.fit(perm_labelings(:, pi));
    t_stglm_perms(pi) = toc(tic_perm);
end
delete(perm_handle);

fprintf('  Per-perm: %.2f ± %.2f s  Total: %.2f s  (+ %.2f s prepare)\n\n', ...
    mean(t_stglm_perms), std(t_stglm_perms), sum(t_stglm_perms), t_prepare);

%% =========================================================================
%% PHASE 7 (timed): MATLAB prepared apply variants — permutations
%% =========================================================================
fprintf('--- Phase 7: MATLAB prepared apply, %d permutations ---\n', n_perms);

matlab_cache_warmup = prepare_full_cache(X_stglm, C_stglm, Y, matlab_cache_chunk_size);
S_warmup = build_class_sums(C_stglm, double(perm_labelings(:, 1)) + 1, n_dirs);
setup_warmup = setup_full_pinv_reduced(X_stglm, S_warmup, C_stglm, rank_tol, size(X_stglm, 2), double(perm_labelings(:, 1)) + 1);
apply_full_semi_reduced(setup_warmup, Y, matlab_cache_warmup, double(perm_labelings(:, 1)) + 1, n_dirs, size(X_stglm, 2), voxel_chunk_size);
apply_full_reduced(setup_warmup, matlab_cache_warmup, double(perm_labelings(:, 1)) + 1, n_dirs, size(X_stglm, 2), voxel_chunk_size);

tic_prepare_matlab = tic;
matlab_cache = prepare_full_cache(X_stglm, C_stglm, Y, matlab_cache_chunk_size);
t_prepare_matlab = toc(tic_prepare_matlab);
fprintf('  Prepare time: %.2f s  (X''Y, C''Y)\n', t_prepare_matlab);

t_matlab_semi_reduced_perms = zeros(n_perms, 1);
t_matlab_reduced_perms = zeros(n_perms, 1);
t_matlab_semi_reduced_perm_build = zeros(n_perms, 1);
t_matlab_semi_reduced_perm_setup = zeros(n_perms, 1);
t_matlab_semi_reduced_perm_apply = zeros(n_perms, 1);
t_matlab_reduced_perm_build = zeros(n_perms, 1);
t_matlab_reduced_perm_setup = zeros(n_perms, 1);
t_matlab_reduced_perm_apply = zeros(n_perms, 1);

for pi = 1:n_perms
    perm_label_idx = double(perm_labelings(:, pi)) + 1;

    tic_build = tic;
    S = build_class_sums(C_stglm, perm_label_idx, n_dirs);
    t_build = toc(tic_build);

    tic_setup = tic;
    setup = setup_full_pinv_reduced(X_stglm, S, C_stglm, rank_tol, size(X_stglm, 2), perm_label_idx);
    t_setup = toc(tic_setup);

    tic_apply = tic;
    perm_betas_matlab_semi_reduced = apply_full_semi_reduced(setup, Y, matlab_cache, perm_label_idx, n_dirs, size(X_stglm, 2), voxel_chunk_size);
    t_apply = toc(tic_apply);
    t_matlab_semi_reduced_perm_build(pi) = t_build;
    t_matlab_semi_reduced_perm_setup(pi) = t_setup;
    t_matlab_semi_reduced_perm_apply(pi) = t_apply;
    t_matlab_semi_reduced_perms(pi) = t_build + t_setup + t_apply;

    tic_apply = tic;
    perm_betas_matlab_reduced = apply_full_reduced(setup, matlab_cache, perm_label_idx, n_dirs, size(X_stglm, 2), voxel_chunk_size);
    t_apply = toc(tic_apply);
    t_matlab_reduced_perm_build(pi) = t_build;
    t_matlab_reduced_perm_setup(pi) = t_setup;
    t_matlab_reduced_perm_apply(pi) = t_apply;
    t_matlab_reduced_perms(pi) = t_build + t_setup + t_apply;
end
fprintf('  Semi-reduced per-perm: %.2f ± %.2f s  Total: %.2f s  (+ %.2f s prepare)\n', ...
    mean(t_matlab_semi_reduced_perms), std(t_matlab_semi_reduced_perms), sum(t_matlab_semi_reduced_perms), t_prepare_matlab);
fprintf('                   [build %.2f, setup %.2f, apply %.2f]\n', ...
    mean(t_matlab_semi_reduced_perm_build), mean(t_matlab_semi_reduced_perm_setup), mean(t_matlab_semi_reduced_perm_apply));
fprintf('  Reduced per-perm: %.2f ± %.2f s  Total: %.2f s  (+ %.2f s prepare)\n', ...
    mean(t_matlab_reduced_perms), std(t_matlab_reduced_perms), sum(t_matlab_reduced_perms), t_prepare_matlab);
fprintf('                   [build %.2f, setup %.2f, apply %.2f]\n\n', ...
    mean(t_matlab_reduced_perm_build), mean(t_matlab_reduced_perm_setup), mean(t_matlab_reduced_perm_apply));
end

%% =========================================================================
%% PHASE 8 (optional, timed): stglm permutation threading sweep
%% =========================================================================
threading_summary = struct();
threading_summary.enabled = run_kernel_microbenchmark || run_threading_sweep;
threading_summary.has_matlab_parallel = false;
threading_summary.threads = threading_sweep_threads;
threading_summary.permutation_count = threading_sweep_perms;
threading_summary.block_size = threading_sweep_block_size;
threading_summary.output = threading_sweep_output;
threading_summary.prepare_times = nan(1, threading_sweep_prepare_repeats);
threading_summary.prepare_mean = nan;
threading_summary.prepare_std = nan;
threading_summary.total_times = nan(size(threading_sweep_threads));
threading_summary.per_perm_times = nan(size(threading_sweep_threads));
threading_summary.status_sums = nan(size(threading_sweep_threads));
threading_summary.max_abs_diff_last_perm_vs_single = nan(size(threading_sweep_threads));
threading_summary.matlab_thread_count_before = nan;
threading_summary.matlab_thread_count_during = nan;

if threading_summary.enabled
    fprintf('--- Phase 8: stglm permutation threading sweep (%d permutations) ---\n', threading_sweep_perms);
    fprintf('  MATLAB reduced threading sweep skipped: no permutation multiprocessing implementation found in this script.\n');

    rng(4242);
    sweep_perm_indices = zeros(n_modeled, threading_sweep_perms);
    for pi = 1:threading_sweep_perms
        sweep_perm_indices(:, pi) = randperm(n_modeled)';
    end
    sweep_labelings = int32(modeled_trial_dirs(sweep_perm_indices) - 1);

    matlab_thread_cleanup = [];
    if threading_sweep_limit_matlab_threads
        [matlab_thread_cleanup, threading_summary.matlab_thread_count_before] = maybe_limit_matlab_threads(threading_sweep_matlab_threads);
        threading_summary.matlab_thread_count_during = threading_sweep_matlab_threads;
        fprintf('  MATLAB BLAS/LAPACK threads: %d -> %d for sweep\n', ...
            threading_summary.matlab_thread_count_before, threading_summary.matlab_thread_count_during);
    else
        threading_summary.matlab_thread_count_before = current_matlab_thread_count();
        threading_summary.matlab_thread_count_during = threading_summary.matlab_thread_count_before;
        fprintf('  MATLAB BLAS/LAPACK threads: unchanged at %d\n', threading_summary.matlab_thread_count_during);
    end

    sweep_handle = [];
    for prepare_idx = 1:threading_sweep_prepare_repeats
        tic_prepare = tic;
        next_handle = stglm_prepare_permutation_fit(X_stglm, C_stglm, Y, struct('voxel_chunk_size', voxel_chunk_size));
        threading_summary.prepare_times(prepare_idx) = toc(tic_prepare);
        if prepare_idx > 1
            delete(sweep_handle);
        end
        sweep_handle = next_handle;
    end
    threading_summary.prepare_mean = mean(threading_summary.prepare_times);
    threading_summary.prepare_std = std(threading_summary.prepare_times);
    fprintf('  Prepare time: %.2f ± %.2f s over %d runs\n', ...
        threading_summary.prepare_mean, threading_summary.prepare_std, threading_sweep_prepare_repeats);

    sweep_handle.fit(sweep_labelings(:, 1));

    baseline_status = [];
    baseline_last_perm = [];
    for ti = 1:numel(threading_sweep_threads)
        thread_count = threading_sweep_threads(ti);
        sweep_opts = struct( ...
            'num_threads', thread_count, ...
            'block_size', threading_sweep_block_size, ...
            'output', threading_sweep_output);
        tic_batch = tic;
        if strcmp(threading_sweep_output, 'memory')
            [betas_batch, diag_batch] = sweep_handle.fit_many(sweep_labelings, sweep_opts);
            last_perm = betas_batch(:, :, :, end);
            status_values = [diag_batch.status];
        elseif strcmp(threading_sweep_output, 'npy')
            tmp_path = [tempname '.npy'];
            cleanup_tmp = onCleanup(@() deleteTemporaryOutputs({tmp_path, diagnostics_path_for_npy(tmp_path)})); %#ok<NASGU>
            sweep_opts.path = tmp_path;
            desc = sweep_handle.fit_many(sweep_labelings, sweep_opts);
            diag_batch = stglm_load_permutation_diagnostics(desc.diagnostics_path);
            [mapped, ~] = stglm_npy_mmap(desc.path);
            last_perm = mapped(:, :, :, end);
            status_values = [diag_batch.status];
        else
            error('compare_matlab_vs_rust_apply:threadingSweepOutput', ...
                'Unsupported threading_sweep_output ''%s''.', threading_sweep_output);
        end
        batch_time = toc(tic_batch);

        threading_summary.total_times(ti) = batch_time;
        threading_summary.per_perm_times(ti) = batch_time / threading_sweep_perms;
        threading_summary.status_sums(ti) = sum(double(status_values));

        if ti == 1
            baseline_status = status_values;
            baseline_last_perm = double(last_perm);
            threading_summary.max_abs_diff_last_perm_vs_single(ti) = 0;
        else
            threading_summary.max_abs_diff_last_perm_vs_single(ti) = max(abs(double(last_perm(:)) - baseline_last_perm(:)));
            if ~isequal(status_values, baseline_status)
                warning('compare_matlab_vs_rust_apply:threadingStatusMismatch', ...
                    'fit_many status rows changed between 1 thread and %d threads.', thread_count);
            end
        end

        fprintf('  Threads %d: total %.2f s  per-perm %.3f s  status-sum %d', ...
            thread_count, ...
            threading_summary.total_times(ti), ...
            threading_summary.per_perm_times(ti), ...
            int64(threading_summary.status_sums(ti)));
        if ti == 1
            fprintf('  (baseline)\n');
        else
            fprintf('  speedup %.2fx  max|last perm diff| %.3g\n', ...
                threading_summary.total_times(1) / threading_summary.total_times(ti), ...
                threading_summary.max_abs_diff_last_perm_vs_single(ti));
        end
    end
    delete(sweep_handle);
    clear matlab_thread_cleanup;
    fprintf('\n');
end

%% =========================================================================
%% PERMUTATION BETA COMPARISON (spot-check last permutation)
%% =========================================================================
if run_scientific_end_to_end
    fprintf('--- Permutation beta comparison (last perm) ---\n');
    perm_stglm_last          = squeeze(perm_betas_stglm(:, 1, :));
    perm_matlab_semi_reduced_last  = double(perm_betas_matlab_semi_reduced);
    perm_matlab_reduced_last = double(perm_betas_matlab_reduced);
    perm_cur_last            = perm_betas_current;

    valid_perm = all(isfinite(perm_cur_last), 1) ...
        & all(isfinite(perm_stglm_last), 1) ...
        & all(isfinite(perm_matlab_semi_reduced_last), 1) ...
        & all(isfinite(perm_matlab_reduced_last), 1);
    if any(valid_perm)
        pc = perm_cur_last(:, valid_perm);
        ps = perm_stglm_last(:, valid_perm);
        psr = perm_matlab_semi_reduced_last(:, valid_perm);
        pr = perm_matlab_reduced_last(:, valid_perm);
        print_beta_compare('Rust stglm', pc, ps);
        print_beta_compare('MATLAB semi-reduced', pc, psr);
        print_beta_compare('MATLAB reduced', pc, pr);
        fprintf('\n');
    end
end

%% =========================================================================
%% TIMING SUMMARY
%% =========================================================================
if run_scientific_end_to_end
    fprintf('=== TIMING SUMMARY ===\n');
    fprintf('  Observed fit (%d runs):\n', n_timing_runs);
    if time_current_baseline
        fprintf('    Current (N pinv + GEMM):     %.2f ± %.2f s\n', mean(t_current), std(t_current));
    else
        fprintf('    Current (N pinv + GEMM):     skipped\n');
    end
    fprintf('    Rust stglm dense:            %.2f ± %.2f s\n', mean(t_stglm), std(t_stglm));
    fprintf('    Rust stglm reduced:          %.2f ± %.2f s\n', mean(t_stglm_reduced), std(t_stglm_reduced));
    fprintf('    MATLAB dense:                %.2f ± %.2f s\n', mean(t_matlab_dense), std(t_matlab_dense));
    fprintf('    MATLAB semi-reduced:         %.2f ± %.2f s\n', mean(t_matlab_semi_reduced), std(t_matlab_semi_reduced));
    fprintf('    MATLAB reduced:               %.2f ± %.2f s\n', mean(t_matlab_reduced), std(t_matlab_reduced));
    if time_current_baseline
        fprintf('    Rust dense speedup:          %.1fx\n', mean(t_current) / mean(t_stglm));
        fprintf('    Rust reduced speedup:        %.1fx\n', mean(t_current) / mean(t_stglm_reduced));
        fprintf('    MATLAB dense vs current:     %.1fx\n', mean(t_current) / mean(t_matlab_dense));
        fprintf('    MATLAB semi-reduced vs current: %.1fx\n', mean(t_current) / mean(t_matlab_semi_reduced));
        fprintf('    MATLAB reduced vs current:   %.1fx\n', mean(t_current) / mean(t_matlab_reduced));
    end

    fprintf('\n  Permutations (%d perms):\n', n_perms);
    if time_current_baseline
        fprintf('    Current per-perm:            %.2f ± %.2f s\n', mean(t_current_perms), std(t_current_perms));
    else
        fprintf('    Current per-perm:            skipped\n');
    end
    fprintf('    Rust stglm per-perm:         %.2f ± %.2f s  (+ %.2f s prepare once)\n', ...
        mean(t_stglm_perms), std(t_stglm_perms), t_prepare);
    fprintf('    MATLAB semi-reduced per-perm: %.2f ± %.2f s  (+ %.2f s prepare once)\n', ...
        mean(t_matlab_semi_reduced_perms), std(t_matlab_semi_reduced_perms), t_prepare_matlab);
    fprintf('    MATLAB reduced per-perm:     %.2f ± %.2f s  (+ %.2f s prepare once)\n', ...
        mean(t_matlab_reduced_perms), std(t_matlab_reduced_perms), t_prepare_matlab);
    if time_current_baseline
        fprintf('    Rust speedup per-perm:       %.1fx\n', mean(t_current_perms) / mean(t_stglm_perms));
        fprintf('    MATLAB semi-reduced speedup: %.1fx\n', mean(t_current_perms) / mean(t_matlab_semi_reduced_perms));
        fprintf('    MATLAB reduced speedup:      %.1fx\n', mean(t_current_perms) / mean(t_matlab_reduced_perms));
        fprintf('    Total current:               %.2f s\n', sum(t_current_perms));
    end
    fprintf('    Total Rust stglm:            %.2f s\n', t_prepare + sum(t_stglm_perms));
    fprintf('    Total MATLAB semi-reduced:   %.2f s\n', t_prepare_matlab + sum(t_matlab_semi_reduced_perms));
    fprintf('    Total MATLAB reduced:        %.2f s\n', t_prepare_matlab + sum(t_matlab_reduced_perms));
end
if threading_summary.enabled
    fprintf('\n  Threading sweep (%d perms, batched fit_many, output=%s, block_size=%d):\n', ...
        threading_summary.permutation_count, threading_summary.output, threading_summary.block_size);
    fprintf('    Prepare:                     %.2f ± %.2f s over %d runs\n', ...
        threading_summary.prepare_mean, threading_summary.prepare_std, numel(threading_summary.prepare_times));
    fprintf('    MATLAB BLAS threads:         %d during sweep\n', threading_summary.matlab_thread_count_during);
    for ti = 1:numel(threading_summary.threads)
        thread_count = threading_summary.threads(ti);
        fprintf('    Rust stglm %d thread(s):      %.2f s total, %.3f s per-perm', ...
            thread_count, threading_summary.total_times(ti), threading_summary.per_perm_times(ti));
        if ti == 1
            fprintf('  baseline\n');
        else
            fprintf('  (%.2fx vs 1-thread, max|last perm diff| %.3g)\n', ...
                threading_summary.total_times(1) / threading_summary.total_times(ti), ...
                threading_summary.max_abs_diff_last_perm_vs_single(ti));
        end
    end
    fprintf('    MATLAB reduced threading:    skipped (no permutation multiprocessing implementation)\n');
end

%% =========================================================================
%% Local functions
%% =========================================================================
function design_pinv_row = build_pinv_rows(trial_dirs, trial_regs, nuisance_regs, n_dirs)
n_modeled    = numel(trial_dirs);
n_timepoints = size(trial_regs, 1);

memory_dir_sum = zeros(n_timepoints, n_dirs);
for di = 1:n_dirs
    mask = trial_dirs == di;
    if any(mask)
        memory_dir_sum(:, di) = sum(trial_regs(:, mask), 2);
    end
end

design_pinv_row = zeros(n_modeled, n_timepoints);
for mi = 1:n_modeled
    dir_idx      = trial_dirs(mi);
    memory_other = memory_dir_sum;
    memory_other(:, dir_idx) = memory_other(:, dir_idx) - trial_regs(:, mi);
    X_trial = [trial_regs(:, mi), memory_other, nuisance_regs, ones(n_timepoints, 1)];
    pinv_full = pinv(X_trial);
    design_pinv_row(mi, :) = pinv_full(1, :);
end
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

function setup = setup_full_pinv_dense(X, S, C, rank_tol, p, label_idx)
A = [X, S];
[Q, R, perm] = qr(A, 0);
diag_R = abs(diag(R));
tol = rank_tol * diag_R(1);
rank_A = sum(diag_R > tol);
R1 = triu(R(1:rank_A, 1:rank_A));
Q1 = Q(:, 1:rank_A);
A_pinv = zeros(size(A, 2), size(A, 1));
A_pinv(perm(1:rank_A), :) = R1 \ Q1';
coeff_c = A_pinv * C;
ata_inv = A_pinv * A_pinv';
V = C - A * coeff_c;
[r, valid] = scalar_corrections(A_pinv(p + (1:size(S, 2)), :), C, V, label_idx, rank_tol);
setup = struct();
setup.A = A;
setup.A_pinv = A_pinv;
setup.ata_inv = ata_inv;
setup.coeff_c = coeff_c;
setup.u_rows = A_pinv(p + (1:size(S, 2)), :);
setup.V = V;
setup.r = r;
setup.valid = valid;
setup.diagnostics = struct('rank', rank_A, 'rcond_estimate', rcond(A' * A), 'note', 'qr');
end

function setup = setup_full_pinv_reduced(X, S, C, rank_tol, p, label_idx)
A = [X, S];
[Q, R, perm] = qr(A, 0);
diag_R = abs(diag(R));
tol = rank_tol * diag_R(1);
rank_A = sum(diag_R > tol);
R1 = triu(R(1:rank_A, 1:rank_A));
Q1 = Q(:, 1:rank_A);
A_pinv = zeros(size(A, 2), size(A, 1));
A_pinv(perm(1:rank_A), :) = R1 \ Q1';
coeff_c = A_pinv * C;
ata = A' * A;
ata_inv = A_pinv * A_pinv';
u_rows = A_pinv(p + (1:size(S, 2)), :);
[r, valid] = scalar_corrections_from_projection(u_rows, C, coeff_c, ata, label_idx, rank_tol);
setup = struct();
setup.A = A;
setup.A_pinv = A_pinv;
setup.ata_inv = ata_inv;
setup.coeff_c = coeff_c;
setup.u_rows = u_rows;
setup.r = r;
setup.valid = valid;
setup.diagnostics = struct('rank', rank_A, 'rcond_estimate', rcond(A' * A), 'note', 'qr');
end

function betas = apply_full_dense(setup, Y, label_idx, voxel_chunk_size)
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_chunk = Y(:, idx);
    alpha_proj = setup.u_rows * y_chunk;
    p_flat = setup.V' * y_chunk;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
end

function betas = apply_full_semi_reduced(setup, Y, cache, label_idx, n_classes, ~, voxel_chunk_size)
v = size(Y, 2);
betas = zeros(numel(label_idx), v);
for chunk = chunk_ranges(v, voxel_chunk_size)
    idx = chunk{1};
    y_chunk = Y(:, idx);
    cty_chunk = cache.CTY(:, idx);
    sty_chunk = build_class_sum_rows(cty_chunk, label_idx, n_classes);
    aty_chunk = [cache.XTY(:, idx); sty_chunk];
    alpha_proj = setup.u_rows * y_chunk;
    p_flat = cty_chunk - setup.coeff_c' * aty_chunk;
    betas(:, idx) = assemble_betas(alpha_proj, label_idx, setup.r, p_flat);
end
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
    r(trial) = (1 - uc) ./ gram(trial);
end
end

function [r, valid] = scalar_corrections_from_projection(u_rows, C, coeff_c, ata, label_idx, rank_tol)
n = numel(label_idx);
c_norm_sq = sum(C .* C, 1)';
fitted_norm_sq = sum(coeff_c .* (ata * coeff_c), 1)';
gram = max(0, c_norm_sq - fitted_norm_sq);
pivot_floor = max(rank_tol * max(gram, 1), eps(class(gram)));
valid = gram > pivot_floor;
r = nan(n, 1);
for trial = 1:n
    if ~valid(trial)
        continue;
    end
    cls = label_idx(trial);
    uc = u_rows(cls, :) * C(:, trial);
    r(trial) = (1 - uc) ./ gram(trial);
end
end

function betas = assemble_betas(alpha_proj, label_idx, r, p_flat)
alpha_by_trial = alpha_proj(label_idx, :);
betas = alpha_by_trial + r .* p_flat;
betas(~isfinite(r), :) = NaN;
end

function print_beta_compare(name, lhs, rhs)
delta = lhs - rhs;
fprintf('  %-24s max |Δbeta| %.3e\n', name, max(abs(delta(:))));
fprintf('  %-24s RMSE        %.3e\n', '', sqrt(mean(delta(:).^2)));
fprintf('  %-24s Correlation %.10f\n', '', corr(lhs(:), rhs(:)));
end

function chunks = chunk_ranges(v, voxel_chunk_size)
if ~isfinite(voxel_chunk_size) || voxel_chunk_size <= 0 || voxel_chunk_size >= v
    chunks = {1:v};
    return;
end
starts = 1:voxel_chunk_size:v;
chunks = cell(1, numel(starts));
for ci = 1:numel(starts)
    start_idx = starts(ci);
    end_idx = min(v, start_idx + voxel_chunk_size - 1);
    chunks{ci} = start_idx:end_idx;
end
end

function [cleanup, previous] = maybe_limit_matlab_threads(target)
cleanup = [];
previous = current_matlab_thread_count();
if ~isfinite(previous)
    warning('compare_matlab_vs_rust_apply:matlabThreadsUnavailable', ...
        'maxNumCompThreads is unavailable; leaving MATLAB BLAS/LAPACK threads unchanged.');
    return;
end
maxNumCompThreads(target);
cleanup = onCleanup(@() maxNumCompThreads(previous)); %#ok<NASGU>
end

function value = current_matlab_thread_count()
if exist('maxNumCompThreads', 'builtin') == 5
    value = maxNumCompThreads;
else
    value = nan;
end
end

function path = diagnostics_path_for_npy(npy_path)
[folder, stem, ext] = fileparts(npy_path);
if strcmp(ext, '.npy')
    path = fullfile(folder, [stem '.status.npy']);
else
    path = [npy_path '.status.npy'];
end
end

function deleteTemporaryOutputs(paths)
if ischar(paths) || isstring(paths)
    paths = cellstr(paths);
end
for idx = 1:numel(paths)
    path = paths{idx};
    if exist(path, 'file')
        delete(path);
    end
end
end

function value = get_analysis_parameter(ap, field, default)
if isstruct(ap) && isfield(ap, field)
    value = ap.(field);
else
    value = default;
end
end

function ensure_external_repo_on_path(repo_root)
if ~isfolder(repo_root)
    error('External repo not found at %s', repo_root);
end
if ~any(strcmp(strsplit(path, pathsep), repo_root))
    addpath(genpath(repo_root));
end
git_dir = fullfile(repo_root, '.git');
if isfolder(git_dir)
    rmpath(genpath(git_dir));
end
end
