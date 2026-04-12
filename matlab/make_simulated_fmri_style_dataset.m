function data = make_simulated_fmri_style_dataset(output_path, config)
% make_simulated_fmri_style_dataset
% Create an fMRI-style scalar-basis dataset for benchmarking the MATLAB
% solve/apply reformulation scripts.
%
% The generated dataset has the fields expected by the comparison scripts:
%   X      (T x p)
%   C      (T x N)
%   Y      (T x V)
%   labels (N x 1) int32, 0-based
%
% Usage:
%   data = make_simulated_fmri_style_dataset();
%   data = make_simulated_fmri_style_dataset([], struct('voxel_count', 20000));
%   make_simulated_fmri_style_dataset('sim_fmri_style.mat', config);

if nargin < 1
    output_path = [];
end
if nargin < 2 && isstruct(output_path)
    config = output_path;
    output_path = [];
elseif nargin < 2
    config = struct();
end

config = normalize_config(config);
rng(config.seed, 'twister');

t = config.timepoints;
n = config.trial_count;
v = config.voxel_count;
k = config.class_count;
p = config.nuisance_count;
chunk_size = resolve_voxel_chunk_size(config.voxel_chunk_size, v);

labels = build_labels(n, k);
hrf = canonical_hrf(config.tr_seconds, config.hrf_duration_seconds);
onsets = build_onsets(t, numel(hrf), n, config.min_trial_gap);
C = build_trial_design(t, n, onsets, hrf);
X = build_nuisance_design(t, p, config);

trial_effects = build_trial_effects(labels, v, config);
nuisance_effects = config.nuisance_beta_std * randn(p, v);
Y = zeros(t, v);
for chunk = chunk_ranges(v, chunk_size)
    idx = chunk{1};
    y_chunk = X * nuisance_effects(:, idx) + C * trial_effects(:, idx);
    if config.noise_std > 0
        y_chunk = y_chunk + config.noise_std * randn(t, numel(idx));
    end
    Y(:, idx) = y_chunk;
end

data = struct();
data.X = X;
data.C = C;
data.Y = Y;
data.labels = labels;
data.reference_betas = reshape(trial_effects, [n, 1, v]);
data.true_betas = data.reference_betas;
data.summary = struct( ...
    'timepoints', t, ...
    'trial_count', n, ...
    'voxel_count', v, ...
    'class_count', k, ...
    'nuisance_count', p, ...
    'tr_seconds', config.tr_seconds, ...
    'hrf_duration_seconds', config.hrf_duration_seconds, ...
    'min_trial_gap', config.min_trial_gap, ...
    'voxel_chunk_size', chunk_size);

if ~isempty(output_path)
    save(output_path, '-struct', 'data', '-v7.3');
end

if nargout == 0 && isempty(output_path)
    clear data;
end
end

function config = normalize_config(config)
config = set_default(config, 'timepoints', 300);
config = set_default(config, 'trial_count', 180);
config = set_default(config, 'voxel_count', 100000);
config = set_default(config, 'class_count', 8);
config = set_default(config, 'nuisance_count', 6);
config = set_default(config, 'tr_seconds', 1.0);
config = set_default(config, 'hrf_duration_seconds', 32.0);
config = set_default(config, 'min_trial_gap', 0);
config = set_default(config, 'noise_std', 0.5);
config = set_default(config, 'nuisance_beta_std', 0.2);
config = set_default(config, 'class_beta_std', 0.5);
config = set_default(config, 'trial_beta_std', 0.1);
config = set_default(config, 'voxel_chunk_size', 8192);
config = set_default(config, 'seed', 0);

if config.class_count < 1
    error('make_simulated_fmri_style_dataset:classCount', ...
        'class_count must be at least 1.');
end
if config.class_count > config.trial_count
    error('make_simulated_fmri_style_dataset:classCount', ...
        'class_count=%d cannot exceed trial_count=%d.', ...
        config.class_count, config.trial_count);
end
if config.nuisance_count < 1
    error('make_simulated_fmri_style_dataset:nuisanceCount', ...
        'nuisance_count must be at least 1.');
end
end

function labels = build_labels(trial_count, class_count)
base = mod((0:trial_count - 1)', class_count);
perm = randperm(trial_count);
labels = int32(base(perm));
end

function hrf = canonical_hrf(tr_seconds, duration_seconds)
t = 0:tr_seconds:duration_seconds;
peak = gamma_kernel(t, 6, 1);
undershoot = gamma_kernel(t, 16, 1);
hrf = peak - (1 / 6) * undershoot;
hrf = hrf / max(abs(hrf));
hrf = hrf(:);
end

function values = gamma_kernel(t, shape, scale)
values = (t .^ (shape - 1)) .* exp(-t ./ scale) / (gamma(shape) * scale ^ shape);
end

function onsets = build_onsets(timepoints, kernel_len, trial_count, min_trial_gap)
candidate_onsets = 1:(min_trial_gap + 1):timepoints;
if numel(candidate_onsets) < trial_count
    error('make_simulated_fmri_style_dataset:onsets', ...
        ['timepoints=%d is too small for %d trials with min_trial_gap=%d. ' ...
         'Reduce the trial count or allow denser events.'], ...
        timepoints, trial_count, min_trial_gap);
end

sample_positions = round(linspace(1, numel(candidate_onsets), trial_count));
onsets = candidate_onsets(sample_positions)';
end

function C = build_trial_design(timepoints, trial_count, onsets, hrf)
C = zeros(timepoints, trial_count);
kernel_len = numel(hrf);
for trial = 1:trial_count
    start_idx = onsets(trial);
    stop_idx = min(timepoints, start_idx + kernel_len - 1);
    hrf_stop = stop_idx - start_idx + 1;
    C(start_idx:stop_idx, trial) = hrf(1:hrf_stop);
end
end

function X = build_nuisance_design(timepoints, nuisance_count, config)
time_axis = linspace(-1, 1, timepoints)';
cols = cell(nuisance_count, 1);
cols{1} = ones(timepoints, 1);

if nuisance_count >= 2
    cols{2} = zscore_or_zero(time_axis);
end
if nuisance_count >= 3
    cols{3} = zscore_or_zero(time_axis .^ 2);
end
for col = 4:nuisance_count
    frequency = ceil((col - 3) / 2);
    phase = 2 * pi * frequency * (0:timepoints - 1)' / max(timepoints - 1, 1);
    if mod(col, 2) == 0
        candidate = sin(phase);
    else
        candidate = cos(phase);
    end
    cols{col} = zscore_or_zero(candidate);
end

X = zeros(timepoints, nuisance_count);
for col = 1:nuisance_count
    X(:, col) = cols{col};
end

if isfield(config, 'extra_nuisance') && ~isempty(config.extra_nuisance)
    extra = double(config.extra_nuisance);
    if size(extra, 1) ~= timepoints
        error('make_simulated_fmri_style_dataset:extraNuisance', ...
            'extra_nuisance must have %d rows.', timepoints);
    end
    X = [X, extra];
end
end

function effects = build_trial_effects(labels, voxel_count, config)
label_idx = double(labels) + 1;
class_means = config.class_beta_std * randn(config.class_count, voxel_count);
trial_offsets = config.trial_beta_std * randn(numel(labels), voxel_count);
effects = class_means(label_idx, :) + trial_offsets;
end

function x = zscore_or_zero(x)
x = x(:);
x = x - mean(x);
scale = std(x);
if scale > 0
    x = x / scale;
else
    x(:) = 0;
end
end

function config = set_default(config, field_name, default_value)
if isfield(config, field_name)
    return;
else
    config.(field_name) = default_value;
end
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
