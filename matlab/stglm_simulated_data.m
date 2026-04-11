function data = stglm_simulated_data(config)
if nargin == 0
    config = struct();
end

timepoints = get_or_default(config, 'timepoints', 48);
trial_count = get_or_default(config, 'trial_count', 6);
basis_count = get_or_default(config, 'basis_count', 1);
voxel_count = get_or_default(config, 'voxel_count', 4);
requested_class_count = get_or_default(config, 'class_count', min(2, trial_count));
noise_std = get_or_default(config, 'noise_std', 0.0);
rank_tol = get_or_default(config, 'rank_tol', 1e-10);
voxel_chunk_size = get_or_default(config, 'voxel_chunk_size', 64);
class_count = min(requested_class_count, trial_count);

required_timepoints = trial_count * basis_count + 2;
if timepoints < required_timepoints
    error('stglm_simulated_data:timepoints', ...
        'timepoints=%d is too small for %d trials and %d bases; need at least %d.', ...
        timepoints, trial_count, basis_count, required_timepoints);
end
if class_count < 1
    error('stglm_simulated_data:classCount', 'class_count must be at least 1.');
end

X = ones(timepoints, 1);
C3 = zeros(timepoints, basis_count, trial_count);
labels = zeros(1, trial_count, 'int32');
reference_betas = zeros(trial_count, basis_count, voxel_count);

for trial = 1:trial_count
    labels(trial) = int32(mod(trial - 1, class_count));
    trial_offset = (trial - 1) * basis_count;
    for basis = 1:basis_count
        row = trial_offset + basis;
        C3(row, basis, trial) = 1.0;
        for voxel = 1:voxel_count
            reference_betas(trial, basis, voxel) = 0.25 * trial + 0.1 * basis + 0.05 * voxel;
        end
    end
end

Y = zeros(timepoints, voxel_count);
for voxel = 1:voxel_count
    nuisance = 0.2 * voxel;
    Y(:, voxel) = nuisance;
    for trial = 1:trial_count
        for basis = 1:basis_count
            Y(:, voxel) = Y(:, voxel) + C3(:, basis, trial) * reference_betas(trial, basis, voxel);
        end
    end
end

if noise_std > 0
    rng(0, 'twister');
    Y = Y + noise_std * randn(size(Y));
end

if basis_count == 1
    C = reshape(C3, timepoints, trial_count);
else
    C = C3;
end

data = struct();
data.X = X;
data.C = C;
data.labels = labels;
data.Y = Y;
data.opts = struct('rank_tol', rank_tol, 'voxel_chunk_size', voxel_chunk_size);
data.reference_betas = reference_betas;
data.true_betas = reference_betas;
data.summary = struct( ...
    'timepoints', timepoints, ...
    'trial_count', trial_count, ...
    'basis_count', basis_count, ...
    'voxel_count', voxel_count, ...
    'class_count', class_count, ...
    'noise_std', noise_std);
end

function value = get_or_default(config, name, default_value)
if isfield(config, name)
    value = config.(name);
else
    value = default_value;
end
end
