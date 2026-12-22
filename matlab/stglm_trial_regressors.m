function C = stglm_trial_regressors(onsets, frame_times, basis, opts)
%STGLM_TRIAL_REGRESSORS  Build the trial regressors C from event onsets.
%   C = STGLM_TRIAL_REGRESSORS(onsets, frame_times, basis)
%   C = STGLM_TRIAL_REGRESSORS(onsets, frame_times, basis, opts)
%
%   Inputs:
%     onsets      - N event onsets in seconds. They may fall between frames:
%                   each regressor is the basis evaluated at frame_time - onset.
%     frame_times - T frame times in seconds, the rows of Y, on the same clock
%     basis       - struct from STGLM_FIR_BASIS, STGLM_BSPLINE_BASIS or
%                   STGLM_TEMPLATE_BASIS
%     opts        - (optional) struct for concatenated runs, with both fields:
%                     onset_runs - run number of each onset
%                     frame_runs - run number of each frame
%                   A response then never carries over into another run, and
%                   times may restart at zero in every run.
%
%   Output:
%     C - (T x B x N) double. Pass it to STGLM_FIT for single-trial betas, or
%         through STGLM_SUM_CONDITION_BLOCKS to STGLM_FIT_CONDITION_GLM for one
%         response per condition. B is basis.n_basis.
%
%   Event durations are not used. The basis describes the response to the whole
%   event, so its window should cover the event and the recovery after it.
%
%   See also STGLM_HRF_CURVE, STGLM_SUM_CONDITION_BLOCKS, STGLM_FIT.

narginchk(3, 4);
if nargin < 4 || isempty(opts)
    opts = struct();
end
if ~isstruct(opts) || ~isscalar(opts)
    error('stglm_trial_regressors:opts', 'opts must be a scalar struct.');
end
unknown = setdiff(fieldnames(opts), {'onset_runs', 'frame_runs'});
if ~isempty(unknown)
    error('stglm_trial_regressors:opts', ...
        'Unknown option opts.%s. Use onset_runs and frame_runs.', unknown{1});
end
onsets = timeVector(onsets, 'onsets');
times = timeVector(frame_times, 'frame_times');
N = numel(onsets);
T = numel(times);
if isfield(opts, 'onset_runs') ~= isfield(opts, 'frame_runs')
    error('stglm_trial_regressors:runs', 'Pass both opts.onset_runs and opts.frame_runs, or neither.');
end
if isfield(opts, 'onset_runs')
    onsetRuns = runVector(opts.onset_runs, 'onset_runs', N, 'onsets');
    frameRuns = runVector(opts.frame_runs, 'frame_runs', T, 'frame_times');
else
    onsetRuns = ones(N, 1);
    frameRuns = ones(T, 1);
end
for run = unique(frameRuns)'
    if any(diff(times(frameRuns == run)) <= 0)
        error('stglm_trial_regressors:frameTimes', ...
            ['frame_times must increase within each run. For concatenated runs, ' ...
            'pass opts.onset_runs and opts.frame_runs.']);
    end
end

% The first call also checks that basis is valid.
B = size(stglm_evaluate_basis(basis, 0), 2);
slack = 1e-3 * diff(basis.window);
C = zeros(T, B, N);
for trial = 1:N
    frames = frameRuns == onsetRuns(trial);
    if ~any(frames)
        error('stglm_trial_regressors:runs', ...
            'onset_runs(%d) is %g, which is not in frame_runs.', trial, onsetRuns(trial));
    end
    % Only frames near the window can be non-zero. The basis decides the edges.
    lags = times - onsets(trial);
    near = frames & lags >= basis.window(1) - slack & lags <= basis.window(2) + slack;
    if any(near)
        C(near, :, trial) = stglm_evaluate_basis(basis, lags(near));
    end
end

nonzero = reshape(any(C ~= 0, 1), B, N);
empty = find(~any(nonzero, 1));
if ~isempty(empty)
    error('stglm_trial_regressors:noResponse', ...
        ['no frames show a response to trial %d (onset %g s), and %d other trials. Check ' ...
        'that onsets and frame_times are both in seconds on the same clock.'], ...
        empty(1), onsets(empty(1)), numel(empty) - 1);
end
unused = find(~any(nonzero, 2));
if ~isempty(unused)
    error('stglm_trial_regressors:unusedBasis', ...
        ['basis function %d is zero at every frame for every trial. Check that bin_width ' ...
        'is not shorter than the time between frames, and that the window does not run ' ...
        'past the end of the data.'], unused(1));
end
end

function value = timeVector(value, name)
if ~isnumeric(value) || ~isreal(value) || ~isvector(value) || ~all(isfinite(value))
    error('stglm_trial_regressors:times', '%s must be a non-empty vector of finite times.', name);
end
value = double(value(:));
end

function value = runVector(value, name, count, partner)
if ~isnumeric(value) || ~isreal(value) || numel(value) ~= count || ...
        ~all(isfinite(double(value(:)))) || any(double(value(:)) ~= round(double(value(:))))
    error('stglm_trial_regressors:runs', ...
        '%s must hold one integer per entry of %s (%d).', name, partner, count);
end
value = double(value(:));
end
