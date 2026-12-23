function tests = test_stglm_hrf
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
here = fileparts(mfilename('fullpath'));
file = fullfile(here, '..', '..', 'tests', 'fixtures', 'hrf_design.json');
testCase.TestData.fixture = jsondecode(fileread(file));
end

function C = buildFromFixture(testCase, basis)
d = testCase.TestData.fixture;
opts = struct('onset_runs', d.onset_runs, 'frame_runs', d.frame_runs);
C = stglm_trial_regressors(d.onsets, d.frame_times, basis, opts);
end

function verifyMatchesFixture(testCase, C, expected, tol)
% The fixture is N x B x T and MATLAB uses T x B x N.
verifyEqual(testCase, C, permute(double(expected), [3, 2, 1]), 'AbsTol', tol);
end

function testFirMatchesFixture(testCase)
d = testCase.TestData.fixture;
C = buildFromFixture(testCase, stglm_fir_basis(d.fir.window, d.fir.bin_width));
verifyMatchesFixture(testCase, C, d.C_fir, 0);
end

function testBsplineMatchesFixture(testCase)
d = testCase.TestData.fixture;
opts = struct('zero_start', d.bspline.zero_start, 'zero_end', d.bspline.zero_end);
C = buildFromFixture(testCase, stglm_bspline_basis(d.bspline.window, d.bspline.n_basis, opts));
verifyMatchesFixture(testCase, C, d.C_bspline, 1e-12);
end

function testTemplateMatchesFixture(testCase)
d = testCase.TestData.fixture;
C = buildFromFixture(testCase, stglm_template_basis(d.template.lags, d.template.values));
verifyMatchesFixture(testCase, C, d.C_template, 1e-12);
end

function testFirBinsAreHalfOpenDespiteRounding(testCase)
basis = stglm_fir_basis([0, 20], 0.1);
verifyEqual(testCase, basis.n_basis, 200);
for onset = 0:7.3:1000
    lags = (onset + (0:199) * 0.1) - onset;
    verifyEqual(testCase, stglm_evaluate_basis(basis, lags), eye(200));
end
verifyEqual(testCase, stglm_evaluate_basis(basis, [-0.01, 20]), zeros(2, 200));
end

function testBsplineEndConditions(testCase)
for zeroStart = [false, true]
    for zeroEnd = [false, true]
        opts = struct('zero_start', zeroStart, 'zero_end', zeroEnd);
        basis = stglm_bspline_basis([-2, 10], 7, opts);
        values = stglm_evaluate_basis(basis, [-2, 10, -2.1, 10.1]);
        verifySize(testCase, values, [4, 7]);
        verifyEqual(testCase, sum(values, 2), double([~zeroStart; ~zeroEnd; 0; 0]), 'AbsTol', 1e-12);
    end
end
end

function testInvalidBases(testCase)
verifyError(testCase, @() stglm_fir_basis([0, 1], 0.3), 'stglm_fir_basis:binWidth');
verifyError(testCase, @() stglm_fir_basis([2, 1], 0.5), 'stglm_fir_basis:window');
verifyError(testCase, @() stglm_bspline_basis([0, 1], 3), 'stglm_bspline_basis:basisCount');
verifyError(testCase, @() stglm_bspline_basis([0, 1], 5, struct('zeroStart', true)), ...
    'stglm_bspline_basis:opts');
verifyError(testCase, @() stglm_template_basis([0, 0, 1], [1, 2, 3]), 'stglm_template_basis:lags');
verifyError(testCase, @() stglm_template_basis([0, 1], [1, 2, 3]), 'stglm_template_basis:values');
verifyError(testCase, @() stglm_evaluate_basis('fir', 0), 'stglm_evaluate_basis:basis');
end

function testTimingMistakesAreReported(testCase)
basis = stglm_fir_basis([0, 4], 1);
frames = 0:99;
verifyError(testCase, @() stglm_trial_regressors([5, 20000], frames, basis), ...
    'stglm_trial_regressors:noResponse');
verifyError(testCase, @() stglm_trial_regressors(5, [frames, frames], basis), ...
    'stglm_trial_regressors:frameTimes');
verifyError(testCase, @() stglm_trial_regressors(5, frames, basis, struct('onset_runs', 1)), ...
    'stglm_trial_regressors:runs');
verifyError(testCase, @() stglm_trial_regressors(5, frames, basis, ...
    struct('onset_runs', 2, 'frame_runs', ones(1, 100))), 'stglm_trial_regressors:runs');
verifyError(testCase, @() stglm_trial_regressors([5, 10], frames, stglm_fir_basis([0, 4], 0.5)), ...
    'stglm_trial_regressors:unusedBasis');
end

function testConditionCurvesThenTrialAmplitudes(testCase)
% One design step feeds both fits, and the curve comes back out.
rng(4);
frameTimes = repmat((0:1499) * 0.2, 1, 2);
frameRuns = repelem([1, 2], 1500);
onsets = [2 + cumsum(4 + 7 * rand(1, 34)), 2 + cumsum(4 + 7 * rand(1, 34))];
runs = struct('onset_runs', repelem([1, 2], 34), 'frame_runs', frameRuns);
labels = repmat([0, 1], 1, 34);
X = double([frameRuns' == 1, frameRuns' == 2]);
amplitudes = 1 + 1.5 * labels';
fine = linspace(0, 12, 2401);
Ctrue = stglm_trial_regressors(onsets, frameTimes, stglm_template_basis(fine, trueHrf(fine)), runs);
signal = reshape(Ctrue, 3000, 68) * amplitudes;
Y = [10 + signal, 20 - signal];

lags = 0:0.1:12;
basis = stglm_bspline_basis([0, 12], 12, struct('zero_start', true));
C = stglm_trial_regressors(onsets, frameTimes, basis, runs);
S = stglm_sum_condition_blocks(C, labels);
betas = stglm_fit_condition_glm(X, S, Y, basis.n_basis);
curves = stglm_hrf_curve(basis, betas, lags);
verifySize(testCase, curves, [2, numel(lags), 2]);
verifyEqual(testCase, curves(:, :, 1), [1; 2.5] * trueHrf(lags), 'AbsTol', 2e-3);
verifyEqual(testCase, curves(:, :, 2), -[1; 2.5] * trueHrf(lags), 'AbsTol', 2e-3);

% The estimated curve becomes the regressor for single-trial fitting.
C1 = stglm_trial_regressors(onsets, frameTimes, stglm_template_basis(lags, curves(1, :, 1)), runs);
trialBetas = stglm_fit(X, C1, int32(labels), Y, struct());
verifySize(testCase, trialBetas, [68, 1, 2]);
verifyEqual(testCase, trialBetas(:, 1, 1), amplitudes, 'AbsTol', 2e-2);

% Single-trial betas of the full basis convert the same way.
full = stglm_fit(X, C, int32(labels), Y, struct());
verifySize(testCase, stglm_hrf_curve(basis, full, lags), [68, numel(lags), 2]);
end

function testSingleOnsetWithSeveralBasisFunctions(testCase)
% MATLAB drops the trial dimension of C here, so T x B x 1 becomes T x B.
frames = (0:59)';
basis = stglm_fir_basis([0, 4], 1);
C = stglm_trial_regressors(3, frames, basis);
verifySize(testCase, C, [60, 4]);
X = [ones(60, 1), frames];
Y = [sin(frames), sqrt(frames)];

% A trial that is alone in its class is reported as invalid, as in Python.
[betas, diag] = stglm_fit(X, C, int32(0), Y, struct());
verifySize(testCase, betas, [1, 4, 2]);
verifyEqual(testCase, diag.invalid_trial_count, uint64(1));
verifyTrue(testCase, all(isnan(betas(:))));

% The condition GLM gives the estimate for a single event.
S = stglm_sum_condition_blocks(C, 0);
betas = stglm_fit_condition_glm(X, S, Y, basis.n_basis);
expected = [X, C] \ Y;
verifyEqual(testCase, reshape(betas, 4, 2), expected(3:6, :), 'AbsTol', 1e-10);
end

function testFirCurveIsItsBetas(testCase)
basis = stglm_fir_basis([0, 3], 1);
betas = reshape(1:12, 2, 3, 2);
verifyEqual(testCase, stglm_hrf_curve(basis, betas, [0.5, 1.5, 2.5]), betas);
verifyError(testCase, @() stglm_hrf_curve(basis, zeros(2, 4, 2), 0.5), 'stglm_hrf_curve:betas');
end

function h = trueHrf(lags)
h = (lags > 0 & lags < 12) .* sin(pi * lags / 12) .^ 2 .* exp(-lags / 6);
end
