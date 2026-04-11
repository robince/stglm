function tests = test_stglm_simulated_data
tests = functiontests(localfunctions);
end

function testSimulatedScalarFixtureRecoversReferenceBetas(testCase)
data = stglm_simulated_data(struct( ...
    'timepoints', 24, ...
    'trial_count', 4, ...
    'basis_count', 1, ...
    'voxel_count', 3, ...
    'noise_std', 0.0));

[betas, diag] = stglm_fit(data.X, data.C, data.labels, data.Y, data.opts);

verifySize(testCase, betas, [4, 1, 3]);
verifyEqual(testCase, diag.invalid_trial_count, uint64(0));
verifyEqual(testCase, betas, data.reference_betas, 'AbsTol', 1e-10);
end

function testSimulatedBlockFixtureFeedsSmokeHarness(testCase)
data = stglm_simulated_data(struct( ...
    'timepoints', 36, ...
    'trial_count', 4, ...
    'basis_count', 2, ...
    'voxel_count', 2, ...
    'noise_std', 0.0));

result = stglm_smoke_real_data(data);

verifySize(testCase, result.betas, [4, 2, 2]);
verifyTrue(testCase, result.comparison.has_reference);
verifyLessThanOrEqual(testCase, result.comparison.max_abs_error, 1e-10);
end

function testSimulatedClassCountClampsToTrialCount(testCase)
data = stglm_simulated_data(struct( ...
    'trial_count', 4, ...
    'class_count', 12));

verifyEqual(testCase, data.summary.class_count, 4);
verifyEqual(testCase, numel(unique(double(data.labels))), 4);
end
