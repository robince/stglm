function tests = test_stglm_smoke_real_data
tests = functiontests(localfunctions);
end

function testSmokeHarnessRunsOnStructInput(testCase)
fixture = smallScalarFixture();

result = stglm_smoke_real_data(fixture);

verifySize(testCase, result.betas, [4, 1, 2]);
verifyClass(testCase, result.summary.trial_count, 'double');
verifyEqual(testCase, result.summary.trial_count, 4);
verifyEqual(testCase, result.summary.basis_count, 1);
verifyEqual(testCase, result.summary.voxel_count, 2);
verifyFalse(testCase, result.comparison.has_reference);
end

function testSmokeHarnessReportsReferenceAgreement(testCase)
fixture = smallScalarFixture();
reference = stglm_fit(fixture.X, fixture.C, fixture.labels, fixture.Y, fixture.opts);
fixture.reference_betas = reference;

result = stglm_smoke_real_data(fixture);

verifyEqual(testCase, result.diag.invalid_trial_count, uint64(0));
verifyTrue(testCase, result.comparison.has_reference);
verifyEqual(testCase, result.comparison.compared_count, 8);
verifyEqual(testCase, result.comparison.max_abs_error, 0, 'AbsTol', 1e-12);
verifyEqual(testCase, result.comparison.rmse, 0, 'AbsTol', 1e-12);
end

function testSmokeHarnessCountsTrialsInvalidInBoth(testCase)
fixture = singletonClassFixture();
reference = stglm_fit(fixture.X, fixture.C, fixture.labels, fixture.Y, fixture.opts);
reference(1, 1, 1) = reference(1, 1, 1) + 0.5;
fixture.reference_betas = reference;

result = stglm_smoke_real_data(fixture);

verifyEqual(testCase, result.diag.invalid_trial_count, uint64(1));
verifyEqual(testCase, result.comparison.compared_count, 4);
verifyEqual(testCase, result.comparison.both_nan_count, 2);
verifyEqual(testCase, result.comparison.nan_mismatch_count, 0);
verifyEqual(testCase, result.comparison.max_abs_error, 0.5, 'AbsTol', 1e-12);
verifyEqual(testCase, result.comparison.rmse, 0.25, 'AbsTol', 1e-12);
end

function testSmokeHarnessFlagsTrialInvalidInOnlyOne(testCase)
fixture = singletonClassFixture();
reference = stglm_fit(fixture.X, fixture.C, fixture.labels, fixture.Y, fixture.opts);
reference(2, :, :) = 0;
fixture.reference_betas = reference;

result = stglm_smoke_real_data(fixture);

verifyEqual(testCase, result.comparison.nan_mismatch_count, 2);
verifyTrue(testCase, isnan(result.comparison.max_abs_error));
verifyTrue(testCase, isnan(result.comparison.rmse));
end

function testSmokeHarnessReportsNaNWhenNothingIsComparable(testCase)
fixture = singletonClassFixture();
fixture.labels = int32([0, 1, 2]);
fixture.reference_betas = nan(3, 1, 2);

result = stglm_smoke_real_data(fixture);

verifyEqual(testCase, result.diag.invalid_trial_count, uint64(3));
verifyEqual(testCase, result.comparison.compared_count, 0);
verifyTrue(testCase, isnan(result.comparison.max_abs_error));
verifyTrue(testCase, isnan(result.comparison.rmse));
end

function fixture = smallScalarFixture()
% Each class needs at least two trials. The only trial of a class equals its
% class sum, so its beta cannot be estimated and is returned as NaN.
fixture.X = ones(6, 1);
fixture.C = eye(6, 4);
fixture.labels = int32([0, 1, 0, 1]);
fixture.Y = reshape(1:12, 6, 2);
fixture.opts = struct('rank_tol', 1e-10, 'voxel_chunk_size', 8);
end

function fixture = singletonClassFixture()
% Trial 2 is the only member of its class, so it is invalid.
fixture = smallScalarFixture();
fixture.C = fixture.C(:, 1:3);
fixture.labels = int32([0, 1, 0]);
end
