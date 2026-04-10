function tests = test_stglm_smoke_real_data
tests = functiontests(localfunctions);
end

function testSmokeHarnessRunsOnStructInput(testCase)
fixture = smallScalarFixture();

result = stglm_smoke_real_data(fixture);

verifySize(testCase, result.betas, [3, 1, 2]);
verifyClass(testCase, result.summary.trial_count, 'double');
verifyEqual(testCase, result.summary.trial_count, 3);
verifyEqual(testCase, result.summary.basis_count, 1);
verifyEqual(testCase, result.summary.voxel_count, 2);
verifyFalse(testCase, result.comparison.has_reference);
end

function testSmokeHarnessReportsReferenceAgreement(testCase)
fixture = smallScalarFixture();
reference = stglm_fit(fixture.X, fixture.C, fixture.labels, fixture.Y, fixture.opts);
fixture.reference_betas = reference;

result = stglm_smoke_real_data(fixture);

verifyTrue(testCase, result.comparison.has_reference);
verifyEqual(testCase, result.comparison.max_abs_error, 0, 'AbsTol', 1e-12);
verifyEqual(testCase, result.comparison.rmse, 0, 'AbsTol', 1e-12);
end

function fixture = smallScalarFixture()
fixture.X = ones(6, 1);
fixture.C = zeros(6, 3);
fixture.C(:, 1) = [1; 0; 0; 0; 0; 0];
fixture.C(:, 2) = [0; 1; 0; 0; 0; 0];
fixture.C(:, 3) = [0; 0; 1; 0; 0; 0];
fixture.labels = int32([0, 1, 0]);
fixture.Y = reshape(1:12, 6, 2);
fixture.opts = struct('rank_tol', 1e-10, 'voxel_chunk_size', 8);
end
