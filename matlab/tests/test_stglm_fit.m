function tests = test_stglm_fit
tests = functiontests(localfunctions);
end

function testSmallProblemReturnsExpectedShapeForThreeDimensionalC(testCase)
X = ones(6, 1);
C = zeros(6, 1, 3);
C(:, 1, 1) = [1; 0; 0; 0; 0; 0];
C(:, 1, 2) = [0; 1; 0; 0; 0; 0];
C(:, 1, 3) = [0; 0; 1; 0; 0; 0];
labels = int32([0, 1, 0]);
Y = reshape(1:24, 6, 4);

[betas, diag] = stglm_fit(X, C, labels, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 16));

verifySize(testCase, betas, [3, 1, 4]);
verifyClass(testCase, betas, 'double');
verifyClass(testCase, diag.invalid_trial_count, 'uint64');
verifyClass(testCase, diag.rank, 'uint64');
verifyClass(testCase, diag.rcond_estimate, 'double');
end

function testAcceptsTwoDimensionalCWhenBasisIsOne(testCase)
X = ones(6, 1);
C = zeros(6, 3);
C(:, 1) = [1; 0; 0; 0; 0; 0];
C(:, 2) = [0; 1; 0; 0; 0; 0];
C(:, 3) = [0; 0; 1; 0; 0; 0];
labels = int32([0, 1, 0]);
Y = reshape(1:12, 6, 2);

betas = stglm_fit(X, C, labels, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 8));

verifySize(testCase, betas, [3, 1, 2]);
end

function testRejectsLabelsLengthMismatch(testCase)
X = ones(6, 1);
C = zeros(6, 1, 3);
labels = int32([0, 1]);
Y = reshape(1:6, 6, 1);

verifyError(testCase, @() stglm_fit(X, C, labels, Y, struct()), 'stglm_fit:labelsLength');
end

function testRejectsTwoDimensionalCWhenColumnsDoNotMatchTrialCount(testCase)
X = ones(6, 1);
C = zeros(6, 2);
labels = int32([0, 1, 0]);
Y = reshape(1:6, 6, 1);

verifyError(testCase, @() stglm_fit(X, C, labels, Y, struct()), 'stglm_fit:labelsLength');
end
