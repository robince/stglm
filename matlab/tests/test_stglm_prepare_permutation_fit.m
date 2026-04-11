function tests = test_stglm_prepare_permutation_fit
tests = functiontests(localfunctions);
end

function testPreparedPermutationFitMatchesOneShotFit(testCase)
X = ones(8, 1);
C = zeros(8, 2, 4);
C(:, 1, 1) = [1; 0.1; 0; 0; 0; 0; 0; 0];
C(:, 2, 1) = [0; 1; 0.2; 0; 0; 0; 0; 0];
C(:, 1, 2) = [0; 0; 1; 0.1; 0; 0; 0; 0];
C(:, 2, 2) = [0; 0; 0; 1; 0.2; 0; 0; 0];
C(:, 1, 3) = [0; 0; 0; 0; 1; 0.1; 0; 0];
C(:, 2, 3) = [0; 0; 0; 0; 0; 1; 0.2; 0];
C(:, 1, 4) = [0.5; 0; 0.1; 0; 0; 0; 0; 0];
C(:, 2, 4) = [0; 0.5; 0; 0.1; 0; 0; 0; 0];
labels = int32([0, 1, 0, 1]);
Y = reshape(1:16, 8, 2);

perm = stglm_prepare_permutation_fit(X, C, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 16));
cleanup = onCleanup(@() delete(perm)); %#ok<NASGU>

[betas_obs, diag_obs] = perm.fit(labels);
[betas_direct, diag_direct] = stglm_fit(X, C, labels, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 16));

verifyEqual(testCase, betas_obs, betas_direct, 'AbsTol', 1e-10);
verifyEqual(testCase, diag_obs.invalid_trial_count, diag_direct.invalid_trial_count);
verifyEqual(testCase, diag_obs.rank, diag_direct.rank);
end

function testPreparedPermutationBatchReturnsExpectedShapes(testCase)
X = ones(4, 1);
C = zeros(4, 1, 4);
C(:, 1, 1) = [1; 0; 0; 0];
C(:, 1, 2) = [0; 1; 0; 0];
C(:, 1, 3) = [0; 0; 1; 0];
C(:, 1, 4) = [0; 0; 0; 1];
Y = reshape(1:8, 4, 2);

perm = stglm_prepare_permutation_fit(X, C, Y, struct('rank_tol', 1e-10, 'voxel_chunk_size', 8));
cleanup = onCleanup(@() delete(perm)); %#ok<NASGU>

labelings = int32([
    0 0 1;
    1 1 0;
    0 2 1;
    1 3 0
]);

[betas_batch, diag_batch] = perm.fit_many(labelings);

verifySize(testCase, betas_batch, [4, 1, 2, 3]);
verifyEqual(testCase, numel(diag_batch), 3);
verifyTrue(testCase, diag_batch(2).status ~= 0);
end
