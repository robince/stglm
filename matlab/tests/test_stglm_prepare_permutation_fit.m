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

function testPreparedPermutationBatchCanWriteNpyOutput(testCase)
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

tmp = [tempname '.npy'];
cleanupFiles = onCleanup(@() deleteTemporaryOutputs(tmp)); %#ok<NASGU>
desc = perm.fit_many(labelings, struct('output', 'npy', 'path', tmp));

verifyEqual(testCase, desc.shape, [3 2 1 4], 'AbsTol', 0);

[mapped, info] = stglm_npy_mmap(desc.path);
diag = stglm_load_permutation_diagnostics(desc.diagnostics_path);
[betas_batch, diag_batch] = perm.fit_many(labelings);

verifyEqual(testCase, info.raw_shape, [3 2 1 4], 'AbsTol', 0);
verifySize(testCase, mapped, [4 1 2 3]);
verifyEqual(testCase, mapped, betas_batch, 'AbsTol', 1e-10);
verifyEqual(testCase, numel(diag), 3);
verifyEqual(testCase, diag(2).status, diag_batch(2).status);
end

function testPreparedPermutationBatchOptionsPreserveParallelEquality(testCase)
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
    0 1 0 0;
    1 0 0 1;
    0 1 1 1;
    1 0 1 0
]);

[serialBetas, serialDiag] = perm.fit_many(labelings, struct('num_threads', 1, 'block_size', 2));
[parallelBetas, parallelDiag] = perm.fit_many(labelings, struct('num_threads', 2, 'block_size', 2));

verifyEqual(testCase, parallelBetas, serialBetas, 'AbsTol', 1e-10);
verifyEqual(testCase, [parallelDiag.status], [serialDiag.status]);
end

function deleteTemporaryOutputs(path)
if exist(path, 'file')
    delete(path);
end
statusPath = strrep(path, '.npy', '.status.npy');
if exist(statusPath, 'file')
    delete(statusPath);
end
end
