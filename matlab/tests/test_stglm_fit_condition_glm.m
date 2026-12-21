function tests = test_stglm_fit_condition_glm
tests = functiontests(localfunctions);
end

function [X, S, Y] = firProblem(T, B, K, V, noise, seed)
rng(seed);
X = [ones(T, 1), linspace(-0.5, 0.5, T)'];
S = zeros(T, B, K);
onset = 4;
condition = 1;
while onset + B <= T
    for lag = 1:B
        S(onset + lag - 1, lag, condition) = S(onset + lag - 1, lag, condition) + 1;
    end
    condition = mod(condition, K) + 1;
    onset = onset + B + 2 + randi([0, 5]);
end
A = [X, reshape(S, T, B * K)];
Y = A * randn(size(A, 2), V) + noise * randn(T, V);
end

function [betas, gamma, rss] = referenceFit(X, S, Y)
[T, B, K] = size(S);
A = [X, reshape(S, T, B * K)];
coeffs = A \ Y;
P = size(X, 2);
gamma = coeffs(1:P, :);
% Column P + (k-1)*B + b of A is S(:, b, k), so the reshape gives B x K x V.
betas = permute(reshape(coeffs(P + 1:end, :), B, K, []), [2, 1, 3]);
rss = sum((Y - A * coeffs) .^ 2, 1)';
end

function testMatchesBackslash(testCase)
[X, S, Y] = firProblem(240, 4, 3, 5, 0.3, 1);
[betas, info] = stglm_fit_condition_glm(X, S, Y, 4);
[rb, rg, rr] = referenceFit(X, S, Y);

verifySize(testCase, betas, [3, 4, 5]);
verifySize(testCase, info.gamma, [2, 5]);
verifySize(testCase, info.rss, [5, 1]);
verifyEqual(testCase, betas, rb, 'AbsTol', 1e-8);
verifyEqual(testCase, info.gamma, rg, 'AbsTol', 1e-8);
verifyEqual(testCase, info.rss, rr, 'RelTol', 1e-8);
verifyEqual(testCase, info.rank, 14);
verifyEqual(testCase, info.column_count, 14);
verifyEqual(testCase, info.row_count, 240);
verifyEqual(testCase, info.rows_minus_rank, 226);
A = [X, reshape(S, 240, 12)];
verifyEqual(testCase, info.rcond, 1 / cond(A ./ sqrt(sum(A .^ 2, 1))), 'RelTol', 1e-8);
end

function testPooledFitAcceptsTwoDimensionalS(testCase)
[X, S, Y] = firProblem(200, 6, 1, 3, 0.2, 2);
verifyEqual(testCase, ndims(S), 2);  % MATLAB dropped the singleton K
betas = stglm_fit_condition_glm(X, S, Y, 6);
verifySize(testCase, betas, [1, 6, 3]);
verifyEqual(testCase, betas, referenceFit(X, S, Y), 'AbsTol', 1e-8);
end

function testScalarConditions(testCase)
[X, S, Y] = firProblem(200, 1, 3, 2, 0.2, 3);
verifySize(testCase, S, [200, 1, 3]);
betas = stglm_fit_condition_glm(X, S, Y, 1);
verifySize(testCase, betas, [3, 1, 2]);
verifyEqual(testCase, betas, referenceFit(X, S, Y), 'AbsTol', 1e-8);
end

function testBasisCountMustMatchS(testCase)
[X, S, Y] = firProblem(120, 3, 2, 1, 0.1, 4);
verifyError(testCase, @() stglm_fit_condition_glm(X, S, Y, 2), ...
    'stglm_fit_condition_glm:basisCount');
verifyError(testCase, @() stglm_fit_condition_glm(X, S, Y), ...
    'stglm_fit_condition_glm:nargin');
end

function testRankDeficientDesignNamesEveryColumnInvolved(testCase)
[X, S, Y] = firProblem(120, 2, 2, 1, 0.1, 5);
bad = S;
bad(:, 1, 2) = 2 * X(:, 1) - S(:, 2, 1);
err = captureError(testCase, @() stglm_fit_condition_glm(X, bad, Y, 2));
verifyEqual(testCase, err.identifier, 'stglm_fit_condition_glm:rankDeficient');
verifySubstring(testCase, err.message, 'rank 5 for 6 columns');
verifySubstring(testCase, err.message, ...
    'dependent: X column 1, S condition 1 basis 2, S condition 2 basis 1.');

bad = S;
bad(:, 2, 2) = 0;
err = captureError(testCase, @() stglm_fit_condition_glm(X, bad, Y, 2));
verifyEqual(testCase, err.identifier, 'stglm_fit_condition_glm:rankDeficient');
verifySubstring(testCase, err.message, 'all-zero columns: S condition 2 basis 2');
end

function testRejectsBadInputs(testCase)
[X, S, Y] = firProblem(120, 3, 2, 2, 0.1, 4);
bad = Y;
bad(1) = NaN;
verifyError(testCase, @() stglm_fit_condition_glm(X, S, bad, 3), ...
    'stglm_fit_condition_glm:nonFinite');
verifyError(testCase, @() stglm_fit_condition_glm(X, S, Y(1:end - 1, :), 3), ...
    'stglm_fit_condition_glm:shape');
verifyError(testCase, @() stglm_fit_condition_glm(X(1:7, :), S(1:7, :, :), Y(1:7, :), 3), ...
    'stglm_fit_condition_glm:shape');
verifyError(testCase, @() stglm_fit_condition_glm(X, S, Y, 3, struct('voxel_chunk_size', 0)), ...
    'stglm_fit_condition_glm:opts');
end

function err = captureError(testCase, action)
err = MException('test:none', 'no error');
try
    action();
catch err
end
verifyNotEqual(testCase, err.identifier, 'test:none');
end

% The next two tests and SharedReferenceTests in python/tests/test_condition_glm.py
% check the same fixture to the same tolerance. Change both together.
function [in, want] = loadSharedReference()
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
data = jsondecode(fileread(fullfile(root, 'tests', 'fixtures', 'condition_glm.json')));
in = data.inputs;
in.C = permute(in.C, [3, 2, 1]);                       % (n,b,t) to (T,B,N)
want = data.expected;
want.betas = permute(want.betas, [3, 2, 1]);           % (v,b,k) to (K,B,V)
want.gamma = want.gamma';                              % (v,p) to (P,V)
want.trial_betas = permute(want.trial_betas, [3, 2, 1]);
end

function testMatchesSharedReference(testCase)
[in, want] = loadSharedReference();
[S, ids] = stglm_sum_condition_blocks(in.C, in.labels);
[betas, info] = stglm_fit_condition_glm(in.X, S, in.Y, size(S, 2));
verifyEqual(testCase, ids, want.condition_ids);
verifyEqual(testCase, betas, want.betas, 'AbsTol', 1e-8);
verifyEqual(testCase, info.gamma, want.gamma, 'AbsTol', 1e-8);
verifyEqual(testCase, info.rss, want.rss, 'RelTol', 1e-8);
verifyEqual(testCase, info.rcond, want.rcond, 'RelTol', 1e-8);
end

function testSingleTrialBetasAreConditionPlusCorrection(testCase)
[in, want] = loadSharedReference();
[S, ids] = stglm_sum_condition_blocks(in.C, in.labels);
[T, B, K] = size(S);
P = size(in.X, 2);
N = numel(in.labels);
alpha = stglm_fit_condition_glm(in.X, S, in.Y, B);
[~, classes] = ismember(in.labels, ids);
A = [in.X, reshape(S, T, B * K)];
Apinv = pinv(A);
rebuilt = zeros(N, B, size(in.Y, 2));
for i = 1:N
    g = classes(i);
    Ci = in.C(:, :, i);
    Vi = Ci - A * (Apinv * Ci);
    M = Apinv(P + (g - 1) * B + (1:B), :) * Ci;
    correction = (eye(B) - M) * ((Ci' * Vi) \ (Vi' * in.Y));
    rebuilt(i, :, :) = reshape(alpha(g, :, :), B, []) + correction;
end
verifyEqual(testCase, rebuilt, want.trial_betas, 'AbsTol', 1e-8);

single = stglm_fit(in.X, in.C, int32(classes - 1), in.Y, struct());
verifyEqual(testCase, single, rebuilt, 'AbsTol', 1e-8);
end

function testColumnUnitsDoNotAffectRank(testCase)
[X, S, Y] = firProblem(200, 3, 2, 2, 0.1, 6);
[base, baseInfo] = stglm_fit_condition_glm(X, S, Y, 3);
X(:, 2) = X(:, 2) * 1e8;
[scaled, scaledInfo] = stglm_fit_condition_glm(X, S * 1e-6, Y, 3);
verifyEqual(testCase, scaledInfo.rank, baseInfo.rank);
verifyEqual(testCase, scaled * 1e-6, base, 'RelTol', 1e-7, 'AbsTol', 1e-9);
end

function testChunkSizeDoesNotChangeResults(testCase)
[X, S, Y] = firProblem(160, 3, 2, 7, 0.3, 7);
base = stglm_fit_condition_glm(X, S, Y, 3, struct('voxel_chunk_size', 1000));
small = stglm_fit_condition_glm(X, S, Y, 3, struct('voxel_chunk_size', 2));
verifyEqual(testCase, small, base, 'AbsTol', 1e-12);
end

function testSumConditionBlocks(testCase)
rng(8);
C = randn(30, 2, 6);
labels = [4, 0, 4, 9, 0, 4];
[S, ids] = stglm_sum_condition_blocks(C, labels);
verifyEqual(testCase, ids, [0; 4; 9]);
verifySize(testCase, S, [30, 2, 3]);
verifyEqual(testCase, S(:, :, 1), C(:, :, 2) + C(:, :, 5), 'AbsTol', 1e-12);
verifyEqual(testCase, S(:, :, 2), C(:, :, 1) + C(:, :, 3) + C(:, :, 6), 'AbsTol', 1e-12);
verifyEqual(testCase, S(:, :, 3), C(:, :, 4), 'AbsTol', 1e-12);
end

function testSumConditionBlocksKeepsLabelClassAndValue(testCase)
C = reshape(1:12, 4, 3);
big = intmax('uint64');  % does not fit in int64 or double
[S, ids] = stglm_sum_condition_blocks(C, [big, uint64(0), big]);
verifyEqual(testCase, ids, [uint64(0); big]);
verifyEqual(testCase, S(:, 1, 2), C(:, 1) + C(:, 3));
end

function testSumConditionBlocksScalarAndSingleTrial(testCase)
C = reshape(1:12, 4, 3);
S = stglm_sum_condition_blocks(C, int32([1, 1, 2]));
verifySize(testCase, S, [4, 1, 2]);
verifyEqual(testCase, S(:, 1, 1), C(:, 1) + C(:, 2));

S = stglm_sum_condition_blocks(C, 7);  % one trial with three basis columns
verifySize(testCase, S, [4, 3]);
verifyEqual(testCase, S, C);
end

function testSumThenFitMatchesReference(testCase)
[X, S, Y] = firProblem(200, 3, 2, 2, 0.2, 9);
C = cat(3, S * 0.25, S * 0.75);
[Ssum, ids] = stglm_sum_condition_blocks(C, [0, 1, 0, 1]);
verifyEqual(testCase, ids, [0; 1]);
verifyEqual(testCase, Ssum, S, 'AbsTol', 1e-12);
betas = stglm_fit_condition_glm(X, Ssum, Y, 3);
verifyEqual(testCase, betas, referenceFit(X, S, Y), 'AbsTol', 1e-8);
end
