function [S, condition_ids] = stglm_sum_condition_blocks(C, labels)
%STGLM_SUM_CONDITION_BLOCKS  Sum trial blocks by label into condition blocks.
%   [S, condition_ids] = STGLM_SUM_CONDITION_BLOCKS(C, labels)
%
%   Inputs:
%     C      - (T x B x N) trial blocks, or (T x N) when B = 1, as for
%              STGLM_FIT. A single trial with B > 1 may arrive as T x B,
%              which is recognised from numel(labels) = 1.
%     labels - N integer-valued labels. They need not be contiguous or start
%              at zero, so combined labels such as run*K + condition work.
%
%   Outputs:
%     S             - (T x B x K) summed condition blocks, for use with
%                     STGLM_FIT_CONDITION_GLM(X, S, Y, B)
%     condition_ids - (K x 1) sorted label value of each condition in S.
%                     Absent labels are omitted rather than returned as zero
%                     blocks.
%
%   See also STGLM_FIT_CONDITION_GLM.

if ~isnumeric(C) || ~isreal(C) || issparse(C) || ndims(C) > 3
    error('stglm_sum_condition_blocks:cType', 'C must be a real full T x B x N or T x N array.');
end
labels = labels(:);
n = numel(labels);
if n == 0
    error('stglm_sum_condition_blocks:labels', 'labels must not be empty.');
end
if ~isnumeric(labels) || any(~isfinite(double(labels))) || any(double(labels) ~= round(double(labels)))
    error('stglm_sum_condition_blocks:labels', 'labels must be integer valued.');
end

t = size(C, 1);
if ndims(C) == 3
    b = size(C, 2);
    if size(C, 3) ~= n
        error('stglm_sum_condition_blocks:labelsLength', ...
            'size(C, 3) is %d but there are %d labels.', size(C, 3), n);
    end
elseif size(C, 2) == n
    b = 1;  % T x N scalar trial blocks
elseif n == 1
    b = size(C, 2);  % a single trial with B columns
else
    error('stglm_sum_condition_blocks:labelsLength', ...
        'C is %d x %d but there are %d labels.', size(C, 1), size(C, 2), n);
end
C = reshape(double(C), t, b, n);

[condition_ids, ~, idx] = unique(labels, 'sorted');
k = numel(condition_ids);
S = zeros(t, b, k);
for trial = 1:n
    S(:, :, idx(trial)) = S(:, :, idx(trial)) + C(:, :, trial);
end
end
