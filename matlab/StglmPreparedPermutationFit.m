classdef StglmPreparedPermutationFit < handle
    properties (Access = private)
        handle_
        meta_
        x_
        c_
        y_
    end

    methods
        function obj = StglmPreparedPermutationFit(handle, meta, x, c, y)
            obj.handle_ = handle;
            obj.meta_ = meta;
            obj.x_ = x;
            obj.c_ = c;
            obj.y_ = y;
        end

        function [betas, diag] = fit(obj, labels)
            obj.requireLiveHandle();
            [betas, diag] = stglm_perm_mex('fit', obj.handle_, obj.meta_, labels);
        end

        function varargout = fit_many(obj, labelings, opts)
            obj.requireLiveHandle();
            if nargin < 3
                opts = struct();
            end
            [varargout{1:nargout}] = stglm_perm_mex('fit_many', obj.handle_, obj.meta_, labelings, opts);
        end

        function delete(obj)
            if isempty(obj.handle_) || isequal(obj.handle_, uint64(0))
                return;
            end

            try
                stglm_perm_mex('free', obj.handle_);
            catch
            end
            obj.handle_ = uint64(0);
        end
    end

    methods (Access = private)
        function requireLiveHandle(obj)
            if isempty(obj.handle_) || isequal(obj.handle_, uint64(0))
                error('StglmPreparedPermutationFit:deleted', 'Prepared permutation handle has already been released.');
            end
        end
    end
end
