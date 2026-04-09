function varargout = stglm_fit(varargin)
if exist('stglm_fit_mex', 'file') ~= 3
    error('stglm_fit:notBuilt', 'Compile the MEX target with build_mex first.');
end

[varargout{1:nargout}] = stglm_fit_mex(varargin{:});
end
