function result = run_simulated_smoke(config)
if nargin == 0
    config = struct();
end

data = stglm_simulated_data(config);
result = stglm_smoke_real_data(data);

if nargout == 0
    fprintf('simulated smoke complete\n');
end
end
