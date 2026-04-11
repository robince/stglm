# stglm

## Development

Run Rust tests:

```bash
cargo test --workspace
```

Run the benchmark smoke suite before changing scalar-path logic or chunk sizing:

```bash
cargo bench -p stglm-core --bench class_lss
```

Build the Matlab MEX wrapper:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); build_mex"
```

On Windows (PowerShell):

```powershell
matlab -batch "cd('<repo-root>'); addpath('matlab'); build_mex"
```

Run the Matlab smoke test:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); addpath('matlab/tests'); runtests('matlab/tests/test_stglm_fit.m')"
```

Run the real-data smoke helper from Matlab after building the MEX wrapper:

```matlab
addpath('matlab');
data = load('my_dataset.mat');  % expects X, C, labels, Y, optional opts/reference_betas
result = stglm_smoke_real_data(data);
```

Generate a deterministic simulated dataset and run the Matlab smoke path:

```matlab
addpath('matlab');
data = stglm_simulated_data(struct('trial_count', 4, 'basis_count', 2, 'voxel_count', 3));
result = stglm_smoke_real_data(data);
```

Matlab layout:

- pass `C` as `T x B x N` for multi-basis inputs
- pass `C` as `T x N` for scalar `B == 1` inputs
