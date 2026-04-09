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

Run the Matlab smoke test:

```bash
/Applications/MATLAB_R2024b.app/bin/matlab -batch "cd('<repo-root>'); addpath('matlab'); addpath('matlab/tests'); runtests('matlab/tests/test_stglm_fit.m')"
```

Matlab layout:

- pass `C` as `T x B x N` for multi-basis inputs
- pass `C` as `T x N` for scalar `B == 1` inputs
