# stglm

## Development

Run Rust tests:

```bash
cargo test --workspace
```

Matlab wrapper scaffold:

```matlab
addpath('matlab');
build_mex
```

At this stage `build_mex` is an intentional placeholder and raises `build_mex:missingSources` until the MEX sources are implemented in a later task.
