---
name: Bug report
about: Create a report to help us identify any bug
title: "[bug] <short description>"
labels: 'bug'
assignees: ''

---

<!-- Please check the known problems in cuOpt first:
https://github.com/oximo-rs/cuopt-rs#known-problems-in-cuopt-2610 -->

**Describe the bug**
A clear and concise description of what the bug is.

**To Reproduce**
Steps to reproduce the behaviour. If possible, add a minimal model or an MPS file.

**Expected behaviour**
A clear and concise description of what you expected to happen.

**Environment**
- `cuopt-rs` version:
- cuOpt version and how you installed it (pip, conda, Docker...):
- OS (Linux, WSL2...):
- Rust version (`rustc --version`):
- GPU, driver and CUDA version (`nvidia-smi`):
- Local or remote solve (`CUOPT_REMOTE_HOST`):

**Cargo.toml**
Add your `Cargo.toml`, with the features of `cuopt-rs` that you use (`linked` or `runtime-loading`)

**Additional context**
Add any other context about the problem here, such as the solver log.
