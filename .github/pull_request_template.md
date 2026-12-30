## Description

<!-- Provide a brief description of the changes in this PR -->

## Checklist

- [ ] I have updated the documentation accordingly (`README.md`, `API.md`, doc comments)
- [ ] I have added tests that cover my changes
- [ ] I have run `cargo fmt --all` and `cargo clippy --workspace --no-default-features --features runtime-loading --all-targets` to ensure code quality
- [ ] All CPU tests pass (`cargo test --workspace --no-default-features --features runtime-loading`, requires `clang`)
<!-- The following tests require additional setup (cuOpt and an NVIDIA GPU) and are skipped in CI.
If you don't have the required setup, you can skip these tests, but they should be run locally before merging.
A reviewer will run these tests manually. -->
- [ ] `cargo gpu-test` passes (requires cuOpt, an NVIDIA GPU, and `CUOPT_LIBRARY_PATH`)
<!-- Only if you changed the NVIDIA headers, `VERSION`, or the binding generator. Requires Linux x86-64 and libclang. -->
- [ ] `cargo xtask bindings --check` passes

## Changes Made

<!-- List the key changes made in this PR (Feature, fix, refactor, docs, tests, etc.) -->

-
-
-

## Related Issues

<!-- Link any related issues here (e.g., `Fixes #123`, `Closes #456`) -->
