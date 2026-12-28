# Header provenance

Unmodified public headers from [NVIDIA/cuopt](https://github.com/NVIDIA/cuopt). The file [VERSION](VERSION) gives their release: `26.10.00` is the tag `v26.10.00`.

| Header | Path in the cuOpt repository |
|---|---|
| `cuopt_c.h` | `cpp/include/cuopt/mathematical_optimization/cuopt_c.h` |
| `constants.h` | `cpp/include/cuopt/mathematical_optimization/constants.h` |
| `status_codes.h` | `cpp/include/cuopt/status_codes.h` |

All three carry NVIDIA's Apache-2.0 SPDX notices. Their SHA-256 hashes are recorded in `src/generated.rs` relative to the crate root. Repository line endings are LF to preserve these hashes.

## Update to a new cuOpt release

A patch release (`26.10.01`) needs no update: the crate accepts all the patches of its release. The crate refuses all other releases, because their declarations can be different.

1. On Linux x86-64, run `cargo xtask update v26.12.00`. This command downloads the three headers from the tag, writes `VERSION`, and generates the bindings again. If a download fails, no file changes. It needs `curl` and libclang.
2. Read the differences in `src/generated.rs`. They show what NVIDIA changed.
3. Correct `cuopt-rs`. The compiler finds the changes in the functions that the crate uses. If NVIDIA adds or removes a function, the test of `FUNCTION_COUNT` in `tests/runtime.rs` fails: change the number after you examine the function. No test finds a new parameter or a new status.
4. Run the CPU tests, then `cargo gpu-test` with the new library. The CPU tests use a test library, thus they cannot find a change in the behavior of cuOpt.
5. Examine each text that gives the old release: `git grep -n '26\.10'`. For a known problem of cuOpt, do the test again before you change the text or remove the correction.

Do not change `VERSION` or a header manually. The bindings, the version check, its error message and the test library all use `VERSION`. In CI, `cargo xtask bindings --check` fails if the generated files do not agree with it.

## Generated files

The maintenance generator reconstructs the original include paths in a temporary directory. `cuopt_c.h` also includes the build-generated `cuopt/export.hpp`, but uses no macros from it; the generator supplies an empty temporary shim for that unused include. Consumer builds use only pregenerated Rust declarations and do not need a shim or NVIDIA headers.

The Rust typedefs reflect the pinned standard configuration (`CUOPT_INSTANTIATE_INT32=1`, `CUOPT_INSTANTIATE_DOUBLE=1`). This crate does not support alternative numeric builds. Runtime numeric-width and version checks live in the safe crate; callers of raw function pointers are responsible for ABI compatibility and library lifetimes.

Run `cargo xtask bindings` on Linux x86-64 to regenerate, or `cargo xtask bindings --check` to verify all checked-in outputs. Bindgen translates the C declarations and callback types. Rust syntax processing derives the common function table and test stubs from bindgen's output; a separate Clang inventory checks coverage and supplies original C source ranges for the fixture. The generator retains C string constants as `CStr`, character constants as `c_char`, and `CUOPT_INFINITY` as an `f64` constant for the selected ABI.

The standalone `xtask` workspace pins bindgen and has its own checked-in lockfile. Its libclang dependency is required only for regeneration/checking. Consumer builds never run the generator. Fixtures use a shared std-only Rust compiler helper and do not require Python or libclang.
