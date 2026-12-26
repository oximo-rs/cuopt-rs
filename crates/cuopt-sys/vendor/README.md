# Header provenance

Unmodified public headers from NVIDIA/cuopt tag **v26.10.00**:

- [cuopt_c.h](https://github.com/NVIDIA/cuopt/blob/v26.10.00/cpp/include/cuopt/mathematical_optimization/cuopt_c.h)
- [constants.h](https://github.com/NVIDIA/cuopt/blob/v26.10.00/cpp/include/cuopt/mathematical_optimization/constants.h)
- [status_codes.h](https://github.com/NVIDIA/cuopt/blob/v26.10.00/cpp/include/cuopt/status_codes.h)

All three carry NVIDIA's Apache-2.0 SPDX notices. Their SHA-256 hashes are recorded in `src/generated.rs` relative to the crate root. Repository line endings are LF to preserve these hashes.

The maintenance generator reconstructs the original include paths in a temporary directory. `cuopt_c.h` also includes the build-generated `cuopt/export.hpp`, but uses no macros from it; the generator supplies an empty temporary shim for that unused include. Consumer builds use only pregenerated Rust declarations and do not need a shim or NVIDIA headers.

The Rust typedefs reflect the pinned standard configuration (`CUOPT_INSTANTIATE_INT32=1`, `CUOPT_INSTANTIATE_DOUBLE=1`). This crate does not support alternative numeric builds. Runtime numeric-width and version checks live in the safe crate; callers of raw function pointers are responsible for ABI compatibility and library lifetimes.

Run `cargo xtask bindings` on Linux x86-64 to regenerate, or `cargo xtask bindings --check` to verify all checked-in outputs. Bindgen translates the C declarations and callback types. Rust syntax processing derives the common function table and test stubs from bindgen's output; a separate Clang inventory checks coverage and supplies original C source ranges for the fixture. The generator retains C string constants as `CStr`, character constants as `c_char`, and `CUOPT_INFINITY` as an `f64` constant for the selected ABI.

The standalone `xtask` workspace pins bindgen and has its own checked-in lockfile. Its libclang dependency is required only for regeneration/checking. Consumer builds never run the generator. Fixtures use a shared std-only Rust compiler helper and do not require Python or libclang.
