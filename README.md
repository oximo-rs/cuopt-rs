# cuopt-rs

[![CI](https://img.shields.io/github/actions/workflow/status/oximo-rs/cuopt-rs/ci.yml?branch=main&label=CI&logo=github)](https://github.com/oximo-rs/cuopt-rs/actions/workflows/ci.yml)
[![cuOpt 26.10](https://img.shields.io/badge/cuOpt-26.10-76B900?logo=nvidia)](https://docs.nvidia.com/cuopt/user-guide/latest/index.html)
[![Rust 1.88 or later](https://img.shields.io/badge/rust-1.88%2B-E05D44?logo=rust)](https://www.rust-lang.org)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue)](#license)

<!-- Add these badges after the publication on crates.io:
[![crates.io version](https://img.shields.io/crates/v/cuopt-rs?logo=rust&color=E05D44)](https://crates.io/crates/cuopt-rs)
[![docs.rs](https://docs.rs/cuopt-rs/badge.svg)](https://docs.rs/cuopt-rs)
-->

Safe Rust bindings for [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt), a GPU-accelerated optimization engine (QP, QCQP, LP, MILP, SOCP).

This project is maintained by the community and is not an NVIDIA product.

## Quick start

```rust,no_run
use cuopt_rs::{CuOpt, Model, SnapshotOptions, SolverOptions, Variable, parameters};

fn main() -> cuopt_rs::Result<()> {
    // Maximize 2x + 3y, with x + y <= 4, x >= 0 and 0 <= y <= 1.
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous())?;
    let y = model.add_variable(Variable::continuous().bounds(0.0, 1.0))?;
    model.maximize(2.0 * x + 3.0 * y)?;
    let capacity = model.add_constraint((x + y).leq(4.0))?;

    let mut options = SolverOptions::new();
    options.set(parameters::TIME_LIMIT, 10.0)?;

    let cuopt = CuOpt::new()?;
    let mut problem = model.compile(&cuopt)?;
    let solution = problem.solve_with_snapshot(&options, SnapshotOptions::ALL)?;

    println!("status: {:?}", solution.termination_status()); // Optimal
    if let Some(point) = solution.feasible_primal() {
        println!("x = {}, y = {}", point.value(x)?, point.value(y)?); // 3 and 1
    }
    println!("dual value: {}", solution.constraint_dual(capacity)?); // 2
    Ok(())
}
```

- [API.md](https://github.com/oximo-rs/cuopt-rs/blob/main/API.md): how to use each part of the crate, from the first model to callbacks and MPS files.
- [Examples](https://github.com/oximo-rs/cuopt-rs/tree/main/crates/cuopt-rs/examples): expressions, sparse matrices, quadratic problems and cones.

## Install

You need Linux or WSL2, Rust 1.88 or later, and an NVIDIA GPU to solve problems. Refer to [Without a GPU](#without-a-gpu) for the other possibilities.

**1. Install cuOpt.** For CUDA 13, use `cu13`.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'libcuopt-mathopt-cu12==26.10.*'
```

NVIDIA also gives [other installation methods](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-c/quick-start.html).

**2. Tell Cargo and the program where the library is.**

```sh
export CUOPT_LIB_DIR="$PWD/.venv/lib/python3.12/site-packages/libcuopt_mathopt/lib64"
export LD_LIBRARY_PATH="$CUOPT_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

**3. Add the crate.**

```toml
[dependencies]
cuopt-rs = { git = "https://github.com/oximo-rs/cuopt-rs" }
```

### Load the library at run time

With the feature `runtime-loading`, you can build a program on a computer that does not have cuOpt:

```toml
[dependencies]
cuopt-rs = { git = "https://github.com/oximo-rs/cuopt-rs", default-features = false, features = ["runtime-loading"] }
```

```rust,ignore
// SAFETY: this file is the library from NVIDIA.
let cuopt = unsafe { CuOpt::load("/path/to/libcuopt_mathopt.so") }?;
```

## Without a GPU

Only the solve needs a GPU. On a computer without one, you can still build models and read or write MPS files.

To solve from that computer, send the problem to a computer that has a GPU:

1. On the computer with the GPU, start the cuOpt server: `cuopt_grpc_server --port 5001`.
2. On your computer, give the address of the server:

   ```sh
   export CUOPT_REMOTE_HOST=<address of the server>
   export CUOPT_REMOTE_PORT=5001
   ```

3. Run your program. You do not have to change your code.

To install the server, or to use Docker, refer to the [NVIDIA quick start](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-grpc/quick-start.html). For encryption (TLS) and the other options, refer to the [advanced configuration](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-grpc/advanced.html).

## Known problems in cuOpt 26.10

| Problem in cuOpt | What this crate does |
|---|---|
| Incorrect dual values if presolve is on for a maximization LP ([#2146](https://github.com/NVIDIA/cuopt/issues/2146)) | Solves the opposite minimization, and corrects the signs |
| A constraint without limits gives a NaN objective | Replaces it with an empty constraint |
| If no constraint has coefficients, PDLP can continue without end | Returns an error: use a different method |
| With Papilo presolve, some dual values of an LP can be NaN or infinite | Returns an error: use a different presolve |
| A variable that is two times in a constraint stops the program ([#2482](https://github.com/NVIDIA/cuopt/issues/2482)) | Adds the coefficients together |
| A solve changes a problem that has semi-continuous variables | Solves a copy |
| An MPS file from cuOpt does not keep the semi-continuous variables ([#2492](https://github.com/NVIDIA/cuopt/issues/2492)) | Corrects the file |
| If the status of a quadratic problem is not `Optimal`, cuOpt can write more values than there are variables, and stop the program | Does not read these values |
| A remote server ignores the starting points ([#2481](https://github.com/NVIDIA/cuopt/issues/2481)) | Nothing for now|
| PDLP can give an incorrect `Optimal` result if a limit is 1e20 or more | Nothing: use `f64::INFINITY` for "no limit" |
| For a maximization, the dual starting point must have the signs of a minimization | Nothing: give the opposite of the dual values |

## Development

These tests need no GPU and no cuOpt, but they need `clang`:

```sh
cargo test --workspace --no-default-features --features runtime-loading
```

The tests that need a GPU do not run by default. To run them:

```sh
export CUOPT_LIBRARY_PATH=/path/to/libcuopt_mathopt.so
cargo gpu-test                 # all of them
```

`cargo xtask update v26.12.00` changes the crate to a different cuOpt release: it downloads the NVIDIA headers and makes the declarations of `cuopt-sys` again. Refer to [the full procedure](https://github.com/oximo-rs/cuopt-rs/blob/main/crates/cuopt-sys/vendor/README.md#update-to-a-new-cuopt-release).

## License

MIT OR Apache-2.0. Refer to [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

The NVIDIA headers in `crates/cuopt-sys/vendor` and the declarations made from them have the Apache-2.0 license. cuOpt is not part of this repository and has its own license.
