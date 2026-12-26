# cuopt-rs

Rust bindings to **NVIDIA cuOpt 26.10.x**, with two crates:

| Crate       | Interface                                                                                                                           |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `cuopt-sys` | All functions, callback types, and constants from the mathematical optimization C API                                               |
| `cuopt-rs`  | Validated sparse data, algebraic and conic builders, reusable CPU options, problem-bound solve sessions, and owned result snapshots |

Supports LP, MILP, QP, convex QCQP, and SOCP, including affine and rotated second-order cones. Supported solver/model combinations and convexity are checked by cuOpt. See [NVIDIA's C API](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-c/convex/convex-c-api.html) for native capabilities and restrictions.

## Installation and loading

Requires Rust 1.88 or later.

Native execution requires Linux or WSL2, a supported NVIDIA GPU/driver, and an external cuOpt installation. Cargo does not download or build cuOpt. Follow [NVIDIA's C installation guide](https://docs.nvidia.com/cuopt/user-guide/latest/cuopt-c/quick-start.html) and [system requirements](https://docs.nvidia.com/cuopt/user-guide/latest/system-requirements.html). The mathopt component is sufficient; routing and server packages are unnecessary for these bindings.

The safe interface targets the 32-bit integer / 64-bit float ABI. Width and release checks run before creating any native handles.

Default: build-time linking to `libcuopt_mathopt.so`:

```toml
[dependencies]
cuopt-rs = "0.1.0"
```

```bash
export CUOPT_LIB_DIR=/absolute/path/to/cuopt/lib
export LD_LIBRARY_PATH="$CUOPT_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cargo run -p cuopt-rs --example algebraic
```

`CUOPT_LIB_DIR` adds a native linker search directory. The crate does not embed an rpath. Initialize with `CuOpt::new()?`.

For builds without an installed native library:

```toml
[dependencies]
cuopt-rs = { version = "0.1.0", default-features = false, features = ["runtime-loading"] }
```

```rust,no_run
use cuopt_rs::CuOpt;
# fn main() -> cuopt_rs::Result<()> {
// SAFETY: select a trusted NVIDIA installation, including its dependencies.
let context = unsafe { CuOpt::load("/absolute/path/to/libcuopt_mathopt.so") }?;
println!("cuOpt {}", context.version());
# Ok(())
# }
```

Both crates have additive `linked` (default) and `runtime-loading` features. `CuOpt::new` is available with `linked`, and `CuOpt::load` with `runtime-loading`. With both enabled, either constructor is available and Linux builds link the native library. Use only `runtime-loading` to build without an installed library. The `libcuopt.so` umbrella file is a linker script, so runtime loading must select the actual mathopt shared object. Its dependencies must also be discoverable by the loader. Native objects retain their library while needed.

## Modeling and solving

```rust
use cuopt_rs::{Model, Variable};
# fn main() -> cuopt_rs::Result<()> {
let mut model = Model::new();
let x = model.add_variable(Variable::binary())?;
let y = model.add_variable(Variable::integer().bounds(0.0, 10.0))?;
let row = model.add_constraint((x + y).geq(3.0))?;
model.minimize(2.0 * x + y)?;

// Compile and inspect on the CPU, without loading cuOpt.
let data = model.to_data()?;
assert_eq!(data.linear().objective(), [2.0, 1.0]);
assert_eq!(data.mapping().unwrap().native_row(row)?, 0);
# Ok(())
# }
```

Given a loaded `context`:

```rust,ignore
use cuopt_rs::{SolverOptions, parameters};
let mut options = SolverOptions::new();
options.set(parameters::TIME_LIMIT, 30.0)?;
let mut problem = model.to_data()?.compile(&context)?;
let solution = problem.solve(&options)?;
println!("{:?}", solution.termination_status());
println!("x = {:?}", solution.value(x)?);
println!("primal = {:?}", solution.primal_iterate());
```

## QCQP and SOCP

Quadratic terms represent the literal polynomial `x' Q x`, without a factor of 1/2. Duplicate and symmetric triplets are combined. Convex quadratic inequalities use `.leq`/`.geq`, and quadratic equalities are rejected. Use `Method::Barrier` for QCQP/conic solves.

```rust
use cuopt_rs::{Model, Variable};
# fn main() -> cuopt_rs::Result<()> {
let mut model = Model::new();
let variables = model.add_variables([Variable::continuous(); 3])?;
let (x, y, t) = (variables[0], variables[1], variables[2]);
model.add_constraint((x * x + y * y).leq(4.0))?; // QCQP

let cone = model.add_second_order_cone([x, y], t)?; // sqrt(x^2+y^2) <= t
model.add_second_order_cone([x + 1.0, y - 2.0], t + 3.0)?; // affine SOCP
model.add_rotated_second_order_cone([x, y], t, 1.0)?; // x^2+y^2 <= 2*t*1
model.minimize((x - 1.0) * (x - 1.0) + y * y)?;
# let _ = cone;
# Ok(())
# }
```

## Starts, callbacks, and results

Use a session to bind starts and callbacks to one problem:

```rust,ignore
options.set(parameters::METHOD, cuopt_rs::Method::Pdlp)?;
let mut session = problem.session(&options)?; // copies current options
session.set_pdlp_primal_start(initial_values)?;
session.on_log(|line| { println!("{line}"); Ok(()) })?;
let solution = session.solve()?;
session.clear_starts();
session.clear_callbacks()?;
let next = session.solve()?;
```

## GPU tests

The tests in `crates/cuopt-rs/tests/gpu.rs` solve problems with the real cuOpt library. They need an NVIDIA GPU, thus `cargo test` ignores them. To run them:

```bash
export CUOPT_LIBRARY_PATH=/absolute/path/to/libcuopt_mathopt.so
cargo gpu-test                 # all the tests that load the library at runtime
cargo gpu-test maximization    # only the tests that have this text in their name
```

The test `linked_and_runtime_contexts_coexist` also links to the library. To include it, set `CUOPT_LIB_DIR` and `LD_LIBRARY_PATH` as in the installation section, and run `cargo test -p cuopt-rs --all-features --test gpu -- --ignored`.

## License

New code is dual licensed under MIT or Apache-2.0. Vendored NVIDIA headers and generated declarations retain Apache-2.0 notices. See `LICENSE-MIT`, `LICENSE-APACHE`, and vendored notices. This is an independent Rust binding project.
