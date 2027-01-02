//! Safe Rust bindings for [NVIDIA cuOpt](https://github.com/NVIDIA/cuopt) 26.10, a GPU-accelerated
//! optimization engine (QP, QCQP, LP, MILP, SOCP).
//!
//! Write a [`Model`], compile it into a [`Problem`] with a [`CuOpt`] context, then solve it to get
//! a [`Solution`]. Only the solve needs a GPU.
//!
//! # Quick start
//!
//! ```no_run
//! use cuopt_rs::{CuOpt, Model, SnapshotOptions, SolverOptions, Variable, parameters};
//!
//! # #[cfg(feature = "linked")]
//! fn main() -> cuopt_rs::Result<()> {
//!     // Maximize 2x + 3y, with x + y <= 4, x >= 0 and 0 <= y <= 1.
//!     let mut model = Model::new();
//!     let x = model.add_variable(Variable::continuous())?;
//!     let y = model.add_variable(Variable::continuous().bounds(0.0, 1.0))?;
//!     model.maximize(2.0 * x + 3.0 * y)?;
//!     let capacity = model.add_constraint((x + y).leq(4.0))?;
//!
//!     let mut options = SolverOptions::new();
//!     options.set(parameters::TIME_LIMIT, 10.0)?;
//!
//!     let cuopt = CuOpt::new()?;
//!     let mut problem = model.compile(&cuopt)?;
//!     let solution = problem.solve_with_snapshot(&options, SnapshotOptions::ALL)?;
//!
//!     println!("status: {:?}", solution.termination_status()); // Optimal
//!     if let Some(point) = solution.feasible_primal() {
//!         println!("x = {}, y = {}", point.value(x)?, point.value(y)?); // 3 and 1
//!     }
//!     println!("dual value: {}", solution.constraint_dual(capacity)?); // 2
//!     Ok(())
//! }
//! # #[cfg(not(feature = "linked"))]
//! # fn main() {}
//! ```
//!
//! The repository contains more
//! [examples](https://github.com/oximo-rs/cuopt-rs/tree/main/crates/cuopt-rs/examples).
//!
//! # Installation and features
//!
//! To solve problems, you need Linux or WSL2, cuOpt 26.10 and an NVIDIA GPU. The
//! [README](https://github.com/oximo-rs/cuopt-rs#install) tells how to install cuOpt.
//!
//! | Feature | How the program finds cuOpt | Context |
//! |---|---|---|
//! | `linked` (default) | The linker finds the library when you build | `CuOpt::new()` |
//! | `runtime-loading` | The program opens the file that you select | `CuOpt::load(path)` |
//!
//! With `runtime-loading` and `default-features = false`, you can build a program on a computer that
//! does not have cuOpt:
//!
//! ```no_run
//! # #[cfg(feature = "runtime-loading")]
//! # fn example() -> cuopt_rs::Result<()> {
//! # use cuopt_rs::CuOpt;
//! // SAFETY: this file is the library from NVIDIA.
//! let cuopt = unsafe { CuOpt::load("/path/to/libcuopt_mathopt.so") }?;
//! # Ok(())
//! # }
//! ```
//!
//! # Write a model
//!
//! **By default, the lower limit of a variable is 0.** If a variable can be negative, set its limits.
//!
//! | Variable | Values |
//! |---|---|
//! | `Variable::continuous()` | 0 or more |
//! | `Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY)` | All |
//! | `Variable::integer().bounds(0.0, 10.0)` | Integers from 0 to 10 |
//! | `Variable::binary()` | 0 or 1 |
//! | `Variable::semicontinuous(2.0, 8.0)` | 0, or from 2 to 8 |
//!
//! ```
//! # use cuopt_rs::{Model, Variable};
//! # let mut model = Model::new();
//! let x = model.add_variable(Variable::continuous())?;
//! let y = model.add_variable(Variable::integer().bounds(0.0, 10.0))?;
//!
//! model.add_constraint((x + 2.0 * y).leq(4.0))?;
//! model.add_constraint(x.geq(y))?;
//! model.add_constraint((x - y).eq(1.0))?;
//! model.add_constraint((x + y).between(1.0, 3.0))?;
//! # assert_eq!(model.num_constraints(), 4);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! For many variables, use [`Model::add_variables`] and a sum:
//!
//! ```
//! # use cuopt_rs::{LinearExpr, Model, Variable};
//! # let mut model = Model::new();
//! let costs = [3.0, 1.0, 2.0];
//! let items = model.add_variables([Variable::binary(); 3])?;
//! let count: LinearExpr = items.iter().sum();
//! model.add_constraint(count.leq(2.0))?;
//! model.minimize(LinearExpr::from_terms(items.iter().copied().zip(costs)))?;
//! # assert_eq!(model.to_data()?.linear().objective(), costs);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! # Read the results
//!
//! Always examine the status first. An infeasible problem is not an [`Error`].
//!
//! | To get | Use |
//! |---|---|
//! | The reason why the solver stopped | [`Solution::termination_status`] |
//! | The value of a variable | [`Solution::feasible_primal`], then [`PrimalView::value`] |
//! | The objective value | [`Solution::objective_value`] |
//! | The dual value of a constraint | [`Solution::constraint_dual`] |
//! | The reduced costs | [`Solution::reduced_costs`], then `costs[x.index()]` |
//! | The gap and the bound of a MIP | [`Solution::mip_gap`] and [`Solution::solution_bound`] |
//!
//! By default, a solve copies only the values of the variables. For the dual values and the reduced
//! costs, use [`Problem::solve_with_snapshot`] with [`SnapshotOptions::ALL`]. A problem with integer
//! variables has no dual values.
//!
//! ```no_run
//! # use cuopt_rs::{
//! #     ConstraintId, Problem, Result, SnapshotOptions, SolverOptions, TerminationStatus, VariableId,
//! # };
//! # fn example(
//! #     problem: &mut Problem, options: SolverOptions, x: VariableId, capacity: ConstraintId,
//! # ) -> Result<()> {
//! let solution = problem.solve_with_snapshot(&options, SnapshotOptions::ALL)?;
//!
//! match solution.termination_status() {
//!     TerminationStatus::Optimal => {
//!         // For a problem with integer variables, these lines return an error.
//!         println!("dual value: {}", solution.constraint_dual(capacity)?);
//!         println!("reduced cost: {}", solution.reduced_costs()?[x.index()]);
//!     }
//!     TerminationStatus::Infeasible => println!("no solution obeys all the constraints"),
//!     status => println!("the solver stopped: {status:?}"),
//! }
//!
//! // The status can also be `FeasibleFound`, if a MIP stops at a limit.
//! if let Some(point) = solution.feasible_primal() {
//!     println!("x = {}, objective = {:?}", point.value(x)?, solution.objective_value());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Options, starting points and callbacks
//!
//! The module [`parameters`] contains the usual options. For all the others, use their cuOpt name:
//!
//! ```
//! use cuopt_rs::{Method, SolverOptions, parameters};
//!
//! let mut options = SolverOptions::new();
//! options.set(parameters::METHOD, Method::Pdlp)?;
//! options.set(parameters::MIP_RELATIVE_GAP, 0.01)?;
//! options.set_float("mip_integrality_tolerance", 1e-6)?;
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! To use a starting point or a callback, make a [`SolveSession`]:
//!
//! ```no_run
//! # use cuopt_rs::{Problem, Result, SolverOptions};
//! # fn example(problem: &mut Problem, options: SolverOptions) -> Result<()> {
//! let mut session = problem.session(&options)?;
//! session.on_log(|line| {
//!     println!("{line}");
//!     Ok(())
//! })?;
//! session.on_incumbent(|incumbent| {
//!     println!("new solution: {}", incumbent.objective);
//!     Ok(())
//! })?;
//! let solution = session.solve()?;
//! # Ok(())
//! # }
//! ```
//!
//! | Starting point | Needs | Order of the values |
//! |---|---|---|
//! | [`SolveSession::set_pdlp_primal_start`] | An LP and [`Method::Pdlp`] | The variables, as you added them |
//! | [`SolveSession::set_pdlp_dual_start`] | An LP and [`Method::Pdlp`] | The constraints, as you added them |
//! | [`SolveSession::add_mip_start`] | Integer variables and [`Presolve::Off`] | The variables, as you added them |
//!
//! Refer also to the [known problems](https://github.com/oximo-rs/cuopt-rs#known-problems-in-cuopt-2610)
//! of cuOpt 26.10. Some of them have an effect on the starting points.
//!
//! # Change a model and solve it again
//!
//! A [`Problem`] does not change when you change its [`Model`]. Compile the model again:
//!
//! ```no_run
//! # use cuopt_rs::{Bounds, ConstraintId, CuOpt, Model, Result, VariableId};
//! # fn example(
//! #     cuopt: CuOpt, mut model: Model, x: VariableId, y: VariableId, capacity: ConstraintId,
//! # ) -> Result<()> {
//! model.set_variable_bounds(y, Bounds::new(0.0, 2.0))?;
//! model.set_constraint(capacity, (x + y).leq(5.0))?;
//! let mut problem = model.compile(&cuopt)?;
//! # Ok(())
//! # }
//! ```
//!
//! To change only some numbers of a large model, change its data. `x`, `y` and `capacity` stay valid:
//!
//! ```no_run
//! # use cuopt_rs::{Bounds, ConstraintId, CuOpt, Model, Result, SolverOptions, VariableId};
//! # fn example(
//! #     cuopt: CuOpt, model: Model, options: SolverOptions, x: VariableId, capacity: ConstraintId,
//! # ) -> Result<()> {
//! let mut data = model.to_data()?;
//! for limit in [4.0, 5.0, 6.0] {
//!     data.set_constraint_bounds(capacity, Bounds::new(f64::NEG_INFINITY, limit))?;
//!     data.set_objective_coefficient(x, limit / 2.0)?;
//!     let solution = data.clone().compile(&cuopt)?.solve(&options)?;
//!     println!("{limit}: {:?}", solution.objective_value());
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Quadratic problems and cones
//!
//! cuOpt always solves these problems with barrier. You do not have to set the method.
//!
//! Write the products directly. There is no factor 1/2.
//!
//! ```
//! # use cuopt_rs::{Model, Variable};
//! # let mut model = Model::new();
//! # let x = model.add_variable(Variable::continuous())?;
//! # let y = model.add_variable(Variable::continuous())?;
//! let t = model.add_variable(Variable::continuous())?;
//! model.minimize((x - 1.0) * (x - 1.0) + y * y)?;
//! model.add_constraint((x * x + y * y).leq(4.0))?;
//!
//! model.add_second_order_cone([x, y], t)?; // sqrt(x^2 + y^2) <= t
//! model.add_rotated_second_order_cone([x, y], t, 1.0)?; // x^2 + y^2 <= 2 * t * 1
//! # model.to_data()?;
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! The problem must be convex. You cannot use a quadratic equality, or integer variables in a
//! quadratic problem.
//!
//! If a problem has a quadratic constraint or a cone, cuOpt gives no dual values and no reduced costs.
//!
//! # Matrices and MPS files
//!
//! If you already have a sparse matrix (CSR), you do not need a [`Model`]. Give a [`ProblemData`] to
//! [`CuOpt::create_linear_problem`]:
//!
//! ```
//! use cuopt_rs::{Bounds, CsrMatrix, ProblemData, VariableType};
//!
//! // Minimize x + 2y, with x + y >= 3, x >= 0 and y >= 0.
//! let data = ProblemData::new(
//!     // Rows, columns, row offsets, column indices, values.
//!     CsrMatrix::new(1, 2, vec![0, 2], vec![0, 1], vec![1.0, 1.0])?,
//!     vec![1.0, 2.0],
//!     vec![Bounds::NONNEGATIVE; 2],
//!     vec![Bounds::new(3.0, f64::INFINITY)],
//!     vec![VariableType::Continuous; 2],
//! )?;
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! For a maximization, call [`ProblemData::set_objective_sense`] first.
//!
//! You can also read an LP, MPS or QPS file, and write an MPS file:
//!
//! ```no_run
//! # use cuopt_rs::{CuOpt, Problem, Result};
//! # fn example(cuopt: CuOpt, problem: Problem) -> Result<()> {
//! problem.write_mps("problem.mps")?;
//! let mut problem = cuopt.read_problem("problem.mps")?;
//! # Ok(())
//! # }
//! ```
//!
//! These problems have no [`VariableId`] or [`ConstraintId`]. Read all the values together, with
//! [`PrimalView::values`] and [`Solution::dual`].
//!
//! # Without a GPU
//!
//! On a computer without a GPU, you can still build models and read or write MPS files. To solve from
//! that computer, start `cuopt_grpc_server` on a computer that has a GPU, and set
//! `CUOPT_REMOTE_HOST` and `CUOPT_REMOTE_PORT`. You do not have to change your code. The
//! [README](https://github.com/oximo-rs/cuopt-rs#without-a-gpu) gives the full procedure.

mod backend;
mod callbacks;
mod data;
mod error;
mod model;
mod mps;
pub mod parameters;
mod problem;
mod settings;
mod solution;
mod types;

pub use backend::{CuOpt, Version};
pub use callbacks::{Incumbent, MipCandidate};
pub use data::{
    CscMatrix, CsrMatrix, ProblemData, QuadraticConstraint, QuadraticTerms, SparseVector,
};
pub use error::{CallbackError, CallbackKind, CallbackResult, Error, Result};
pub use model::{
    CompilationMap, CompiledModelData, ConeId, Constraint, ConstraintId, LinearExpr, Model,
    QuadraticExpr, Variable, VariableId,
};
pub use problem::Problem;
pub use settings::{SolveSession, SolverOptions};
pub use solution::{
    FeasibleSolution, LpStatistics, MipStatistics, PrimalStatus, PrimalView, SnapshotOptions,
    Solution,
};
pub use types::*;

/// Raw bindings for advanced (unsafe) integration.
pub use cuopt_sys as sys;

// All normal calls check callback reentry before crossing the FFI boundary.
macro_rules! native {
    ($backend:expr, $function:ident($($arg:expr),* $(,)?)) => {{
        let api = $backend.api()?;
        // SAFETY: each call site supplies owned live handles and validated buffers.
        unsafe { (api.$function)($($arg),*) }
    }};
}
pub(crate) use native;

#[cfg(test)]
mod tests;
