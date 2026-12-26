//! Safe cuOpt 26.10 bindings and a CPU-only algebraic model builder.
//!
//! Build with `runtime-loading` to compile and test without cuOpt installed.
//! Native solving requires Linux/WSL2 and a compatible NVIDIA installation.
//! See the repository README for installation and examples.
//!
//! ```
//! use cuopt_rs::{Model, Variable};
//! let mut model = Model::new();
//! let x = model.add_variable(Variable::binary())?;
//! let y = model.add_variable(Variable::continuous())?;
//! model.add_constraint((x + y).geq(3.0))?;
//! model.minimize(2.0 * x + y)?;
//! assert_eq!(model.to_data()?.linear().objective(), [2.0, 1.0]);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! Numeric edits preserve builder handles; consuming compilation transfers owned data:
//!
//! ```
//! use cuopt_rs::{Bounds, Model, Variable};
//! let mut model = Model::new();
//! let x = model.add_variable(Variable::continuous())?;
//! let row = model.add_constraint(x.geq(1.0))?;
//! let mut data = model.into_data()?;
//! data.set_objective_coefficient(x, 2.0)?;
//! data.set_constraint_bounds(row, Bounds::new(3.0, f64::INFINITY))?;
//! assert_eq!(data.mapping().unwrap().native_row(row)?, 0);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! Quadratic row coefficients are validated before any native call:
//!
//! ```
//! use cuopt_rs::{ConstraintSense, QuadraticConstraint, QuadraticTerms, SparseVector};
//! let row = QuadraticConstraint::new(
//!     QuadraticTerms::from_terms(1, [(0, 0, 1.0)])?,
//!     SparseVector::new(1, vec![0, 0], vec![1.0, 1.0])?,
//!     ConstraintSense::LessEqual, 3.0,
//! )?;
//! assert_eq!(row.linear().values(), [2.0]);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! Matrix data is validated before it can reach a native context:
//!
//! ```
//! use cuopt_rs::{Bounds, CsrMatrix, ProblemData, VariableType};
//! let matrix = CsrMatrix::new(1, 1, vec![0, 1], vec![0], vec![1.0])?;
//! let mut data = ProblemData::new(matrix, vec![2.0], vec![Bounds::NONNEGATIVE],
//!     vec![Bounds::new(1.0, 3.0)], vec![VariableType::Continuous])?;
//! data.set_objective_offset(7.0)?;
//! assert_eq!(data.objective(), [2.0]);
//! assert_eq!(data.constraint_bounds(), [Bounds::new(1.0, 3.0)]);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```
//!
//! Ranged relations retain one native row:
//!
//! ```
//! use cuopt_rs::{Bounds, Model, Variable};
//! let mut model = Model::new();
//! let x = model.add_variable(Variable::continuous())?;
//! model.add_constraint((x + 2.0).between(3.0, 5.0))?;
//! assert_eq!(model.to_data()?.linear().constraint_bounds(), [Bounds::new(1.0, 3.0)]);
//! # Ok::<(), cuopt_rs::Error>(())
//! ```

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
