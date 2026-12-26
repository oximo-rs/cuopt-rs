//! Demonstrates creating and solving a problem from sparse matrix data.

mod common;
use cuopt_rs::{Bounds, CsrMatrix, ProblemData, Result, VariableType};

fn main() -> Result<()> {
    let cuopt = common::context()?;

    let data = ProblemData::new(
        CsrMatrix::new(1, 2, vec![0, 2], vec![0, 1], vec![1.0, 1.0])?,
        vec![1.0, 2.0],
        vec![Bounds::NONNEGATIVE; 2],
        vec![Bounds::new(3.0, f64::INFINITY)],
        vec![VariableType::Continuous; 2],
    )?;

    let mut problem = cuopt.create_linear_problem(data)?;
    let solution = problem.solve(&cuopt_rs::SolverOptions::new())?;
    println!(
        "status: {:?}, objective: {:?}",
        solution.termination_status(),
        solution.objective_value()
    );

    Ok(())
}
