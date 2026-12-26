//! Demonstrates a quadratic objective and quadratic constraint.

mod common;
use cuopt_rs::{Method, Model, Result, Variable, parameters};

fn main() -> Result<()> {
    let cuopt = common::context()?;

    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous())?;
    let y = model.add_variable(Variable::continuous())?;
    model.minimize((x - 1.0) * (x - 1.0) + (y - 2.0) * (y - 2.0))?;
    model.add_constraint((x * x + y * y).leq(4.0))?;
    let mut problem = model.compile(&cuopt)?;

    let mut options = cuopt_rs::SolverOptions::new();
    options.set(parameters::METHOD, Method::Barrier)?;
    let mut session = problem.session(&options)?;
    session.on_log(|line| {
        println!("{line}");
        Ok(())
    })?;

    let solution = session.solve()?;
    println!(
        "status: {:?}, primal: {:?}",
        solution.termination_status(),
        solution.primal_iterate()
    );

    Ok(())
}
