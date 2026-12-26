//! Demonstrates building and solving a mixed-integer model algebraically.

mod common;
use cuopt_rs::{Model, Result, Variable, parameters};

fn main() -> Result<()> {
    let cuopt = common::context()?;
    let mut model = Model::new();

    let x = model.add_variable(Variable::binary())?;
    let y = model.add_variable(Variable::integer().bounds(0.0, 10.0))?;
    model.add_constraint((x + y).geq(3.0))?;
    model.minimize(2.0 * x + y)?;

    let mut problem = model.compile(&cuopt)?;
    let mut options = cuopt_rs::SolverOptions::new();
    options.set(parameters::TIME_LIMIT, 30.0)?;
    let solution = problem.solve(&options)?;

    println!("status: {:?}", solution.termination_status());
    println!("x = {:?}, y = {:?}", solution.value(x)?, solution.value(y)?);

    Ok(())
}
