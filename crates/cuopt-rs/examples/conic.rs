//! Demonstrates second-order and rotated-cone constraints.

mod common;
use cuopt_rs::{Method, Model, Result, SolverOptions, Variable, parameters};

fn main() -> Result<()> {
    let context = common::context()?;
    let mut model = Model::new();
    let variables = model.add_variables([Variable::continuous(); 3])?;
    let (x, y, t) = (variables[0], variables[1], variables[2]);
    model.add_constraint((x + y).geq(1.0))?;
    let cone = model.add_second_order_cone([x, y], t)?;

    // Affine coordinates and radii are accepted, too:
    // model.add_second_order_cone([x + 1.0, y - 2.0], t + 3.0)?;
    //
    // Rotated form: sum(x_i^2) <= 2*u*v, with u,v >= 0.
    // model.add_rotated_second_order_cone([x, y], t, 1.0)?;
    model.minimize(t)?;
    let data = model.to_data()?;
    let mut problem = data.compile(&context)?;
    println!("cone native row: {}", problem.native_row(cone.constraint)?);

    let mut options = SolverOptions::new();
    options.set(parameters::METHOD, Method::Barrier)?;
    let solution = problem.solve(&options)?;
    println!(
        "{:?}, t = {:?}",
        solution.termination_status(),
        solution.value(t)?
    );

    Ok(())
}
