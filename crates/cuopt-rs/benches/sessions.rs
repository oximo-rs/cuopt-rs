//! Opt-in native benchmark. Set CUOPT_LIBRARY_PATH to a trusted real library.
//! cargo bench -p cuopt-rs --no-default-features --features runtime-loading --bench sessions
use cuopt_rs::{
    CuOpt, Method, Model, Presolve, Result, SnapshotOptions, SolverOptions, Variable, parameters,
};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    let path = std::env::var_os("CUOPT_LIBRARY_PATH").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "set CUOPT_LIBRARY_PATH to a trusted cuOpt installation",
        )
    })?;
    // SAFETY: this opt-in benchmark requires the caller to select a trusted installation.
    let context = unsafe { CuOpt::load(path) }?;
    let mut options = SolverOptions::new();
    options.set(parameters::METHOD, Method::DualSimplex)?;
    options.set(parameters::PRESOLVE, Presolve::Off)?;
    options.set(parameters::LOG_TO_CONSOLE, false)?;
    options.set(parameters::TIME_LIMIT, 10.0)?;
    options.set(parameters::RANDOM_SEED, 0)?;
    for parameter in [
        parameters::ABSOLUTE_PRIMAL_TOLERANCE,
        parameters::ABSOLUTE_DUAL_TOLERANCE,
        parameters::RELATIVE_PRIMAL_TOLERANCE,
        parameters::RELATIVE_DUAL_TOLERANCE,
        parameters::ABSOLUTE_GAP_TOLERANCE,
        parameters::RELATIVE_GAP_TOLERANCE,
    ] {
        options.set(parameter, 1e-8)?;
    }
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous().bounds(0.0, 10.0))?;
    model.minimize(x)?;
    model.add_constraint(x.geq(1.0))?;
    let mut problem = model.into_problem(&context)?;
    for _ in 0..10 {
        black_box(problem.solve_with_snapshot(&options, SnapshotOptions::SCALARS)?);
    }
    let mut cached = Vec::new();
    let mut rebuilt = Vec::new();
    const REPETITIONS: usize = 200;
    for round in 0..6 {
        for reuse in if round % 2 == 0 {
            [true, false]
        } else {
            [false, true]
        } {
            let mut session = problem.session(&options)?;
            session.set_snapshot_options(SnapshotOptions::SCALARS);
            let mut native_seconds = 0.0;
            let start = Instant::now();
            for _ in 0..REPETITIONS {
                if !reuse {
                    black_box(session.options_mut());
                }
                native_seconds += black_box(session.solve()?).solve_time().unwrap_or(0.0);
            }
            let measurement = (
                start.elapsed().as_secs_f64() * 1e6 / REPETITIONS as f64,
                native_seconds * 1e6 / REPETITIONS as f64,
            );
            if reuse {
                cached.push(measurement);
            } else {
                rebuilt.push(measurement);
            }
        }
    }
    for (label, mut measurements) in [("cached settings", cached), ("rebuilt settings", rebuilt)] {
        measurements.sort_by(|a, b| a.0.total_cmp(&b.0));
        let middle = measurements[measurements.len() / 2];
        println!(
            "{label}: {:.2} us wall/solve, {:.2} us reported native/solve (median of 6 rounds, {REPETITIONS} solves/round)",
            middle.0, middle.1
        );
    }
    Ok(())
}
