//! Opt-in checks against a real NVIDIA cuOpt 26.10 installation, never the fixture.
#![cfg(all(
    target_os = "linux",
    any(feature = "linked", feature = "runtime-loading")
))]
use cuopt_rs::*;

fn context() -> CuOpt {
    #[cfg(feature = "runtime-loading")]
    {
        let path = std::env::var_os("CUOPT_LIBRARY_PATH")
            .expect("set CUOPT_LIBRARY_PATH to the installed libcuopt_mathopt.so");
        // SAFETY: this opt-in suite requires an explicitly selected, trusted NVIDIA installation.
        unsafe { CuOpt::load(path) }.unwrap()
    }
    #[cfg(not(feature = "runtime-loading"))]
    {
        CuOpt::new().unwrap()
    }
}
fn settings(_context: &CuOpt) -> SolverOptions {
    let mut settings = SolverOptions::new();
    settings.set(parameters::TIME_LIMIT, 30.0).unwrap();
    settings.set(parameters::LOG_TO_CONSOLE, false).unwrap();
    settings
}
fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-4,
        "actual {actual}, expected {expected}"
    );
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn linear_matrix_solve_and_problem_inspection() {
    let context = context();
    let matrix = CsrMatrix::new(1, 2, vec![0, 2], vec![0, 1], vec![1.0, 1.0]).unwrap();
    let data = ProblemData::new(
        matrix.clone(),
        vec![1.0, 2.0],
        vec![Bounds::NONNEGATIVE; 2],
        vec![Bounds::new(3.0, f64::INFINITY)],
        vec![VariableType::Continuous; 2],
    )
    .unwrap();
    let mut problem = context.create_linear_problem(data).unwrap();
    assert_eq!(problem.constraint_matrix().unwrap(), matrix);
    let csc = problem.constraint_matrix_csc().unwrap();
    assert_eq!(csc.column_offsets(), &[0, 1, 2]);
    assert_eq!(csc.row_indices(), &[0, 0]);
    assert_eq!(
        problem
            .float_array(ProblemFloatArray::ObjectiveCoefficients)
            .unwrap(),
        [1.0, 2.0]
    );
    assert_eq!(
        problem.variable_types().unwrap(),
        [VariableType::Continuous; 2]
    );
    assert_eq!(problem.objective_sense().unwrap(), ObjectiveSense::Minimize);
    assert_eq!(
        problem
            .float_attribute(ProblemFloatAttribute::ObjectiveOffset)
            .unwrap(),
        0.0
    );
    let _names = problem.names(ProblemNames::Variables).unwrap();
    let mut settings = settings(&context);
    settings
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    assert_eq!(
        settings.effective(&context, parameters::METHOD).unwrap(),
        Method::DualSimplex
    );
    assert_eq!(
        settings.effective_float(&context, "time_limit").unwrap(),
        30.0
    );
    assert_eq!(
        settings
            .effective_integer(&context, "log_to_console")
            .unwrap(),
        0
    );
    assert_eq!(
        SolverOptions::new()
            .effective_string(&context, "log_file")
            .unwrap(),
        ""
    );
    let solution = problem
        .solve_with_snapshot(&settings, SnapshotOptions::ALL)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.objective_value().unwrap(), 3.0);
    let primal = solution.primal_iterate().unwrap();
    close(primal[0], 3.0);
    close(primal[1], 0.0);
    assert_eq!(solution.dual().unwrap().len(), 1);
    assert_eq!(solution.reduced_costs().unwrap().len(), 2);
    let _iterations = solution
        .integer_attribute(SolutionIntAttribute::LpIterations)
        .unwrap();
    assert!(solution.solve_time().unwrap() >= 0.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn pdlp_initial_primal_and_dual() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x).unwrap();
    model.add_constraint(x.geq(2.0)).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut settings = settings(&context);
    settings.set(parameters::METHOD, Method::Pdlp).unwrap();
    settings.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let mut session = problem.session(&settings).unwrap();
    session.set_pdlp_primal_start(vec![2.0]).unwrap();
    session.set_pdlp_dual_start(vec![1.0]).unwrap();
    let solution = session.solve().unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(x).unwrap().unwrap(), 2.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn mip_starts_and_callbacks() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let logs = Arc::new(AtomicUsize::new(0));
    let incumbents = Arc::new(AtomicUsize::new(0));
    let injections = Arc::new(AtomicUsize::new(0));
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::binary()).unwrap();
    let y = model.add_variable(Variable::binary()).unwrap();
    model.minimize(2.0 * x + y).unwrap();
    model.add_constraint((x + y).geq(1.0)).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut settings = settings(&context);
    settings.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let mut session = problem.session(&settings).unwrap();
    session.set_snapshot_options(SnapshotOptions::ALL);
    session.add_mip_start(vec![1.0, 0.0]).unwrap();
    let count = logs.clone();
    session
        .on_log(move |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
    let count = incumbents.clone();
    session
        .on_incumbent(move |incumbent| {
            count.fetch_add(1, Ordering::Relaxed);
            assert_eq!(incumbent.values.len(), 2);
            assert!(incumbent.objective.is_finite());
            Ok(())
        })
        .unwrap();
    let count = injections.clone();
    session
        .on_mip_candidate(move |candidate| {
            count.fetch_add(1, Ordering::Relaxed);
            candidate.values[..2].copy_from_slice(&[0.0, 1.0]);
            Ok(Some(1.0))
        })
        .unwrap();
    let solution = session.solve().unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.objective_value().unwrap(), 1.0);
    assert!(solution.dual().is_err());
    assert!(solution.mip_gap().unwrap().abs() < 1e-4);
    assert!(logs.load(Ordering::Relaxed) > 0);
    assert!(incumbents.load(Ordering::Relaxed) > 0);
    assert!(injections.load(Ordering::Relaxed) > 0);
    let _nodes = solution
        .integer_attribute(SolutionIntAttribute::MipNodes)
        .unwrap();
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn quadratic_objective_convention_and_replacement() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model.add_variable(Variable::continuous()).unwrap();
    model
        .minimize((x - 1.0) * (x - 1.0) + (y - 2.0) * (y - 2.0) + 0.5 * x * y)
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut settings = settings(&context);
    settings.set(parameters::METHOD, Method::Barrier).unwrap();
    let solution = problem.solve(&settings).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(x).unwrap().unwrap(), 8.0 / 15.0);
    close(solution.value(y).unwrap().unwrap(), 28.0 / 15.0);
    close(solution.objective_value().unwrap(), 11.0 / 15.0);
    let original = solution;
    problem
        .set_quadratic_objective(
            QuadraticTerms::new(2, vec![0, 1], vec![0, 1], vec![2.0, 2.0]).unwrap(),
        )
        .unwrap();
    let solution = problem.solve(&settings).unwrap();
    close(solution.value(x).unwrap().unwrap(), 0.5);
    close(solution.value(y).unwrap().unwrap(), 1.0);
    for q in [1.0, 3.0, 4.0] {
        problem
            .set_quadratic_objective(
                QuadraticTerms::new(2, vec![0, 1], vec![0, 1], vec![q, q]).unwrap(),
            )
            .unwrap();
        let next = problem.solve(&settings).unwrap();
        close(next.value(x).unwrap().unwrap(), 1.0 / q);
        close(next.value(y).unwrap().unwrap(), 2.0 / q);
    }
    close(original.value(x).unwrap().unwrap(), 8.0 / 15.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn convex_quadratic_constraint() {
    let context = context();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(-2.0, 2.0))
        .unwrap();
    let y = model
        .add_variable(Variable::continuous().bounds(-2.0, 2.0))
        .unwrap();
    model.minimize(x).unwrap();
    model.add_constraint((x * x + y * y).leq(1.0)).unwrap();
    let mut problem = model.compile(&context).unwrap();
    assert_eq!(problem.num_linear_constraints().unwrap(), 0);
    assert_eq!(problem.num_constraints().unwrap(), 1);
    let mut settings = settings(&context);
    settings.set(parameters::METHOD, Method::Barrier).unwrap();
    let solution = problem
        .solve_with_snapshot(&settings, SnapshotOptions::ALL)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(x).unwrap().unwrap(), -1.0);
    close(solution.value(y).unwrap().unwrap(), 0.0);
    assert!(matches!(solution.dual(), Err(Error::Unavailable(_))));
    assert!(matches!(
        solution.reduced_costs(),
        Err(Error::Unavailable(_))
    ));
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn second_order_cone_through_quadratic_constraint() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model.add_variable(Variable::continuous()).unwrap();
    let radius = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(radius).unwrap();
    model.add_constraint((x + y).geq(1.0)).unwrap();
    model
        .add_constraint((x * x + y * y - radius * radius).leq(0.0))
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut settings = settings(&context);
    settings.set(parameters::METHOD, Method::Barrier).unwrap();
    let solution = problem.solve(&settings).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(radius).unwrap().unwrap(), 0.5_f64.sqrt());
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn infeasible_and_unbounded_termination() {
    let context = context();
    let settings = settings(&context);
    let mut infeasible = Model::new();
    let x = infeasible
        .add_variable(Variable::continuous().bounds(0.0, 1.0))
        .unwrap();
    infeasible.minimize(x).unwrap();
    infeasible.add_constraint(x.geq(2.0)).unwrap();
    let solution = infeasible
        .compile(&context)
        .unwrap()
        .solve(&settings)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Infeasible);
    let mut unbounded = Model::new();
    let y = unbounded.add_variable(Variable::continuous()).unwrap();
    unbounded.minimize(-y).unwrap();
    unbounded.add_constraint(y.geq(0.0)).unwrap();
    let solution = unbounded
        .compile(&context)
        .unwrap()
        .solve(&settings)
        .unwrap();
    assert!(matches!(
        solution.termination_status(),
        TerminationStatus::Unbounded | TerminationStatus::UnboundedOrInfeasible
    ));
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn mps_roundtrip_and_file_failures() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x + 3.0).unwrap();
    model.add_constraint(x.geq(2.0)).unwrap();
    let problem = model.compile(&context).unwrap();
    let directory =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/native-files");
    std::fs::create_dir_all(&directory).unwrap();
    let path = directory.join(format!("roundtrip-{}.mps", std::process::id()));
    problem.write_mps(&path).unwrap();
    let mut read = context.read_problem(&path).unwrap();
    assert_eq!(read.num_variables().unwrap(), 1);
    assert_eq!(read.num_linear_constraints().unwrap(), 1);
    let solution = read.solve(&settings(&context)).unwrap();
    close(solution.objective_value().unwrap(), 5.0);
    assert!(context.read_problem(directory.join("missing.mps")).is_err());
    assert!(context.read_problem("").is_err());
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn zero_row_dual_objective_and_detached_snapshot() {
    let context = context();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(2.0, 3.0))
        .unwrap();
    model.minimize(x + 3.0).unwrap();
    let mut problem = model.to_data().unwrap().compile(&context).unwrap();
    let mut options = settings(&context);
    options
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    let solution = problem.solve(&options).unwrap();
    drop(problem);
    drop(context);
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.dual_objective_value().unwrap(), 5.0);
    std::thread::spawn(move || {
        close(solution.value(x).unwrap().unwrap(), 2.0);
        close(solution.objective_value().unwrap(), 5.0);
    })
    .join()
    .unwrap();
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn qcqp_objective_and_interleaved_row_mapping() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let quadratic = model.add_constraint((x * x).leq(4.0)).unwrap();
    let linear = model.add_constraint(x.geq(1.0)).unwrap();
    model.minimize(x * x).unwrap();
    let mut problem = model.to_data().unwrap().compile(&context).unwrap();
    assert_eq!(problem.native_row(quadratic).unwrap(), 1);
    assert_eq!(problem.native_row(linear).unwrap(), 0);
    let mut options = settings(&context);
    options.set(parameters::METHOD, Method::Barrier).unwrap();
    let solution = problem
        .solve_with_snapshot(&options, SnapshotOptions::ALL)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(x).unwrap().unwrap(), 1.0);
    assert!(matches!(solution.dual(), Err(Error::Unavailable(_))));
    for row in [linear, quadratic] {
        assert!(matches!(
            solution.constraint_dual(row),
            Err(Error::Unavailable(_))
        ));
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn affine_and_rotated_cone_builders() {
    let context = context();
    let mut options = settings(&context);
    options.set(parameters::METHOD, Method::Barrier).unwrap();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 1.0))
        .unwrap();
    let t = model
        .add_variable(Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    model.add_second_order_cone([x + 1.0], t + 3.0).unwrap();
    model.minimize(t).unwrap();
    let solution = model.compile(&context).unwrap().solve(&options).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(t).unwrap().unwrap(), -1.0);
    let mut rotated = Model::new();
    let x = rotated
        .add_variable(Variable::continuous().bounds(2.0, 2.0))
        .unwrap();
    let v = rotated
        .add_variable(Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    rotated.add_rotated_second_order_cone([x], 1.0, v).unwrap();
    rotated.minimize(v).unwrap();
    let solution = rotated.compile(&context).unwrap().solve(&options).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(v).unwrap().unwrap(), 2.0);
    let mut negative = Model::new();
    let t = negative
        .add_variable(Variable::continuous().bounds(-2.0, 2.0))
        .unwrap();
    negative.add_second_order_cone([1.0], t).unwrap();
    negative.minimize(t).unwrap();
    let solution = negative.compile(&context).unwrap().solve(&options).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(t).unwrap().unwrap(), 1.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn maximization_ranged_free_rows_and_repeated_sessions() {
    let context = context();
    let mut data = ProblemData::new(
        CsrMatrix::from_canonical(2, 1, vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0]).unwrap(),
        vec![2.0],
        vec![Bounds::FREE],
        vec![Bounds::new(1.0, 3.0), Bounds::FREE],
        vec![VariableType::Continuous],
    )
    .unwrap();
    data.set_objective_sense(ObjectiveSense::Maximize);
    data.set_objective_offset(7.0).unwrap();
    let mut problem = context.create_linear_problem(data).unwrap();
    let mut options = settings(&context);
    options.set(parameters::METHOD, Method::Pdlp).unwrap();
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    options
        .set(parameters::PDLP_PRECISION, PdlpPrecision::Double)
        .unwrap();
    for name in [
        "absolute_primal_tolerance",
        "absolute_dual_tolerance",
        "relative_primal_tolerance",
        "relative_dual_tolerance",
        "absolute_gap_tolerance",
        "relative_gap_tolerance",
    ] {
        options.set_float(name, 1e-9).unwrap();
    }
    let mut session = problem.session(&options).unwrap();
    session.set_pdlp_primal_start(vec![1.0]).unwrap();
    session.set_pdlp_dual_start(vec![0.0, 0.0]).unwrap();
    let first = session.solve().unwrap();
    close(first.objective_value().unwrap(), 13.0);
    session.set_pdlp_primal_start(vec![3.0]).unwrap();
    let second = session.solve().unwrap();
    close(second.objective_value().unwrap(), 13.0);
    session.clear_starts();
    let third = session.solve().unwrap();
    close(third.objective_value().unwrap(), 13.0);
    close(first.primal_iterate().unwrap()[0], 3.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn a_constraint_without_limits_has_no_effect() {
    // Minimize 2x + 3y, with x + y >= 4 and x - y <= 2. The optimal point is (3, 1).
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(2.0 * x + 3.0 * y).unwrap();
    model
        .add_constraints([
            (x + y).geq(4.0),
            (x - 5.0 * y).between(f64::NEG_INFINITY, f64::INFINITY),
            (x - y).leq(2.0),
        ])
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    for method in [
        Method::Concurrent,
        Method::Pdlp,
        Method::DualSimplex,
        Method::Barrier,
        Method::PrimalSimplex,
    ] {
        let mut options = settings(&context);
        options.set(parameters::METHOD, method).unwrap();
        options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
        let solution = problem
            .solve_with_snapshot(&options, SnapshotOptions::ALL)
            .unwrap();
        let status = solution.termination_status();
        assert_eq!(status, TerminationStatus::Optimal, "{method:?}");
        // PDLP is not exact.
        let objective = solution.objective_value().unwrap();
        assert!((objective - 9.0).abs() < 1e-2, "{method:?}: {objective}");
        let dual = solution.dual().unwrap()[1];
        assert!(dual.abs() < 1e-3, "{method:?}: {dual}");
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn a_model_can_have_only_constraints_without_limits() {
    let context = context();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(0.0, 4.0))
        .unwrap();
    model.maximize(3.0 * x).unwrap();
    model
        .add_constraint(x.between(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    for method in [Method::Concurrent, Method::DualSimplex, Method::Barrier] {
        options.set(parameters::METHOD, method).unwrap();
        let solution = problem.solve(&options).unwrap();
        assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
        close(solution.objective_value().unwrap(), 12.0);
    }
    options.set(parameters::METHOD, Method::Pdlp).unwrap();
    assert!(matches!(
        problem.solve(&options),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn native_log_callbacks_run_and_surface_panics_and_errors() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.add_constraint(x.geq(2.0)).unwrap();
    model.minimize(x).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    let mut session = problem.session(&options).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    session
        .on_log(move |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(())
        })
        .unwrap();
    session.solve().unwrap();
    assert!(calls.load(Ordering::Relaxed) > 0);
    session.on_log(|_| panic!("native callback panic")).unwrap();
    assert!(
        matches!(session.solve(),Err(Error::Callback(CallbackError::Panic { message, kind: CallbackKind::Log })) if message=="native callback panic")
    );
    session.clear_callbacks().unwrap();
    let before = calls.load(Ordering::Relaxed);
    session.solve().unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), before);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn mip_candidate_omission_errors_and_panics() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let context = context();
    let mut model = Model::new();
    let variables = model.add_variables([Variable::binary(); 32]).unwrap();
    let sum: LinearExpr = variables.iter().copied().sum();
    model.add_constraint(sum.geq(16.5)).unwrap();
    model
        .minimize(LinearExpr::from_terms(
            variables
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, (i + 1) as f64)),
        ))
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let mut session = problem.session(&options).unwrap();
    session
        .on_mip_candidate(move |_| {
            count.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        })
        .unwrap();
    let result = session.solve().unwrap();
    assert!(calls.load(Ordering::Relaxed) > 0);
    close(result.objective_value().unwrap(), 153.0);
    session
        .on_mip_candidate(|_| Err(Error::InvalidInput("candidate failure".into()).into()))
        .unwrap();
    assert!(
        matches!(session.solve(),Err(Error::Callback(CallbackError::User { source, kind: CallbackKind::MipCandidate })) if matches!(source.downcast_ref::<Error>(), Some(Error::InvalidInput(message)) if message == "candidate failure"))
    );
    session
        .on_mip_candidate(|_| panic!("candidate panic"))
        .unwrap();
    assert!(
        matches!(session.solve(),Err(Error::Callback(CallbackError::Panic { message, kind: CallbackKind::MipCandidate })) if message=="candidate panic")
    );
    session.clear_callbacks().unwrap();
    close(session.solve().unwrap().objective_value().unwrap(), 153.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn cone_domain_survives_loosened_radius_bounds() {
    let context = context();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 1.0))
        .unwrap();
    let t = model.add_variable(Variable::continuous()).unwrap();
    model.add_second_order_cone([x], t).unwrap();
    model.minimize(t).unwrap();
    model
        .set_variable_bounds(t, Bounds::new(-2.0, 2.0))
        .unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options.set(parameters::METHOD, Method::Barrier).unwrap();
    for presolve in [Presolve::Automatic, Presolve::Off] {
        options.set(parameters::PRESOLVE, presolve).unwrap();
        let solution = problem.solve(&options).unwrap();
        assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
        close(solution.value(t).unwrap().unwrap(), 1.0);
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn reordered_matrix_rows_detach_builder_handles() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x).unwrap();
    let inactive = model.add_constraint(x.geq(1.0)).unwrap();
    let active = model.add_constraint((2.0 * x).geq(4.0)).unwrap();
    let mut options = settings(&context);
    options
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let mut data = model.to_data().unwrap();
    let original = data
        .clone()
        .compile(&context)
        .unwrap()
        .solve_with_snapshot(&options, SnapshotOptions::ALL)
        .unwrap();
    close(original.constraint_dual(inactive).unwrap(), 0.0);
    close(original.constraint_dual(active).unwrap(), 0.5);
    let linear = data.linear_mut();
    linear
        .set_matrix(
            CsrMatrix::from_canonical(2, 1, vec![0, 1, 2], vec![0, 0], vec![2.0, 1.0]).unwrap(),
        )
        .unwrap();
    let first = linear.constraint_bounds()[0];
    let second = linear.constraint_bounds()[1];
    linear.set_constraint_bounds(0, second).unwrap();
    linear.set_constraint_bounds(1, first).unwrap();
    let mut problem = data.compile(&context).unwrap();
    assert!(problem.compilation_map().is_none());
    let solution = problem
        .solve_with_snapshot(&options, SnapshotOptions::ALL)
        .unwrap();
    close(solution.dual().unwrap()[0], 0.5);
    assert!(solution.constraint_dual(inactive).is_err());
    assert!(solution.constraint_dual(active).is_err());
    assert!(solution.value(x).is_err());
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn selective_snapshots_and_feasibility_certification() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x + 3.0).unwrap();
    model.add_constraint(x.geq(2.0)).unwrap();
    let mut options = settings(&context);
    options
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let full = problem.solve(&options).unwrap();
    let primal = problem
        .solve_with_snapshot(&options, SnapshotOptions::PRIMAL)
        .unwrap();
    let scalars = problem
        .solve_with_snapshot(&options, SnapshotOptions::SCALARS)
        .unwrap();
    assert_eq!(full.primal_status(), PrimalStatus::Optimal);
    assert_eq!(primal.primal_status(), PrimalStatus::Optimal);
    assert_eq!(scalars.primal_status(), PrimalStatus::Optimal);
    close(primal.value(x).unwrap().unwrap(), 2.0);
    assert!(primal.dual().is_err());
    assert!(primal.reduced_costs().is_err());
    assert!(primal.lp_statistics().is_none());
    assert!(scalars.primal_iterate().is_none());
    assert!(scalars.value(x).unwrap().is_none());
    close(scalars.objective_value().unwrap(), 5.0);
    close(scalars.dual_objective_value().unwrap(), 5.0);
    assert!(std::ptr::eq(
        full.compilation_map().unwrap(),
        primal.compilation_map().unwrap()
    ));
    assert!(std::ptr::eq(
        full.compilation_map().unwrap(),
        scalars.compilation_map().unwrap()
    ));
    model.set_variable_bounds(x, Bounds::new(0.0, 1.0)).unwrap();
    let infeasible = model.compile(&context).unwrap().solve(&options).unwrap();
    assert_eq!(
        infeasible.termination_status(),
        TerminationStatus::Infeasible
    );
    assert_eq!(infeasible.primal_status(), PrimalStatus::Unverified);
    assert!(infeasible.iterate_value(x).unwrap().is_some());
    assert!(infeasible.value(x).unwrap().is_none());
    assert!(infeasible.feasible_primal().is_none());
    assert!(infeasible.objective_value().is_none());
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn native_observation_callback_errors_preserve_the_source() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x).unwrap();
    model.add_constraint(x.geq(2.0)).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    let mut session = problem.session(&options).unwrap();
    session
        .on_log(|_| Err(Error::InvalidInput("observer failure".into()).into()))
        .unwrap();
    assert!(
        matches!(session.solve(), Err(Error::Callback(CallbackError::User {kind: CallbackKind::Log, source}))
        if matches!(source.downcast_ref::<Error>(), Some(Error::InvalidInput(text)) if text == "observer failure"))
    );
    session.clear_callbacks().unwrap();
    assert_eq!(
        session.solve().unwrap().termination_status(),
        TerminationStatus::Optimal
    );
}

#[cfg(all(feature = "linked", feature = "runtime-loading"))]
#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn linked_and_runtime_contexts_coexist() {
    let linked = CuOpt::new().unwrap();
    let runtime = context();
    assert_eq!(linked.version(), runtime.version());
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 2.0))
        .unwrap();
    model.minimize(x).unwrap();
    let options = settings(&linked);
    for context in [&linked, &runtime] {
        let solution = model.compile(context).unwrap().solve(&options).unwrap();
        assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
        close(solution.value(x).unwrap().unwrap(), 1.0);
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn matrix_quadratic_rows_combine_duplicate_linear_coefficients() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.maximize(x).unwrap();
    let mut problem = model.into_problem(&context).unwrap();
    let row = QuadraticConstraint::new(
        QuadraticTerms::from_terms(1, [(0, 0, 1.0)]).unwrap(),
        SparseVector::new(1, vec![0, 0], vec![1.0, 1.0]).unwrap(),
        ConstraintSense::LessEqual,
        3.0,
    )
    .unwrap();
    problem.add_quadratic_constraint(row).unwrap();
    let solution = problem.solve(&settings(&context)).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.feasible_primal().unwrap().value(x).unwrap(), 1.0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn repeated_and_aliased_cone_coordinates_solve() {
    let context = context();
    let mut options = settings(&context);
    options.set(parameters::METHOD, Method::Barrier).unwrap();
    for affine in [false, true] {
        let mut model = Model::new();
        let x = model
            .add_variable(Variable::continuous().bounds(1.0, 1.0))
            .unwrap();
        let t = model.add_variable(Variable::continuous()).unwrap();
        let coordinate = if affine { x + 1.0 } else { x.into() };
        model
            .add_second_order_cone([coordinate.clone(), coordinate], t)
            .unwrap();
        model.minimize(t).unwrap();
        let solution = model
            .into_problem(&context)
            .unwrap()
            .solve(&options)
            .unwrap();
        assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
        close(
            solution.value(t).unwrap().unwrap(),
            if affine {
                2.0 * 2.0_f64.sqrt()
            } else {
                2.0_f64.sqrt()
            },
        );
    }
    // Both head variables alias; the cone builder keeps them distinct natively.
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(2.0, 2.0))
        .unwrap();
    let t = model.add_variable(Variable::continuous()).unwrap();
    model.add_rotated_second_order_cone([x], t, t).unwrap();
    model.minimize(t).unwrap();
    let solution = model
        .into_problem(&context)
        .unwrap()
        .solve(&options)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(t).unwrap().unwrap(), 2.0_f64.sqrt());
    // A tail may alias the standard cone head without cancelling its diagonal.
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 2.0))
        .unwrap();
    model.add_second_order_cone([x], x).unwrap();
    model.minimize(x).unwrap();
    let solution = model
        .into_problem(&context)
        .unwrap()
        .solve(&options)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(solution.value(x).unwrap().unwrap(), 1.0);
    // Direct rotated lowering must retain domains even after bounds are edited.
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 1.0))
        .unwrap();
    let u = model.add_variable(Variable::continuous()).unwrap();
    let v = model.add_variable(Variable::continuous()).unwrap();
    model.add_rotated_second_order_cone([x], u, v).unwrap();
    model
        .set_variable_bounds(u, Bounds::new(-2.0, 2.0))
        .unwrap();
    model
        .set_variable_bounds(v, Bounds::new(-2.0, 2.0))
        .unwrap();
    model.minimize(u + v).unwrap();
    let solution = model
        .into_problem(&context)
        .unwrap()
        .solve(&options)
        .unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Optimal);
    close(
        solution.value(u).unwrap().unwrap() + solution.value(v).unwrap().unwrap(),
        2.0_f64.sqrt(),
    );
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn quadratic_failure_snapshots_are_safe_in_subprocess() {
    const CHILD: &str = "CUOPT_RS_QUADRATIC_FAILURE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "quadratic_failure_snapshots_are_safe_in_subprocess",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child status {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let context = context();
    // This valid infeasible QCQP used to write five primal values into a
    // two-element allocation, aborting the process during default snapshots.
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(1.0, 1.0))
        .unwrap();
    let t = model
        .add_variable(Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    model.minimize(t).unwrap();
    model.add_constraint((x * x).leq(0.0)).unwrap();
    let mut problem = model.into_problem(&context).unwrap();
    let options = settings(&context);
    let solution = problem.solve(&options).unwrap();
    assert!(matches!(
        solution.termination_status(),
        TerminationStatus::NumericalError | TerminationStatus::Infeasible
    ));
    assert_eq!(solution.primal_status(), PrimalStatus::Unavailable);
    assert!(solution.primal_iterate().is_none());
    assert!(solution.dual().is_err());
    assert!(solution.reduced_costs().is_err());
    drop(problem);
    // Exercise early termination for QP and QCQP as well as numerical failure.
    for constrained in [false, true] {
        let mut model = Model::new();
        let x = model.add_variable(Variable::continuous()).unwrap();
        model.minimize((x - 3.0) * (x - 3.0)).unwrap();
        if constrained {
            model.add_constraint((x * x).leq(16.0)).unwrap();
        }
        let mut options = options.clone();
        options.set(parameters::TIME_LIMIT, 1e-12).unwrap();
        let solution = model
            .into_problem(&context)
            .unwrap()
            .solve(&options)
            .unwrap();
        if solution.termination_status() != TerminationStatus::Optimal {
            assert!(solution.primal_iterate().is_none());
            assert!(solution.dual().is_err());
            assert!(solution.reduced_costs().is_err());
        }
    }
    drop(context);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn compiled_numeric_edits_preserve_certified_handle_lookup() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let row = model.add_constraint(x.geq(1.0)).unwrap();
    let mut data = model.into_data().unwrap();
    data.set_objective_coefficient(x, 2.0).unwrap();
    data.set_objective_offset(3.0).unwrap();
    data.set_variable_bounds(x, Bounds::new(0.0, 10.0)).unwrap();
    data.set_constraint_bounds(row, Bounds::new(2.0, f64::INFINITY))
        .unwrap();
    let solution = data
        .compile(&context)
        .unwrap()
        .solve(&settings(&context))
        .unwrap();
    close(solution.feasible_primal().unwrap().value(x).unwrap(), 2.0);
    close(solution.objective_value().unwrap(), 7.0);
    assert_eq!(solution.native_row(row).unwrap(), 0);
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn semicontinuous_sessions_keep_original_coordinates_starts_callbacks_and_inspection() {
    let context = context();
    for starts in [false, true] {
        let mut model = Model::new();
        let x = model
            .add_variable(Variable::semicontinuous(2.0, 5.0))
            .unwrap();
        let y = model.add_variable(Variable::continuous()).unwrap();
        let row = model.add_constraint(x.geq(1.0)).unwrap();
        model.minimize(x + y).unwrap();
        let expected = model.to_data().unwrap().linear().clone();
        let mut problem = model.into_problem(&context).unwrap();
        let mut options = settings(&context);
        options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
        {
            let mut session = problem.session(&options).unwrap();
            if starts {
                session.add_mip_start(vec![2.0, 0.0]).unwrap();
            }
            session
                .on_incumbent(|incumbent| {
                    assert_eq!(incumbent.values.len(), 2);
                    assert!(incumbent.values[0] >= 2.0 - 1e-5);
                    Ok(())
                })
                .unwrap();
            session
                .on_mip_candidate(|candidate| {
                    assert_eq!(candidate.values.len(), 2);
                    candidate.values.copy_from_slice(&[2.0, 0.0]);
                    Ok(Some(2.0))
                })
                .unwrap();
            for _ in 0..3 {
                let solution = session.solve().unwrap();
                close(solution.value(x).unwrap().unwrap(), 2.0);
                assert_eq!(solution.primal_iterate().unwrap().len(), 2);
                assert_eq!(solution.native_row(row).unwrap(), 0);
            }
            session.clear_callbacks().unwrap();
            session.clear_starts();
            for _ in 0..2 {
                assert_eq!(session.solve().unwrap().primal_iterate().unwrap().len(), 2);
            }
        }
        assert_eq!(problem.num_variables().unwrap(), 2);
        assert_eq!(problem.num_constraints().unwrap(), 1);
        assert_eq!(problem.variable_types().unwrap(), expected.variable_types());
        assert_eq!(problem.constraint_matrix().unwrap(), *expected.matrix());
        let mut session = problem.session(&options).unwrap();
        session.add_mip_start(vec![2.0, 0.0]).unwrap();
        close(session.solve().unwrap().objective_value().unwrap(), 2.0);
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn mps_roundtrips_quadratic_rows_cones_offsets_and_semicontinuous_models() {
    let context = context();
    let directory =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/native-files");
    std::fs::create_dir_all(&directory).unwrap();
    for case in 0..7 {
        let mut model = Model::new();
        let expected = match case {
            0 => {
                let x = model.add_variable(Variable::continuous()).unwrap();
                let y = model.add_variable(Variable::continuous()).unwrap();
                model
                    .minimize((x - 2.0) * (x - 2.0) + (y - 3.0) * (y - 3.0) + 0.5 * (x * y))
                    .unwrap();
                7.0 / 3.0
            }
            1 => {
                let x = model.add_variable(Variable::continuous()).unwrap();
                let y = model.add_variable(Variable::continuous()).unwrap();
                model.maximize(x + y + 3.0).unwrap();
                model.add_constraint((x * x + y * y).leq(1.0)).unwrap();
                model.add_constraint((x * x).leq(4.0)).unwrap();
                2.0_f64.sqrt() + 3.0
            }
            2 => {
                let t = model.add_variable(Variable::continuous()).unwrap();
                model.add_second_order_cone([1.0, 2.0], t).unwrap();
                model.minimize(t).unwrap();
                5.0_f64.sqrt()
            }
            3 => {
                let u = model.add_variable(Variable::continuous()).unwrap();
                let v = model.add_variable(Variable::continuous()).unwrap();
                model.add_rotated_second_order_cone([1.0], u, v).unwrap();
                model.minimize(u + v).unwrap();
                2.0_f64.sqrt()
            }
            4 => {
                let x = model
                    .add_variable(Variable::semicontinuous(2.0, 5.0))
                    .unwrap();
                model.minimize(x).unwrap();
                model.add_constraint(x.geq(1.0)).unwrap();
                2.0
            }
            5 => {
                // The result is 10 if `x` cannot be 0.
                let x = model
                    .add_variable(Variable::semicontinuous(2.0, 5.0))
                    .unwrap();
                let y = model.add_variable(Variable::continuous()).unwrap();
                model.minimize(5.0 * x + 3.0 * y).unwrap();
                model.add_constraint((x + y).geq(1.0)).unwrap();
                3.0
            }
            _ => {
                let x = model
                    .add_variable(Variable::semicontinuous(2.0, 5.0))
                    .unwrap();
                model.maximize(2.0 * x + 7.0).unwrap();
                model.add_constraint(x.leq(4.0)).unwrap();
                15.0
            }
        };
        let mut problem = model.into_problem(&context).unwrap();
        let path = directory.join(format!(
            "quadratic-roundtrip-{}-{case}.mps",
            std::process::id()
        ));
        close(
            problem
                .solve(&settings(&context))
                .unwrap()
                .objective_value()
                .unwrap(),
            expected,
        );
        let dimensions = (
            problem.num_variables().unwrap(),
            problem.num_constraints().unwrap(),
        );
        problem.write_mps(&path).unwrap();
        for _ in 0..2 {
            let mut restored = context.read_problem(&path).unwrap();
            assert_eq!(
                (
                    restored.num_variables().unwrap(),
                    restored.num_constraints().unwrap()
                ),
                dimensions
            );
            for _ in 0..2 {
                let solution = restored.solve(&settings(&context)).unwrap();
                close(solution.objective_value().unwrap(), expected);
                assert_eq!(solution.primal_iterate().unwrap().len(), dimensions.0);
            }
            restored.write_mps(&path).unwrap();
        }
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn missing_mip_incumbents_have_no_gap_objective_or_violation_statistics() {
    let context = context();
    for policy in [
        SnapshotOptions::ALL,
        SnapshotOptions::PRIMAL,
        SnapshotOptions::SCALARS,
    ] {
        let mut model = Model::new();
        let x = model.add_variable(Variable::binary()).unwrap();
        model.minimize(x).unwrap();
        model.add_constraint(x.geq(2.0)).unwrap();
        let solution = model
            .into_problem(&context)
            .unwrap()
            .solve_with_snapshot(&settings(&context), policy)
            .unwrap();
        assert_eq!(solution.termination_status(), TerminationStatus::Infeasible);
        assert!(solution.objective_value().is_none());
        assert!(solution.mip_gap().is_none());
        assert!(solution.feasible_solution().is_none());
        for attr in [
            SolutionFloatAttribute::MipMaxConstraintViolation,
            SolutionFloatAttribute::MipMaxIntegerViolation,
            SolutionFloatAttribute::MipMaxBoundViolation,
        ] {
            assert!(solution.float_attribute(attr).is_none());
        }
        let mut model = Model::new();
        let variables = model.add_variables([Variable::binary(); 1000]).unwrap();
        let sum = variables.iter().sum::<LinearExpr>();
        model.minimize(sum.clone()).unwrap();
        model.add_constraint(sum.geq(1.0)).unwrap();
        let mut problem = model.into_problem(&context).unwrap();
        let mut options = settings(&context);
        options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
        options.set(parameters::TIME_LIMIT, 1e-12).unwrap();
        for _ in 0..3 {
            let solution = problem.solve_with_snapshot(&options, policy).unwrap();
            match solution.termination_status() {
                TerminationStatus::Optimal | TerminationStatus::FeasibleFound => {
                    assert!(solution.feasible_solution().unwrap().objective_value() >= 1.0);
                }
                TerminationStatus::TimeLimit => {
                    assert!(solution.objective_value().is_none());
                    assert!(solution.mip_gap().is_none());
                    assert!(solution.feasible_solution().is_none());
                }
                other => panic!("unexpected feasible MIP status: {other:?}"),
            }
        }
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn ranged_rows_custom_keys_and_algorithm_specific_starts() {
    const CUSTOM: parameters::Parameter<f64> =
        parameters::Parameter::new(c"absolute_primal_tolerance");
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    model.maximize(2.0 * x + 7.0).unwrap();
    let row = model.add_constraint((x + 2.0).between(3.0, 5.0)).unwrap();
    let mut problem = model.into_problem(&context).unwrap();
    assert_eq!(problem.num_constraints().unwrap(), 1);
    assert_eq!(problem.native_row(row).unwrap(), 0);
    let mut options = settings(&context);
    options.set(CUSTOM, 1e-8).unwrap();
    assert_eq!(options.effective(&context, CUSTOM).unwrap(), 1e-8);
    for key in [
        parameters::RELATIVE_PRIMAL_TOLERANCE,
        parameters::ABSOLUTE_DUAL_TOLERANCE,
        parameters::RELATIVE_DUAL_TOLERANCE,
        parameters::ABSOLUTE_GAP_TOLERANCE,
        parameters::RELATIVE_GAP_TOLERANCE,
    ] {
        options.set(key, 1e-9).unwrap();
    }
    let mut session = problem.session(&options).unwrap();
    session.set_pdlp_primal_start(vec![1.0]).unwrap();
    assert!(session.solve().is_err()); // concurrent is not PDLP
    session
        .options_mut()
        .set(parameters::METHOD, Method::Pdlp)
        .unwrap();
    close(session.solve().unwrap().objective_value().unwrap(), 13.0);
    session
        .options_mut()
        .set_string("method", &Method::Pdlp.raw().to_string())
        .unwrap();
    close(session.solve().unwrap().objective_value().unwrap(), 13.0);
    session
        .options_mut()
        .set(parameters::METHOD, Method::DualSimplex)
        .unwrap();
    assert!(session.solve().is_err());
    session.clear_starts();
    session.set_snapshot_options(SnapshotOptions::SCALARS);
    let solution = session.solve().unwrap();
    let feasible = solution.feasible_solution().unwrap();
    assert_eq!(feasible.status(), PrimalStatus::Optimal);
    close(feasible.objective_value(), 13.0);
    assert!(feasible.primal().is_none());
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn maximization_duals_have_the_correct_signs() {
    // Maximize 2x + 3y, with x + y <= 4 and y <= 1. The optimal point is (3, 1).
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model
        .add_variable(Variable::continuous().bounds(0.0, 1.0))
        .unwrap();
    model.maximize(2.0 * x + 3.0 * y).unwrap();
    model.add_constraint((x + y).leq(4.0)).unwrap();
    let mut problem = model.compile(&context).unwrap();

    for presolve in [Presolve::Automatic, Presolve::Off] {
        let mut options = settings(&context);
        options.set(parameters::PRESOLVE, presolve).unwrap();
        let solution = problem
            .solve_with_snapshot(&options, SnapshotOptions::ALL)
            .unwrap();
        // The results are integers, but the solver is not exact.
        let rounded =
            |values: &[f64]| -> Vec<f64> { values.iter().map(|value| value.round()).collect() };
        assert_eq!(rounded(solution.primal_iterate().unwrap()), [3.0, 1.0]);
        assert_eq!(rounded(solution.dual().unwrap()), [2.0]);
        assert_eq!(rounded(solution.reduced_costs().unwrap()), [0.0, 1.0]);
        assert_eq!(solution.objective_value().unwrap().round(), 9.0);
    }
}

#[test]
#[ignore = "requires real cuOpt 26.10, native dependencies, and a supported GPU"]
fn a_solve_error_shows_the_message_from_cuopt() {
    let context = context();
    let mut model = Model::new();
    let x = model.add_variable(Variable::binary()).unwrap();
    model.minimize(x).unwrap();
    model.add_constraint(x.geq(0.5)).unwrap();
    let mut problem = model.compile(&context).unwrap();
    let mut options = settings(&context);
    options.set(parameters::PRESOLVE, Presolve::Off).unwrap();
    let mut session = problem.session(&options).unwrap();
    session.add_mip_start(vec![5.0]).unwrap(); // `x` cannot be more than 1.
    let error = session.solve().unwrap_err().to_string();
    assert!(
        error.ends_with("): Initial solution violates variable bounds."),
        "{error}"
    );
}
