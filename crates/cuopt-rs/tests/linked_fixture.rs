//! Smoke test for using the safe API with the linked native library.

#![cfg(all(feature = "linked", target_os = "linux"))]
use cuopt_rs::{CuOpt, Model, Variable};

#[test]
#[ignore = "run explicitly with the generated test library on the link and loader paths"]
fn linked_objects_use_the_same_safe_api() {
    let cuopt = CuOpt::new().unwrap();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(2.0, 3.0))
        .unwrap();
    model.minimize(x).unwrap();
    let mut problem = model.compile(&cuopt).unwrap();
    let settings = cuopt_rs::SolverOptions::new();
    let solution = problem.solve(&settings).unwrap();
    drop(problem);
    drop(cuopt);
    assert_eq!(solution.value(x).unwrap(), Some(2.0));
}
