//! Integration tests for runtime loading against generated library fixtures.

#![cfg(all(feature = "runtime-loading", target_os = "linux"))]
#[path = "../../cuopt-sys/tests/support/mod.rs"]
mod support;
use cuopt_rs::{CuOpt, Error, Model, Variable};

#[test]
fn runtime_rejects_incompatible_abi_and_version() {
    let path = support::fixture(&["TEST_INT_BYTES=8"]);
    // SAFETY: generated test library with deliberate ABI mismatch and safe initializers.
    let result = unsafe { CuOpt::load(path) };
    assert!(matches!(result, Err(Error::IncompatibleAbi { .. })));

    let (major, minor) = cuopt_rs::sys::HEADER_VERSION;
    for (other_major, other_minor) in [
        (major - 1, minor),
        (major + 1, minor),
        (major, minor - 1),
        (major, minor + 1),
    ] {
        let path = support::fixture(&[
            &format!("TEST_MAJOR={other_major}"),
            &format!("TEST_MINOR={other_minor}"),
        ]);
        // SAFETY: generated test library with deliberate version mismatch.
        let Err(error) = (unsafe { CuOpt::load(path) }) else {
            panic!("accepted cuOpt {other_major}.{other_minor}");
        };
        assert!(matches!(error, Error::IncompatibleVersion(_)));
        assert_eq!(
            error.to_string(),
            format!(
                "cuOpt {other_major}.{other_minor}.0 is incompatible; expected {major}.{minor}.x"
            )
        );
    }
}

#[test]
fn problem_keeps_library_alive_and_snapshot_detaches() {
    let path = support::fixture(&[]);
    // SAFETY: fixture is generated from pinned headers and has no foreign initializers.
    let cuopt = unsafe { CuOpt::load(path) }.unwrap();
    let mut model = Model::new();
    let x = model
        .add_variable(Variable::continuous().bounds(2.0, 3.0))
        .unwrap();
    model.minimize(x).unwrap();
    let mut problem = model.compile(&cuopt).unwrap();
    drop(cuopt);
    let settings = cuopt_rs::SolverOptions::new();
    let solution = problem.solve(&settings).unwrap();
    drop(problem);
    assert_eq!(solution.value(x).unwrap(), Some(2.0));
}
