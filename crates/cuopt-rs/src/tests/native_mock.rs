//! Mock-native tests for resource ownership, callbacks, and solver operations.

use crate::{backend::CallbackGuard, tests::stubs, *};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::{CStr, c_char, c_void},
    rc::Rc,
    sync::{Arc, Mutex},
};

#[derive(Default)]
struct Control {
    destroyed: Vec<&'static str>,
    creation_error: bool,
    solve_code: i32,
    solution_error: i32,
    version_calls: usize,
    solves: usize,
    settings_created: usize,
    parameter_writes: usize,
    objective_reads: usize,
    empty_mip: bool,
    primal_reads: usize,
    dual_reads: usize,
    reduced_cost_reads: usize,
    statistics_reads: usize,
    quadratic_error: bool,
    quadratic_calls: usize,
    injected_values: Vec<f64>,
    injected_objective: f64,
    registrations: usize,
    unavailable: bool,
    termination: i32,
}
thread_local! { static CONTROL: RefCell<Control> = RefCell::new(Control::default()); }

struct MockSettings {
    log: sys::cuOptLogCallback,
    incumbent: sys::cuOptMIPGetSolutionCallback,
    inject: sys::cuOptMIPSetSolutionCallback,
    log_data: *mut c_void,
    incumbent_data: *mut c_void,
    inject_data: *mut c_void,
    integers: BTreeMap<String, i32>,
    floats: BTreeMap<String, f64>,
    strings: BTreeMap<String, String>,
    initial: Option<(*const f64, usize)>,
}
impl Default for MockSettings {
    fn default() -> Self {
        Self {
            log: None,
            incumbent: None,
            inject: None,
            log_data: std::ptr::null_mut(),
            incumbent_data: std::ptr::null_mut(),
            inject_data: std::ptr::null_mut(),
            integers: BTreeMap::new(),
            floats: BTreeMap::new(),
            strings: BTreeMap::new(),
            initial: None,
        }
    }
}

struct MockProblem {
    variables: usize,
    rows: usize,
    objective: Vec<f64>,
    is_mip: bool,
    has_quadratic: bool,
}

struct MockSolution {
    variables: usize,
    rows: usize,
    termination: i32,
}

unsafe extern "C" fn int_size() -> i8 {
    4
}
unsafe extern "C" fn float_size() -> i8 {
    8
}
unsafe extern "C" fn wrong_int_size() -> i8 {
    8
}
unsafe extern "C" fn wrong_float_size() -> i8 {
    4
}

unsafe extern "C" fn version(a: *mut i32, b: *mut i32, c: *mut i32) -> i32 {
    CONTROL.with(|control| control.borrow_mut().version_calls += 1);

    // SAFETY: called with initialized scalar outputs from CuOpt's ABI check.
    unsafe {
        *a = 26;
        *b = 10;
        *c = 0;
    }
    0
}

unsafe extern "C" fn old_version(a: *mut i32, b: *mut i32, c: *mut i32) -> i32 {
    // SAFETY: same scalar output contract as version.
    unsafe {
        version(a, b, c);
        *b = 8;
    }
    0
}

unsafe extern "C" fn create_settings(out: *mut sys::cuOptSolverSettings) -> i32 {
    CONTROL.with(|c| c.borrow_mut().settings_created += 1);
    // SAFETY: wrapper passes an exclusive output pointer; ownership transfers to its Handle.
    unsafe {
        *out = Box::into_raw(Box::<MockSettings>::default()).cast();
    }
    0
}

unsafe extern "C" fn destroy_settings(pointer: *mut sys::cuOptSolverSettings) {
    // SAFETY: Handle destroys exactly one allocation returned by create_settings.
    unsafe {
        drop(Box::from_raw((*pointer).cast::<MockSettings>()));
        *pointer = std::ptr::null_mut();
    }
    CONTROL.with(|control| control.borrow_mut().destroyed.push("settings"));
}

unsafe extern "C" fn create_problem(
    rows: i32,
    variables: i32,
    _sense: i32,
    _offset: f64,
    objective: *const f64,
    _offsets: *const i32,
    _indices: *const i32,
    _values: *const f64,
    _row_lower: *const f64,
    _row_upper: *const f64,
    _lower: *const f64,
    _upper: *const f64,
    types: *const c_char,
    out: *mut sys::cuOptOptimizationProblem,
) -> i32 {
    // SAFETY: validated model buffers have exactly variables entries and out is exclusive.
    unsafe {
        let objective = std::slice::from_raw_parts(objective, variables as usize).to_vec();
        let is_mip =
            std::slice::from_raw_parts(types, variables as usize).contains(&sys::CUOPT_INTEGER);
        *out = Box::into_raw(Box::new(MockProblem {
            variables: variables as usize,
            rows: rows as usize,
            objective,
            is_mip,
            has_quadratic: false,
        }))
        .cast();
    }
    CONTROL.with(|control| {
        if control.borrow().creation_error {
            6
        } else {
            0
        }
    })
}

unsafe extern "C" fn destroy_problem(pointer: *mut sys::cuOptOptimizationProblem) {
    // SAFETY: Handle owns one allocation from create_problem.
    unsafe {
        drop(Box::from_raw((*pointer).cast::<MockProblem>()));
        *pointer = std::ptr::null_mut();
    }
    CONTROL.with(|control| control.borrow_mut().destroyed.push("problem"));
}

unsafe extern "C" fn int_attribute(
    problem: sys::cuOptOptimizationProblem,
    selector: i32,
    out: *mut i32,
) -> i32 {
    // SAFETY: native calls use a live MockProblem and exclusive scalar output.
    let problem = unsafe { &*problem.cast::<MockProblem>() };
    let value = match selector {
        sys::CUOPT_ATTR_NUM_VARIABLES => problem.variables as i32,
        sys::CUOPT_ATTR_NUM_CONSTRAINTS | sys::CUOPT_ATTR_NUM_LINEAR_CONSTRAINTS => {
            problem.rows as i32
        }
        sys::CUOPT_ATTR_IS_MIP => i32::from(problem.is_mip),
        sys::CUOPT_ATTR_HAS_QUADRATIC_OBJECTIVE => i32::from(problem.has_quadratic),
        sys::CUOPT_ATTR_HAS_QUADRATIC_CONSTRAINTS => 0,
        _ => return 1,
    };

    // SAFETY: exclusive scalar output from wrapper.
    unsafe {
        *out = value;
    }
    0
}

unsafe extern "C" fn register_log(
    settings: sys::cuOptSolverSettings,
    callback: sys::cuOptLogCallback,
    data: *mut c_void,
) -> i32 {
    // SAFETY: settings is a live exclusively borrowed MockSettings.
    let settings = unsafe { &mut *settings.cast::<MockSettings>() };
    settings.log = callback;
    settings.log_data = data;
    CONTROL.with(|control| control.borrow_mut().registrations += 1);
    0
}

unsafe extern "C" fn register_incumbent(
    settings: sys::cuOptSolverSettings,
    callback: sys::cuOptMIPGetSolutionCallback,
    data: *mut c_void,
) -> i32 {
    // SAFETY: settings is a live exclusively borrowed MockSettings.
    let settings = unsafe { &mut *settings.cast::<MockSettings>() };
    settings.incumbent = callback;
    settings.incumbent_data = data;
    CONTROL.with(|control| control.borrow_mut().registrations += 1);
    0
}

unsafe extern "C" fn register_inject(
    settings: sys::cuOptSolverSettings,
    callback: sys::cuOptMIPSetSolutionCallback,
    data: *mut c_void,
) -> i32 {
    // SAFETY: settings is a live exclusively borrowed MockSettings.
    let settings = unsafe { &mut *settings.cast::<MockSettings>() };
    settings.inject = callback;
    settings.inject_data = data;
    CONTROL.with(|control| control.borrow_mut().registrations += 1);
    0
}

unsafe extern "C" fn solve(
    problem: sys::cuOptOptimizationProblem,
    settings: sys::cuOptSolverSettings,
    out: *mut sys::cuOptSolution,
) -> i32 {
    // SAFETY: Problem::solve supplies live handles with exclusive mutation access.
    let (problem, settings) = unsafe {
        (
            &*problem.cast::<MockProblem>(),
            &mut *settings.cast::<MockSettings>(),
        )
    };
    CONTROL.with(|control| control.borrow_mut().solves += 1);
    if let Some((pointer, n)) = settings.initial {
        // SAFETY: Settings retains the registered initial buffer for its full lifetime.
        let initial = unsafe { std::slice::from_raw_parts(pointer, n) };
        assert_eq!(initial, &[1.0, 2.0]);
    }
    if let Some(callback) = settings.log {
        // SAFETY: stable callback context and NUL-terminated message live through this call.
        unsafe {
            callback(c"mock solve".as_ptr(), settings.log_data);
        }
        let data = settings.log_data as usize;
        std::thread::spawn(move || {
            // SAFETY: solve joins before returning; callback state is protected by a Mutex.
            unsafe {
                callback(c"worker log".as_ptr(), data as *mut c_void);
            }
        })
        .join()
        .unwrap();
    }
    let mut values = vec![1.0; problem.variables];
    let objective = problem.objective.iter().sum::<f64>();
    let bound = 0.0;
    if let Some(callback) = settings.incumbent {
        // SAFETY: all buffers have the declared original dimensions and scalar values.
        unsafe {
            callback(values.as_ptr(), &objective, &bound, settings.incumbent_data);
        }
    }

    if let Some(callback) = settings.inject {
        let mut candidate_objective = f64::INFINITY;
        // SAFETY: exclusive output buffers have the original model dimension.
        unsafe {
            callback(
                values.as_mut_ptr(),
                &mut candidate_objective,
                &bound,
                settings.inject_data,
            );
        }
        CONTROL.with(|c| {
            let mut c = c.borrow_mut();
            c.injected_values = values.clone();
            c.injected_objective = candidate_objective;
        });
    }

    let termination = CONTROL.with(|control| control.borrow().termination);
    // SAFETY: output pointer is exclusive and receives an owned mock allocation.
    unsafe {
        *out = Box::into_raw(Box::new(MockSolution {
            variables: problem.variables,
            rows: problem.rows,
            termination,
        }))
        .cast();
    }
    CONTROL.with(|control| control.borrow().solve_code)
}

unsafe extern "C" fn destroy_solution(pointer: *mut sys::cuOptSolution) {
    // SAFETY: exclusive ownership of a single allocation returned by solve.
    unsafe {
        drop(Box::from_raw((*pointer).cast::<MockSolution>()));
        *pointer = std::ptr::null_mut();
    }

    CONTROL.with(|control| control.borrow_mut().destroyed.push("solution"));
}

unsafe extern "C" fn termination(solution: sys::cuOptSolution, out: *mut i32) -> i32 {
    // SAFETY: live mock handle and exclusive output.
    unsafe {
        *out = (*solution.cast::<MockSolution>()).termination;
    }

    0
}

unsafe extern "C" fn error_status(_solution: sys::cuOptSolution, out: *mut i32) -> i32 {
    // SAFETY: exclusive scalar output.
    unsafe {
        *out = CONTROL.with(|control| control.borrow().solution_error);
    }

    0
}

unsafe extern "C" fn error_string(
    _solution: sys::cuOptSolution,
    out: *mut c_char,
    size: i32,
) -> i32 {
    let bytes = c"native failure detail".to_bytes_with_nul();
    assert!(size as usize >= bytes.len());

    // SAFETY: wrapper provides size bytes, enough for this terminated message.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast::<u8>(), bytes.len());
    }

    0
}

unsafe extern "C" fn primal(solution: sys::cuOptSolution, out: *mut f64) -> i32 {
    CONTROL.with(|c| c.borrow_mut().primal_reads += 1);
    if CONTROL.with(|control| control.borrow().unavailable) {
        return 1;
    }

    // SAFETY: output has the original variable count recorded in this live solution.
    unsafe {
        for i in 0..(*solution.cast::<MockSolution>()).variables {
            *out.add(i) = i as f64 + 1.0;
        }
    }

    0
}

unsafe extern "C" fn dual(solution: sys::cuOptSolution, out: *mut f64) -> i32 {
    CONTROL.with(|c| c.borrow_mut().dual_reads += 1);
    // SAFETY: output has the original constraint count recorded in this live solution.
    unsafe {
        for i in 0..(*solution.cast::<MockSolution>()).rows {
            *out.add(i) = 0.0;
        }
    }

    0
}

unsafe extern "C" fn reduced_costs(solution: sys::cuOptSolution, out: *mut f64) -> i32 {
    CONTROL.with(|c| c.borrow_mut().reduced_cost_reads += 1);
    // SAFETY: the wrapper supplies a buffer matching this live solution's variable count.
    unsafe {
        for i in 0..(*solution.cast::<MockSolution>()).variables {
            *out.add(i) = 0.0;
        }
    }

    0
}

unsafe extern "C" fn solution_int_attribute(
    _solution: sys::cuOptSolution,
    _selector: i32,
    _out: *mut i32,
) -> i32 {
    CONTROL.with(|c| c.borrow_mut().statistics_reads += 1);

    1
}

unsafe extern "C" fn solution_float_attribute(
    _solution: sys::cuOptSolution,
    selector: i32,
    out: *mut f64,
) -> i32 {
    CONTROL.with(|c| c.borrow_mut().statistics_reads += 1);
    if CONTROL.with(|c| c.borrow().empty_mip)
        && matches!(
            selector,
            sys::CUOPT_SOLUTION_ATTR_MIP_MAX_CONSTRAINT_VIOLATION
                | sys::CUOPT_SOLUTION_ATTR_MIP_MAX_INT_VIOLATION
                | sys::CUOPT_SOLUTION_ATTR_MIP_MAX_VARIABLE_BOUND_VIOLATION
        )
    {
        // SAFETY: the wrapper supplies one initialized scalar output. These
        // successful zero placeholders reproduce the native empty-MIP contract.
        unsafe {
            *out = 0.0;
        }
        return 0;
    }

    1
}

unsafe extern "C" fn objective(_solution: sys::cuOptSolution, out: *mut f64) -> i32 {
    CONTROL.with(|c| c.borrow_mut().objective_reads += 1);
    // SAFETY: exclusive initialized scalar output.
    unsafe {
        *out = if CONTROL.with(|c| c.borrow().empty_mip) {
            0.0
        } else {
            3.0
        };
    }
    0
}

unsafe extern "C" fn set_initial(
    settings: sys::cuOptSolverSettings,
    values: *const f64,
    n: i32,
) -> i32 {
    // SAFETY: live exclusively borrowed mock settings and buffer retained by wrapper.
    unsafe {
        (*settings.cast::<MockSettings>()).initial = Some((values, n as usize));
    }

    0
}

unsafe extern "C" fn set_integer(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    value: i32,
) -> i32 {
    CONTROL.with(|c| c.borrow_mut().parameter_writes += 1);
    // SAFETY: live settings and CString-owned parameter name.
    unsafe {
        (*settings.cast::<MockSettings>())
            .integers
            .insert(CStr::from_ptr(name).to_string_lossy().into_owned(), value);
    }

    0
}

unsafe extern "C" fn get_integer(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    out: *mut i32,
) -> i32 {
    // SAFETY: live settings, CString-owned name and exclusive scalar output.
    unsafe {
        *out = *(*settings.cast::<MockSettings>())
            .integers
            .get(CStr::from_ptr(name).to_str().unwrap())
            .unwrap_or(&0);
    }

    0
}

unsafe extern "C" fn set_float(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    value: f64,
) -> i32 {
    CONTROL.with(|c| c.borrow_mut().parameter_writes += 1);
    // SAFETY: live settings and CString-owned name.
    unsafe {
        (*settings.cast::<MockSettings>())
            .floats
            .insert(CStr::from_ptr(name).to_string_lossy().into_owned(), value);
    }

    0
}

unsafe extern "C" fn get_float(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    out: *mut f64,
) -> i32 {
    // SAFETY: live settings, CString-owned name and exclusive scalar output.
    unsafe {
        *out = *(*settings.cast::<MockSettings>())
            .floats
            .get(CStr::from_ptr(name).to_str().unwrap())
            .unwrap_or(&0.0);
    }

    0
}

unsafe extern "C" fn set_string(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    value: *const c_char,
) -> i32 {
    CONTROL.with(|c| c.borrow_mut().parameter_writes += 1);
    // SAFETY: live settings and CString-owned name/value strings.
    unsafe {
        (*settings.cast::<MockSettings>()).strings.insert(
            CStr::from_ptr(name).to_string_lossy().into_owned(),
            CStr::from_ptr(value).to_string_lossy().into_owned(),
        );
    }

    0
}

unsafe extern "C" fn get_string(
    settings: sys::cuOptSolverSettings,
    name: *const c_char,
    capacity: i32,
    out: *mut c_char,
) -> i32 {
    // SAFETY: live settings and CString-owned name.
    let value = unsafe {
        (*settings.cast::<MockSettings>())
            .strings
            .get(CStr::from_ptr(name).to_str().unwrap())
    };
    let Some(value) = value else {
        return 1;
    };
    let n = value.len().min(capacity as usize - 1);

    // SAFETY: capacity is positive and output has that many initialized bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(value.as_ptr(), out.cast::<u8>(), n);
        *out.add(n) = 0;
    }

    0
}

unsafe extern "C" fn set_quadratic(
    problem: sys::cuOptOptimizationProblem,
    _entries: i32,
    _rows: *const i32,
    _columns: *const i32,
    _values: *const f64,
) -> i32 {
    // SAFETY: the setter receives a live exclusively borrowed mock problem.
    unsafe {
        (*problem.cast::<MockProblem>()).has_quadratic = true;
    }
    CONTROL.with(|c| {
        let mut c = c.borrow_mut();
        c.quadratic_calls += 1;
        if c.quadratic_error { 6 } else { 0 }
    })
}

pub(crate) fn fail_quadratic() {
    CONTROL.with(|c| c.borrow_mut().quadratic_error = true);
}

fn table() -> sys::Api {
    let mut api = stubs::api();
    api.cuOptGetIntSize = int_size;
    api.cuOptGetFloatSize = float_size;
    api.cuOptGetVersion = version;
    api.cuOptCreateSolverSettings = create_settings;
    api.cuOptDestroySolverSettings = destroy_settings;
    api.cuOptCreateRangedProblem = create_problem;
    api.cuOptSetQuadraticObjective = set_quadratic;
    api.cuOptDestroyProblem = destroy_problem;
    api.cuOptGetProblemIntAttribute = int_attribute;
    api.cuOptSetLogCallback = register_log;
    api.cuOptSetMIPGetSolutionCallback = register_incumbent;
    api.cuOptSetMIPSetSolutionCallback = register_inject;
    api.cuOptSolve = solve;
    api.cuOptDestroySolution = destroy_solution;
    api.cuOptGetTerminationStatus = termination;
    api.cuOptGetErrorStatus = error_status;
    api.cuOptGetErrorString = error_string;
    api.cuOptGetPrimalSolution = primal;
    api.cuOptGetDualSolution = dual;
    api.cuOptGetReducedCosts = reduced_costs;
    api.cuOptGetSolutionIntAttribute = solution_int_attribute;
    api.cuOptGetSolutionFloatAttribute = solution_float_attribute;
    api.cuOptGetObjectiveValue = objective;
    api.cuOptGetMIPGap = objective;
    api.cuOptGetDualObjectiveValue = objective;
    api.cuOptSetInitialPrimalSolution = set_initial;
    api.cuOptSetInitialDualSolution = set_initial;
    api.cuOptAddMIPStart = set_initial;
    api.cuOptSetIntegerParameter = set_integer;
    api.cuOptGetIntegerParameter = get_integer;
    api.cuOptSetFloatParameter = set_float;
    api.cuOptGetFloatParameter = get_float;
    api.cuOptSetParameter = set_string;
    api.cuOptGetParameter = get_string;
    api
}

pub(crate) fn context() -> CuOpt {
    CONTROL.with(|control| {
        *control.borrow_mut() = Control {
            termination: sys::CUOPT_TERMINATION_STATUS_OPTIMAL,
            ..Control::default()
        }
    });

    CuOpt::with_api(table()).unwrap()
}

fn model() -> (Model, VariableId) {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model.add_variable(Variable::continuous()).unwrap();
    model.minimize(x + y).unwrap();
    model.add_constraint((x + y).geq(1.0)).unwrap();
    (model, x)
}

#[test]
fn sessions_reuse_only_unregistered_settings_and_invalidate_after_edits_and_errors() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut options = SolverOptions::new();
    options.set(parameters::TIME_LIMIT, 1.0).unwrap();
    let mut session = problem.session(&options).unwrap();
    for _ in 0..3 {
        session.solve().unwrap();
    }

    CONTROL.with(|c| {
        assert_eq!(
            (c.borrow().settings_created, c.borrow().parameter_writes),
            (1, 1)
        )
    });
    session
        .options_mut()
        .set(parameters::TIME_LIMIT, 2.0)
        .unwrap();
    for _ in 0..2 {
        session.solve().unwrap();
    }

    CONTROL.with(|c| {
        assert_eq!(
            (c.borrow().settings_created, c.borrow().parameter_writes),
            (2, 2)
        )
    });
    session.on_log(|_| Ok(())).unwrap();
    for _ in 0..2 {
        session.solve().unwrap();
    }
    CONTROL.with(|c| assert_eq!(c.borrow().settings_created, 4));

    session.clear_callbacks().unwrap();
    for _ in 0..2 {
        session.solve().unwrap();
    }
    CONTROL.with(|c| assert_eq!(c.borrow().settings_created, 5));
    CONTROL.with(|c| c.borrow_mut().solve_code = 6);
    assert!(session.solve().is_err());

    CONTROL.with(|c| c.borrow_mut().solve_code = 0);
    session.solve().unwrap();
    CONTROL.with(|c| assert_eq!(c.borrow().settings_created, 6));
}

#[test]
fn missing_mip_incumbents_never_publish_placeholder_scalars_or_copy_vectors() {
    let context = context();
    let mut model = Model::new();
    model.add_variable(Variable::binary()).unwrap();
    let mut problem = model.compile(&context).unwrap();
    for status in [
        sys::CUOPT_TERMINATION_STATUS_TIME_LIMIT,
        sys::CUOPT_TERMINATION_STATUS_WORK_LIMIT,
        sys::CUOPT_TERMINATION_STATUS_INFEASIBLE,
        sys::CUOPT_TERMINATION_STATUS_NO_TERMINATION,
    ] {
        CONTROL.with(|c| {
            let mut c = c.borrow_mut();
            c.termination = status;
            c.empty_mip = true;
        });
        for policy in [
            SnapshotOptions::ALL,
            SnapshotOptions::PRIMAL,
            SnapshotOptions::SCALARS,
        ] {
            let solution = problem
                .solve_with_snapshot(&SolverOptions::new(), policy)
                .unwrap();
            assert!(solution.feasible_solution().is_none());
            assert_eq!(solution.objective_value(), None);
            assert_eq!(solution.mip_gap(), None);
            assert_eq!(solution.primal_iterate(), None);

            for attr in [
                SolutionFloatAttribute::MipMaxConstraintViolation,
                SolutionFloatAttribute::MipMaxIntegerViolation,
                SolutionFloatAttribute::MipMaxBoundViolation,
            ] {
                assert_eq!(solution.float_attribute(attr), None);
            }
        }
    }

    CONTROL.with(|c| {
        assert_eq!(
            (c.borrow().objective_reads, c.borrow().primal_reads),
            (0, 0)
        )
    });
}

#[test]
fn scalar_snapshots_keep_certified_solution_metadata_and_custom_typed_parameters() {
    const CUSTOM: parameters::Parameter<f64> = parameters::Parameter::new(c"custom_float");
    let context = context();
    let mut options = SolverOptions::new();
    options.set(CUSTOM, 2.5).unwrap();
    assert_eq!(options.get(CUSTOM).unwrap(), Some(2.5));
    assert_eq!(options.effective(&context, CUSTOM).unwrap(), 2.5);

    for mip in [false, true] {
        let mut model = Model::new();
        let x = model
            .add_variable(if mip {
                Variable::binary()
            } else {
                Variable::continuous()
            })
            .unwrap();
        let mut problem = model.compile(&context).unwrap();
        let solution = problem
            .solve_with_snapshot(&options, SnapshotOptions::SCALARS)
            .unwrap();
        let feasible = solution.feasible_solution().unwrap();
        assert_eq!(feasible.status(), PrimalStatus::Optimal);
        assert_eq!(feasible.objective_value(), 3.0);
        assert!(feasible.values().is_none());
        assert_eq!(feasible.value(x).unwrap(), None);

        let mut foreign = Model::new();
        assert!(
            feasible
                .value(foreign.add_variable(Variable::continuous()).unwrap())
                .is_err()
        );
        assert_eq!(feasible.mip_gap(), mip.then_some(3.0));
    }

    CONTROL.with(|c| assert_eq!(c.borrow().primal_reads, 0));
}

#[test]
fn rejects_widths_before_writing_version_outputs() {
    let _context = context();
    CONTROL.with(|control| control.borrow_mut().version_calls = 0);
    let mut api = table();
    api.cuOptGetIntSize = wrong_int_size;
    assert!(matches!(
        CuOpt::with_api(api),
        Err(Error::IncompatibleAbi { .. })
    ));

    let mut api = table();
    api.cuOptGetFloatSize = wrong_float_size;
    assert!(matches!(
        CuOpt::with_api(api),
        Err(Error::IncompatibleAbi { .. })
    ));

    CONTROL.with(|control| assert_eq!(control.borrow().version_calls, 0));
    let mut api = table();
    api.cuOptGetVersion = old_version;
    assert!(matches!(
        CuOpt::with_api(api),
        Err(Error::IncompatibleVersion(_))
    ));
}

#[test]
fn failed_creation_and_failed_solve_release_partial_handles() {
    let context = context();
    CONTROL.with(|control| control.borrow_mut().creation_error = true);
    assert!(model().0.compile(&context).is_err());

    CONTROL.with(|control| {
        assert_eq!(control.borrow().destroyed, ["problem"]);
        control.borrow_mut().creation_error = false;
    });

    let mut problem = model().0.compile(&context).unwrap();
    let settings = SolverOptions::new();
    CONTROL.with(|control| control.borrow_mut().solve_code = 6);
    match problem.solve(&settings) {
        Err(Error::Api {
            code: 6,
            message: Some(message),
            ..
        }) => assert_eq!(message, "native failure detail"),
        _ => panic!("native failure should preserve diagnostics"),
    }

    CONTROL.with(|control| {
        assert_eq!(
            control.borrow().destroyed,
            ["problem", "solution", "settings"]
        )
    });
    CONTROL.with(|control| {
        let mut control = control.borrow_mut();
        control.solve_code = 0;
        control.solution_error = 6;
    });
    assert!(matches!(
        problem.solve(&settings),
        Err(Error::Api {
            operation: "cuOptSolve",
            code: 6,
            message: Some(_),
            ..
        })
    ));
}

#[test]
fn snapshot_copies_once_and_outlives_all_native_objects() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Solution>();
    let context = context();
    let weak = Rc::downgrade(&context.backend);
    let (model, x) = model();
    let mut problem = model.compile(&context).unwrap();
    let solution = problem
        .solve_with_snapshot(&SolverOptions::new(), SnapshotOptions::ALL)
        .unwrap();
    let before = CONTROL.with(|c| c.borrow().primal_reads);
    for _ in 0..100 {
        assert_eq!(solution.value(x).unwrap(), Some(1.0));
        assert_eq!(solution.objective_value(), Some(3.0));
    }

    CONTROL.with(|c| assert_eq!(c.borrow().primal_reads, before));
    assert_eq!(solution.dual(), Some([0.0].as_slice()));

    let primal = solution.primal_iterate_owned().unwrap();
    drop(problem);
    drop(context);
    assert!(weak.upgrade().is_none());

    let solution = std::thread::spawn(move || {
        assert_eq!(solution.value(x).unwrap(), Some(1.0));
        solution
    })
    .join()
    .unwrap();
    assert_eq!(solution.primal_iterate().unwrap(), primal);

    CONTROL.with(|c| assert_eq!(c.borrow().destroyed, ["solution", "settings", "problem"]));
}

#[test]
fn callbacks_are_stable_serialized_and_cannot_reenter_cuopt() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut settings = problem.session(&SolverOptions::new()).unwrap();
    let logs = Arc::new(Mutex::new(Vec::new()));
    let copy = logs.clone();
    settings
        .on_log(move |message| {
            assert!(matches!(
                CuOpt::with_api(table()),
                Err(Error::ReentrantCall)
            ));
            copy.lock().unwrap().push(message.to_owned());
            Ok(())
        })
        .unwrap();

    let mut settings = Box::new(settings);
    settings
        .on_incumbent(|incumbent| {
            assert_eq!(incumbent.values, [1.0, 1.0]);
            Ok(())
        })
        .unwrap();
    settings
        .on_mip_candidate(|candidate| {
            candidate.values[..2].copy_from_slice(&[1.0, 2.0]);
            Ok(Some(3.0))
        })
        .unwrap();
    settings.solve().unwrap();
    assert_eq!(*logs.lock().unwrap(), ["mock solve", "worker log"]);

    CONTROL.with(|c| {
        let c = c.borrow();
        assert_eq!(c.injected_values, [1.0, 2.0]);
        assert_eq!(c.injected_objective, 3.0);
    });
    settings.on_incumbent(|_| Ok(())).unwrap();
    settings.clear_callbacks().unwrap();
    settings.solve().unwrap();
    CONTROL.with(|control| assert_eq!(control.borrow().registrations, 3));
}

#[test]
fn callback_panics_and_bad_candidates_surface_after_native_cleanup() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut settings = problem.session(&SolverOptions::new()).unwrap();
    settings.on_log(|_| panic!("callback boom")).unwrap();
    assert!(
        matches!(settings.solve(), Err(Error::Callback(CallbackError::Panic { message, kind: CallbackKind::Log })) if message == "callback boom")
    );

    CONTROL.with(|control| assert_eq!(control.borrow().destroyed, ["solution", "settings"]));
    settings.clear_callbacks().unwrap();
    settings
        .on_mip_candidate(|candidate| {
            candidate.values[..1].copy_from_slice(&[1.0]);
            Ok(Some(1.0))
        })
        .unwrap();
    assert!(matches!(settings.solve(), Err(Error::Callback(_))));

    settings.clear_callbacks().unwrap();
    assert!(settings.solve().is_ok());
}

#[test]
fn settings_roundtrip_typed_values_and_long_strings() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<SolverOptions>();

    let context = context();
    let mut settings = SolverOptions::new();
    settings.set(parameters::TIME_LIMIT, 2.5).unwrap();
    settings.set(parameters::METHOD, Method::Barrier).unwrap();
    settings.set(parameters::LOG_TO_CONSOLE, true).unwrap();
    assert_eq!(settings.get(parameters::TIME_LIMIT).unwrap(), Some(2.5));
    assert_eq!(
        settings.get(parameters::METHOD).unwrap(),
        Some(Method::Barrier)
    );
    assert_eq!(
        settings.get(parameters::LOG_TO_CONSOLE).unwrap(),
        Some(true)
    );

    let long = "a".repeat(8000);
    settings.set(parameters::LOG_FILE, long.clone()).unwrap();
    assert_eq!(settings.get(parameters::LOG_FILE).unwrap(), Some(long));
    assert!(settings.set_string("x", "bad\0string").is_err());
    assert!(settings.set_float("x", f64::NAN).is_err());
    assert_eq!(
        settings
            .effective(&context, parameters::TIME_LIMIT)
            .unwrap(),
        2.5
    );
    assert_eq!(
        settings.effective(&context, parameters::METHOD).unwrap(),
        Method::Barrier
    );
    assert!(
        settings
            .effective(&context, parameters::LOG_TO_CONSOLE)
            .unwrap()
    );
    assert_eq!(
        settings.effective(&context, parameters::LOG_FILE).unwrap(),
        "a".repeat(8000)
    );

    settings.validate(&context).unwrap();
    settings.unset(parameters::TIME_LIMIT);
    assert_eq!(settings.get(parameters::TIME_LIMIT).unwrap(), None);
}

#[test]
fn initial_buffers_are_retained_and_dimensions_checked_before_solve() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut options = SolverOptions::new();
    options.set(parameters::METHOD, Method::Pdlp).unwrap();
    let mut settings = problem.session(&options).unwrap();
    settings.set_pdlp_primal_start(vec![1.0, 2.0]).unwrap();
    for _ in 0..30 {
        settings.set_pdlp_primal_start(vec![1.0, 2.0]).unwrap();
    }
    assert!(settings.solve().is_ok());
    assert!(settings.set_pdlp_primal_start(vec![1.0]).is_err());

    settings.clear_starts();
    assert!(settings.solve().is_ok());

    CONTROL.with(|control| assert_eq!(control.borrow().solves, 2));
}

#[test]
fn unavailable_results_and_nonoptimal_termination_are_not_api_errors() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let settings = SolverOptions::new();
    CONTROL.with(|control| {
        let mut control = control.borrow_mut();
        control.unavailable = true;
        control.termination = sys::CUOPT_TERMINATION_STATUS_INFEASIBLE;
    });

    let solution = problem.solve(&settings).unwrap();
    assert_eq!(solution.termination_status(), TerminationStatus::Infeasible);
    assert_eq!(solution.primal_iterate(), None);
    assert_eq!(solution.objective_value(), None);
    assert_eq!(
        solution.float_attribute(SolutionFloatAttribute::MipPresolveTime),
        None
    );
}

#[test]
fn cross_context_and_foreign_solution_variables_are_rejected() {
    let context = context();
    let other = CuOpt::with_api(table()).unwrap();
    let mut problem = model().0.compile(&context).unwrap();
    assert!(matches!(
        problem.solve_native(
            &crate::settings::NativeSettings::new(other.backend.clone(), &SolverOptions::new())
                .unwrap(),
            SnapshotOptions::ALL
        ),
        Err(Error::CrossContext)
    ));

    let settings = SolverOptions::new();
    let solution = problem.solve(&settings).unwrap();
    assert!(solution.value(model().1).is_err());
}

#[test]
fn native_destruction_is_deferred_until_callback_exit() {
    let context = context();
    let mut settings =
        crate::settings::NativeSettings::new(context.backend.clone(), &SolverOptions::new())
            .unwrap();
    let capture = Arc::new(());
    let callback_capture = capture.clone();
    let state = Rc::new(Mutex::new(crate::callbacks::State::default()));
    state.lock().unwrap().log = Some(Box::new(move |_| {
        let _ = &callback_capture;
        Ok(())
    }));
    settings.attach_callbacks(state).unwrap();
    {
        let _guard = CallbackGuard::enter();
        drop(settings);
        assert_eq!(Arc::strong_count(&capture), 2);
        CONTROL.with(|c| assert!(c.borrow().destroyed.is_empty()));
    }
    crate::backend::flush_drops();
    assert_eq!(Arc::strong_count(&capture), 1);

    CONTROL.with(|c| assert_eq!(c.borrow().destroyed, ["settings"]));
}

#[test]
fn selective_snapshots_skip_native_copies_and_share_mappings() {
    let context = context();
    let (model, x) = model();
    let mut problem = model.compile(&context).unwrap();
    let options = SolverOptions::new();
    let scalars = problem
        .solve_with_snapshot(&options, SnapshotOptions::SCALARS)
        .unwrap();
    assert_eq!(scalars.objective_value(), Some(3.0));
    assert_eq!(scalars.primal_status(), PrimalStatus::Optimal);
    assert!(scalars.primal_iterate().is_none());
    assert!(scalars.lp_statistics().is_none());
    assert_eq!(scalars.value(x).unwrap(), None);

    CONTROL.with(|c| {
        let c = c.borrow();
        assert_eq!(
            (
                c.primal_reads,
                c.dual_reads,
                c.reduced_cost_reads,
                c.statistics_reads
            ),
            (0, 0, 0, 0)
        );
    });
    let primal = problem
        .solve_with_snapshot(&options, SnapshotOptions::PRIMAL)
        .unwrap();
    assert_eq!(primal.primal_status(), PrimalStatus::Optimal);
    assert_eq!(primal.value(x).unwrap(), Some(1.0));
    assert!(primal.dual().is_none());
    assert!(primal.reduced_costs().is_none());

    CONTROL.with(|c| {
        let c = c.borrow();
        assert_eq!(
            (
                c.primal_reads,
                c.dual_reads,
                c.reduced_cost_reads,
                c.statistics_reads
            ),
            (1, 0, 0, 0)
        );
    });
    let full = problem
        .solve_with_snapshot(&options, SnapshotOptions::ALL)
        .unwrap();
    CONTROL.with(|c| {
        let c = c.borrow();
        assert_eq!(
            (
                c.primal_reads,
                c.dual_reads,
                c.reduced_cost_reads,
                c.statistics_reads
            ),
            (2, 1, 1, 5)
        );
    });
    assert!(std::ptr::eq(
        primal.compilation_map().unwrap(),
        full.compilation_map().unwrap()
    ));
    assert!(std::ptr::eq(
        problem.compilation_map().unwrap(),
        full.compilation_map().unwrap()
    ));
}

#[test]
fn uncertified_iterates_are_separate_from_feasible_values() {
    let context = context();
    let (model, x) = model();
    let mut problem = model.compile(&context).unwrap();
    for termination in [
        sys::CUOPT_TERMINATION_STATUS_INFEASIBLE,
        sys::CUOPT_TERMINATION_STATUS_TIME_LIMIT,
    ] {
        CONTROL.with(|c| c.borrow_mut().termination = termination);
        let solution = problem.solve(&SolverOptions::new()).unwrap();
        assert_eq!(solution.primal_status(), PrimalStatus::Unverified);
        assert_eq!(solution.iterate_value(x).unwrap(), Some(1.0));
        assert_eq!(solution.value(x).unwrap(), None);
        assert!(solution.feasible_primal().is_none());
    }
    CONTROL.with(|c| c.borrow_mut().termination = sys::CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE);
    let solution = problem.solve(&SolverOptions::new()).unwrap();
    assert_eq!(solution.primal_status(), PrimalStatus::Feasible);
    assert_eq!(solution.value(x).unwrap(), Some(1.0));

    let mut mip = Model::new();
    let binary = mip.add_variable(Variable::binary()).unwrap();
    mip.minimize(3.0 * binary).unwrap();
    CONTROL.with(|c| c.borrow_mut().termination = sys::CUOPT_TERMINATION_STATUS_FEASIBLE_FOUND);
    let solution = mip
        .compile(&context)
        .unwrap()
        .solve(&SolverOptions::new())
        .unwrap();
    assert_eq!(solution.primal_status(), PrimalStatus::Feasible);
    assert_eq!(solution.value(binary).unwrap(), Some(1.0));
}

#[test]
fn callback_errors_preserve_their_kind_and_source() {
    use std::error::Error as _;
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut session = problem.session(&SolverOptions::new()).unwrap();
    session
        .on_log(|_| {
            Err(Error::Api {
                operation: "user operation",
                code: 42,
                message: None,
            }
            .into())
        })
        .unwrap();
    let error = session.solve().unwrap_err();
    assert!(error.source().unwrap().source().is_some());
    assert!(
        matches!(error, Error::Callback(CallbackError::User {kind: CallbackKind::Log, source})
        if matches!(source.downcast_ref::<Error>(), Some(Error::Api {code: 42, ..})))
    );

    session.clear_callbacks().unwrap();
    session
        .on_incumbent(|_| Err(Error::InvalidInput("observer failure".into()).into()))
        .unwrap();
    assert!(
        matches!(session.solve(), Err(Error::Callback(CallbackError::User {kind: CallbackKind::Incumbent, source}))
        if matches!(source.downcast_ref::<Error>(), Some(Error::InvalidInput(text)) if text == "observer failure"))
    );

    session.clear_callbacks().unwrap();
    session.solve().unwrap();
}

#[test]
fn candidate_storage_is_reused_and_requires_complete_values() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut session = problem.session(&SolverOptions::new()).unwrap();
    let pointer = Arc::new(AtomicUsize::new(0));
    let captured = pointer.clone();
    session
        .on_mip_candidate(move |candidate| {
            let pointer = candidate.values.as_ptr() as usize;
            let previous = captured.swap(pointer, Ordering::SeqCst);
            assert!(previous == 0 || previous == pointer);
            assert!(candidate.values.iter().all(|v| v.is_nan()));
            candidate.values.copy_from_slice(&[1.0, 2.0]);
            Ok(Some(3.0))
        })
        .unwrap();
    for _ in 0..4 {
        session.solve().unwrap();
    }
    session
        .on_mip_candidate(|candidate| {
            candidate.values[0] = 1.0;
            Ok(Some(1.0))
        })
        .unwrap();
    assert!(matches!(
        session.solve(),
        Err(Error::Callback(CallbackError::InvalidData {
            kind: CallbackKind::MipCandidate,
            ..
        }))
    ));
}

#[test]
fn nonoptimal_quadratic_results_never_call_unsized_vector_getters() {
    let context = context();
    let (mut model, x) = model();
    model.minimize(x * x).unwrap();
    let mut problem = model.compile(&context).unwrap();
    for termination in [
        sys::CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR,
        sys::CUOPT_TERMINATION_STATUS_TIME_LIMIT,
        sys::CUOPT_TERMINATION_STATUS_ITERATION_LIMIT,
        sys::CUOPT_TERMINATION_STATUS_INFEASIBLE,
        sys::CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE,
        12345,
    ] {
        CONTROL.with(|c| c.borrow_mut().termination = termination);
        let solution = problem.solve(&SolverOptions::new()).unwrap();
        assert_eq!(
            solution.primal_status(),
            if termination == sys::CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE {
                PrimalStatus::Feasible
            } else {
                PrimalStatus::Unavailable
            }
        );
        assert!(solution.primal_iterate().is_none());
        assert!(solution.dual().is_none());
        assert!(solution.reduced_costs().is_none());
    }

    CONTROL.with(|c| {
        let c = c.borrow();
        assert_eq!(
            (c.primal_reads, c.dual_reads, c.reduced_cost_reads),
            (0, 0, 0)
        );
    });
    CONTROL.with(|c| c.borrow_mut().termination = sys::CUOPT_TERMINATION_STATUS_OPTIMAL);
    assert!(
        problem
            .solve(&SolverOptions::new())
            .unwrap()
            .feasible_primal()
            .is_some()
    );
}

#[test]
fn application_callback_errors_retain_the_original_type() {
    let context = context();
    let mut problem = model().0.compile(&context).unwrap();
    let mut session = problem.session(&SolverOptions::new()).unwrap();
    session
        .on_log(|_| {
            Err(
                std::io::Error::new(std::io::ErrorKind::PermissionDenied, "application log sink")
                    .into(),
            )
        })
        .unwrap();
    let Error::Callback(CallbackError::User {
        kind: CallbackKind::Log,
        source,
    }) = session.solve().unwrap_err()
    else {
        panic!("missing application error")
    };
    assert_eq!(
        source.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::PermissionDenied
    );
}

#[test]
fn certified_primal_views_validate_handles_and_outlive_native_objects() {
    let context = context();
    let (model, x) = model();
    let mut problem = model.compile(&context).unwrap();
    let solution = problem.solve(&SolverOptions::new()).unwrap();

    drop(problem);
    drop(context);
    let primal = solution.feasible_primal().unwrap();
    assert_eq!(primal.status(), PrimalStatus::Optimal);
    assert_eq!(primal.value(x).unwrap(), 1.0);
    assert_eq!(primal.values(), solution.primal_iterate().unwrap());

    let mut foreign = Model::new();
    assert!(
        primal
            .value(foreign.add_variable(Variable::continuous()).unwrap())
            .is_err()
    );
}
