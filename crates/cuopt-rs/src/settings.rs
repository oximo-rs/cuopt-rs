//! Solver options and their validation and application to native settings.

use crate::{
    CallbackResult, CuOpt, Incumbent, Method, MipCandidate, Presolve, Problem, ProblemIntAttribute,
    Result, SnapshotOptions, Solution,
    backend::{Backend, Handle, Kind, check_reentry, read_text},
    callbacks::{self, State},
    data::finite,
    error::{check, check_with, count, invalid},
    native,
    parameters::{Parameter, ParameterValue},
};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    ffi::{CStr, CString, c_void},
    rc::Rc,
    sync::Mutex,
};

#[derive(Clone, Debug)]
enum Value {
    Integer(i32),
    Float(f64),
    String(CString),
}

/// CPU-only, cloneable solver configuration. Unset keys use native defaults.
/// Range/name validation by cuOpt occurs at `validate` or solve time.
#[derive(Clone, Debug, Default)]
pub struct SolverOptions {
    values: BTreeMap<Cow<'static, CStr>, Value>,
}
impl SolverOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set<T: ParameterValue>(&mut self, parameter: Parameter<T>, value: T) -> Result<()> {
        T::set(self, parameter.name(), value)
    }

    /// Return the explicitly configured value; `None` means use cuOpt's default.
    pub fn get<T: ParameterValue>(&self, parameter: Parameter<T>) -> Result<Option<T>> {
        T::get(self, parameter.name())
    }

    /// Query cuOpt's effective value, including native defaults and native parsing.
    /// Builds temporary native settings; `get` reads local configuration without FFI.
    pub fn effective<T: ParameterValue>(
        &self,
        context: &CuOpt,
        parameter: Parameter<T>,
    ) -> Result<T> {
        T::read(context, self, parameter.name())
    }

    pub fn effective_integer(&self, context: &CuOpt, name: &str) -> Result<i32> {
        NativeSettings::new(context.backend.clone(), self)?.integer(&CString::new(name)?)
    }

    pub fn effective_float(&self, context: &CuOpt, name: &str) -> Result<f64> {
        NativeSettings::new(context.backend.clone(), self)?.float(&CString::new(name)?)
    }

    pub fn effective_string(&self, context: &CuOpt, name: &str) -> Result<String> {
        NativeSettings::new(context.backend.clone(), self)?.string(&CString::new(name)?)
    }

    pub fn unset<T>(&mut self, parameter: Parameter<T>) {
        self.values.remove(parameter.name());
    }

    pub fn remove(&mut self, name: &str) -> Result<()> {
        self.values.remove(CString::new(name)?.as_c_str());
        Ok(())
    }

    pub fn set_integer(&mut self, name: &str, value: i32) -> Result<()> {
        self.set_integer_cstr(Cow::Owned(CString::new(name)?), value)
    }

    pub fn integer(&self, name: &str) -> Result<Option<i32>> {
        self.integer_cstr(&CString::new(name)?)
    }

    pub(crate) fn set_integer_cstr(&mut self, name: Cow<'static, CStr>, value: i32) -> Result<()> {
        self.insert(name, Value::Integer(value))
    }

    pub(crate) fn integer_cstr(&self, name: &CStr) -> Result<Option<i32>> {
        match self.values.get(name) {
            None => Ok(None),
            Some(Value::Integer(value)) => Ok(Some(*value)),
            _ => Err(invalid("parameter is not configured as an integer")),
        }
    }

    pub fn set_float(&mut self, name: &str, value: f64) -> Result<()> {
        self.set_float_cstr(Cow::Owned(CString::new(name)?), value)
    }

    pub fn float(&self, name: &str) -> Result<Option<f64>> {
        self.float_cstr(&CString::new(name)?)
    }

    pub(crate) fn set_float_cstr(&mut self, name: Cow<'static, CStr>, value: f64) -> Result<()> {
        if value.is_nan() {
            return Err(invalid("parameter value cannot be NaN"));
        }
        self.insert(name, Value::Float(value))
    }

    pub(crate) fn float_cstr(&self, name: &CStr) -> Result<Option<f64>> {
        match self.values.get(name) {
            None => Ok(None),
            Some(Value::Float(value)) => Ok(Some(*value)),
            _ => Err(invalid("parameter is not configured as a float")),
        }
    }

    pub fn set_string(&mut self, name: &str, value: &str) -> Result<()> {
        self.set_string_cstr(Cow::Owned(CString::new(name)?), value)
    }

    pub fn string(&self, name: &str) -> Result<Option<String>> {
        self.string_cstr(&CString::new(name)?)
    }

    pub(crate) fn set_string_cstr(&mut self, name: Cow<'static, CStr>, value: &str) -> Result<()> {
        self.insert(name, Value::String(CString::new(value)?))
    }

    pub(crate) fn string_cstr(&self, name: &CStr) -> Result<Option<String>> {
        match self.values.get(name) {
            None => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.to_string_lossy().into_owned())),
            _ => Err(invalid("parameter is not configured as a string")),
        }
    }

    fn insert(&mut self, name: Cow<'static, CStr>, value: Value) -> Result<()> {
        if name.to_bytes().is_empty() {
            return Err(invalid("parameter name cannot be empty"));
        }
        self.values.insert(name, value);
        Ok(())
    }

    pub fn validate(&self, context: &CuOpt) -> Result<()> {
        NativeSettings::new(context.backend.clone(), self).map(drop)
    }
}

/// A problem-bound synchronous solve session.
pub struct SolveSession<'p> {
    problem: &'p mut Problem,
    options: SolverOptions,
    callbacks: Option<Rc<Mutex<State>>>,
    primal: Option<Rc<Vec<f64>>>,
    dual: Option<Rc<Vec<f64>>>,
    mip_starts: Vec<Rc<Vec<f64>>>,
    variables: usize,
    constraints: usize,
    snapshot: SnapshotOptions,
    is_mip: bool,
    has_quadratic: bool,
    cached_settings: Option<NativeSettings>,
}
impl Problem {
    pub fn session(&mut self, options: &SolverOptions) -> Result<SolveSession<'_>> {
        let variables = self.num_variables()?;
        let constraints = self.num_constraints()?;
        let is_mip = self.is_mip()?;
        let has_quadratic = self.has_quadratic()?;

        Ok(SolveSession {
            problem: self,
            options: options.clone(),
            callbacks: None,
            primal: None,
            dual: None,
            mip_starts: Vec::new(),
            variables,
            constraints,
            snapshot: SnapshotOptions::default(),
            is_mip,
            has_quadratic,
            cached_settings: None,
        })
    }

    pub fn solve(&mut self, options: &SolverOptions) -> Result<Solution> {
        self.session(options)?.solve()
    }

    pub fn solve_with_snapshot(
        &mut self,
        options: &SolverOptions,
        snapshot: SnapshotOptions,
    ) -> Result<Solution> {
        let mut session = self.session(options)?;
        session.set_snapshot_options(snapshot);
        session.solve()
    }
}
impl SolveSession<'_> {
    pub fn snapshot_options(&self) -> SnapshotOptions {
        self.snapshot
    }

    pub fn set_snapshot_options(&mut self, snapshot: SnapshotOptions) {
        self.snapshot = snapshot;
    }

    pub fn options(&self) -> &SolverOptions {
        &self.options
    }

    pub fn options_mut(&mut self) -> &mut SolverOptions {
        self.cached_settings = None;
        &mut self.options
    }

    /// Supply a PDLP primal start in original variable order.
    /// Requires a continuous linear problem and effective `Method::Pdlp` at solve time.
    pub fn set_pdlp_primal_start(&mut self, values: Vec<f64>) -> Result<()> {
        self.require_pdlp_problem()?;
        validate_start(&values, self.variables)?;
        self.cached_settings = None;
        self.primal = Some(Rc::new(values));
        Ok(())
    }

    /// Supply a PDLP dual start in native row order.
    /// Requires a continuous linear problem and effective `Method::Pdlp` at solve time.
    /// Use `Problem::native_row` to map builder IDs.
    pub fn set_pdlp_dual_start(&mut self, values: Vec<f64>) -> Result<()> {
        self.require_pdlp_problem()?;
        validate_start(&values, self.constraints)?;
        self.cached_settings = None;
        self.dual = Some(Rc::new(values));
        Ok(())
    }

    /// Native MIP starts require presolve off. Options are never silently changed.
    pub fn add_mip_start(&mut self, values: Vec<f64>) -> Result<()> {
        if !self.is_mip {
            return Err(invalid("MIP starts require a mixed-integer problem"));
        }
        validate_start(&values, self.variables)?;
        self.cached_settings = None;
        self.mip_starts.push(Rc::new(values));

        Ok(())
    }

    fn require_pdlp_problem(&self) -> Result<()> {
        if self.is_mip || self.has_quadratic {
            return Err(invalid("PDLP starts require a continuous linear problem"));
        }
        Ok(())
    }

    pub fn clear_starts(&mut self) {
        self.cached_settings = None;
        self.primal = None;
        self.dual = None;
        self.mip_starts.clear();
    }

    pub fn clear_mip_starts(&mut self) {
        self.cached_settings = None;
        self.mip_starts.clear();
    }

    pub fn on_log(
        &mut self,
        callback: impl FnMut(&str) -> CallbackResult<()> + Send + 'static,
    ) -> Result<()> {
        check_reentry()?;
        self.cached_settings = None;
        let old = callbacks::lock(self.callbacks.get_or_insert_with(Rc::default))
            .log
            .replace(Box::new(callback));
        drop(old);
        Ok(())
    }

    pub fn on_incumbent(
        &mut self,
        callback: impl for<'a> FnMut(Incumbent<'a>) -> CallbackResult<()> + Send + 'static,
    ) -> Result<()> {
        check_reentry()?;
        self.cached_settings = None;
        let old = callbacks::lock(self.callbacks.get_or_insert_with(Rc::default))
            .incumbent
            .replace(Box::new(callback));
        drop(old);
        Ok(())
    }

    pub fn on_mip_candidate(
        &mut self,
        callback: impl for<'a> FnMut(MipCandidate<'a>) -> CallbackResult<Option<f64>> + Send + 'static,
    ) -> Result<()> {
        check_reentry()?;
        self.cached_settings = None;
        let old = callbacks::lock(self.callbacks.get_or_insert_with(Rc::default))
            .inject
            .replace(Box::new(callback));
        drop(old);
        Ok(())
    }

    pub fn clear_callbacks(&mut self) -> Result<()> {
        check_reentry()?;
        self.cached_settings = None;
        let old = self.callbacks.take();
        drop(old);
        Ok(())
    }

    /// Refuses PDLP for an LP that has no constraint coefficients.
    ///
    /// PDLP divides by the largest singular value of the matrix, which is 0. Then its values are
    /// NaN, and only a limit stops it. Presolve usually solves such an LP before PDLP starts, but
    /// cuOpt 26.10 can skip presolve or ignore its result.
    fn refuse_pdlp_without_coefficients(&self, settings: &NativeSettings) -> Result<()> {
        let method = crate::parameters::METHOD.name();
        // The default method of cuOpt is not PDLP.
        if self.options.values.contains_key(method)
            && !self.is_mip
            && !self.has_quadratic
            && settings.integer(method)? == Method::Pdlp.raw()
            && self
                .problem
                .integer_attribute(ProblemIntAttribute::NumNonzeros)?
                == 0
        {
            return Err(invalid(
                "PDLP needs at least one constraint coefficient: use a different method, for \
                 example `Method::DualSimplex`",
            ));
        }
        Ok(())
    }

    pub fn solve(&mut self) -> Result<Solution> {
        check_reentry()?;
        if self.callbacks.is_none()
            && self.primal.is_none()
            && self.dual.is_none()
            && self.mip_starts.is_empty()
        {
            let settings = match self.cached_settings.take() {
                Some(settings) => settings,
                None => {
                    let settings = NativeSettings::new(
                        self.problem.resource.handle.backend.clone(),
                        &self.options,
                    )?;
                    self.refuse_pdlp_without_coefficients(&settings)?;
                    settings
                }
            };
            let result = self.problem.solve_native(&settings, self.snapshot);

            // Rebuild after native errors.
            if result.is_ok() {
                self.cached_settings = Some(settings);
            }

            return result;
        }
        if let Some(callbacks) = &self.callbacks {
            let mut state = callbacks::lock(callbacks);
            state.variables = self.variables;
            state.failed = None;
            if state.inject.is_some() {
                state.candidate_values.resize(self.variables, f64::NAN);
            }
        }

        let mut settings =
            NativeSettings::new(self.problem.resource.handle.backend.clone(), &self.options)?;
        if (self.primal.is_some() || self.dual.is_some())
            && settings.integer(crate::parameters::METHOD.name())? != Method::Pdlp.raw()
        {
            return Err(invalid("PDLP starts require effective Method::Pdlp"));
        }
        self.refuse_pdlp_without_coefficients(&settings)?;

        if !self.mip_starts.is_empty()
            && settings.integer(crate::parameters::PRESOLVE.name())? != Presolve::Off.raw()
        {
            return Err(invalid("MIP starts require effective Presolve::Off"));
        }

        if let Some(callbacks) = &self.callbacks {
            settings.attach_callbacks(callbacks.clone())?;
        }

        let api = self.problem.resource.handle.backend.table;
        if let Some(values) = &self.primal {
            let set = api.cuOptSetInitialPrimalSolution;
            settings.add_start("cuOptSetInitialPrimalSolution", set, values.clone())?;
        }
        if let Some(values) = &self.dual
            && !values.is_empty()
        {
            let set = api.cuOptSetInitialDualSolution;
            settings.add_start("cuOptSetInitialDualSolution", set, values.clone())?;
        }
        for values in &self.mip_starts {
            settings.add_start("cuOptAddMIPStart", api.cuOptAddMIPStart, values.clone())?;
        }
        self.problem.solve_native(&settings, self.snapshot)
    }
}

fn validate_start(values: &[f64], expected: usize) -> Result<()> {
    finite(values)?;
    count(values.len())?;
    if values.len() != expected {
        return Err(invalid(
            "initial solution dimensions do not match this problem",
        ));
    }
    Ok(())
}

type SetStart = unsafe extern "C" fn(crate::sys::cuOptSolverSettings, *const f64, i32) -> i32;

pub(crate) struct NativeSettings {
    pub handle: Handle,
    callbacks: Option<Rc<Mutex<State>>>,
}
impl NativeSettings {
    pub(crate) fn new(backend: Rc<Backend>, options: &SolverOptions) -> Result<Self> {
        let mut pointer = std::ptr::null_mut();
        let code = native!(backend, cuOptCreateSolverSettings(&mut pointer));
        let handle = Handle::adopt(
            backend,
            pointer,
            Kind::Settings,
            "cuOptCreateSolverSettings",
            code,
        )?;
        let settings = Self {
            handle,
            callbacks: None,
        };
        for (name, value) in &options.values {
            let (operation, code) = match value {
                Value::Integer(value) => (
                    "cuOptSetIntegerParameter",
                    native!(
                        settings.handle.backend,
                        cuOptSetIntegerParameter(settings.handle.raw(), name.as_ptr(), *value)
                    ),
                ),
                Value::Float(value) => (
                    "cuOptSetFloatParameter",
                    native!(
                        settings.handle.backend,
                        cuOptSetFloatParameter(settings.handle.raw(), name.as_ptr(), *value)
                    ),
                ),
                Value::String(value) => (
                    "cuOptSetParameter",
                    native!(
                        settings.handle.backend,
                        cuOptSetParameter(settings.handle.raw(), name.as_ptr(), value.as_ptr())
                    ),
                ),
            };
            check_with(operation, code, || {
                format!(
                    "the parameter {name:?} is unknown, or the value {value:?} is not permitted"
                )
            })?;
        }

        Ok(settings)
    }

    pub(crate) fn attach_callbacks(&mut self, callbacks: Rc<Mutex<State>>) -> Result<()> {
        let (log, incumbent, inject) = {
            let s = callbacks::lock(&callbacks);
            (s.log.is_some(), s.incumbent.is_some(), s.inject.is_some())
        };
        if !(log || incumbent || inject) {
            return Ok(());
        }
        let data = (&*callbacks as *const Mutex<State>)
            .cast_mut()
            .cast::<c_void>();
        self.handle.retain(callbacks.clone());
        self.callbacks = Some(callbacks);
        if log {
            check(
                "cuOptSetLogCallback",
                native!(
                    self.handle.backend,
                    cuOptSetLogCallback(self.handle.raw(), Some(callbacks::log), data)
                ),
            )?;
        }
        if incumbent {
            check(
                "cuOptSetMIPGetSolutionCallback",
                native!(
                    self.handle.backend,
                    cuOptSetMIPGetSolutionCallback(
                        self.handle.raw(),
                        Some(callbacks::incumbent),
                        data
                    )
                ),
            )?;
        }
        if inject {
            check(
                "cuOptSetMIPSetSolutionCallback",
                native!(
                    self.handle.backend,
                    cuOptSetMIPSetSolutionCallback(
                        self.handle.raw(),
                        Some(callbacks::inject),
                        data
                    )
                ),
            )?;
        }
        Ok(())
    }

    fn add_start(
        &mut self,
        operation: &'static str,
        set: SetStart,
        values: Rc<Vec<f64>>,
    ) -> Result<()> {
        let pointer = values.as_ptr();
        let n = count(values.len())?;

        // One native handle is used for one synchronous solve.
        self.handle.retain(values);
        // SAFETY: the settings are live, and their handle keeps the values.
        let code = unsafe { set(self.handle.raw(), pointer, n) };
        // The session already examined the length and the values.
        check_with(operation, code, || {
            "a starting point needs a GPU in this computer".into()
        })
    }

    pub(crate) fn integer(&self, name: &CStr) -> Result<i32> {
        let mut value = 0;
        check(
            "cuOptGetIntegerParameter",
            native!(
                self.handle.backend,
                cuOptGetIntegerParameter(self.handle.raw(), name.as_ptr(), &mut value)
            ),
        )?;
        Ok(value)
    }

    pub(crate) fn float(&self, name: &CStr) -> Result<f64> {
        let mut value = 0.0;
        check(
            "cuOptGetFloatParameter",
            native!(
                self.handle.backend,
                cuOptGetFloatParameter(self.handle.raw(), name.as_ptr(), &mut value)
            ),
        )?;
        Ok(value)
    }

    pub(crate) fn string(&self, name: &CStr) -> Result<String> {
        read_text("cuOptGetParameter", |buffer, capacity| {
            Ok(native!(
                self.handle.backend,
                cuOptGetParameter(self.handle.raw(), name.as_ptr(), capacity, buffer)
            ))
        })
    }

    pub fn callback_result(&self) -> Result<()> {
        if let Some(callbacks) = &self.callbacks
            && let Some(error) = callbacks::lock(callbacks).failed.take()
        {
            return Err(crate::Error::Callback(error));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_free_sessions_allocate_no_callback_state() {
        let context = crate::tests::native_mock::context();
        let mut model = crate::Model::new();
        model.add_variable(crate::Variable::continuous()).unwrap();
        let mut problem = model.compile(&context).unwrap();
        let mut session = problem.session(&SolverOptions::new()).unwrap();
        session.solve().unwrap();
        assert!(session.callbacks.is_none());

        session.on_log(|_| Ok(())).unwrap();
        let state = Rc::downgrade(session.callbacks.as_ref().unwrap());
        session.solve().unwrap();
        session.clear_callbacks().unwrap();
        assert!(session.callbacks.is_none());
        assert!(state.upgrade().is_none());
        session.solve().unwrap();
    }
    #[test]
    fn replacing_and_clearing_starts_release_old_allocations() {
        let context = crate::tests::native_mock::context();
        let mut model = crate::Model::new();
        let x = model
            .add_variables([crate::Variable::continuous(); 2])
            .unwrap()[0];
        model.add_constraint(x.geq(1.0)).unwrap();
        let mut problem = model.compile(&context).unwrap();
        let mut options = SolverOptions::new();
        options
            .set(crate::parameters::METHOD, Method::Pdlp)
            .unwrap();
        let mut session = problem.session(&options).unwrap();
        session.set_pdlp_primal_start(vec![1.0, 2.0]).unwrap();
        let old = Rc::downgrade(session.primal.as_ref().unwrap());
        session.set_pdlp_primal_start(vec![1.0, 2.0]).unwrap();
        assert!(old.upgrade().is_none());
        assert!(session.add_mip_start(vec![1.0, 2.0]).is_err());

        let current = Rc::downgrade(session.primal.as_ref().unwrap());
        session.solve().unwrap();
        assert_eq!(current.strong_count(), 1);

        session.clear_starts();
        assert!(current.upgrade().is_none());

        let mut mip = crate::Model::new();
        mip.add_variables([crate::Variable::binary(); 2]).unwrap();
        let mut problem = mip.compile(&context).unwrap();
        let mut session = problem.session(&SolverOptions::new()).unwrap();
        session.add_mip_start(vec![1.0, 2.0]).unwrap();
        let start = Rc::downgrade(&session.mip_starts[0]);
        session.clear_mip_starts();
        assert!(start.upgrade().is_none());
        assert!(session.set_pdlp_primal_start(vec![1.0, 2.0]).is_err());
    }
}
