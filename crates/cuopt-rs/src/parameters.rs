//! Typed keys for common settings.
//! Named access on `SolverOptions` covers every native parameter.

use crate::{Method, PdlpPrecision, Presolve, sys};
use std::{borrow::Cow, ffi::CStr, marker::PhantomData};

#[derive(Debug)]
pub struct Parameter<T> {
    pub(crate) name: &'static CStr,
    _value: PhantomData<fn() -> T>,
}
impl<T> Copy for Parameter<T> {}
impl<T> Clone for Parameter<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Parameter<T> {
    /// Define a typed key for any native parameter. cuOpt validates its name,
    /// type, and range when settings are validated or used by a solve.
    pub const fn new(name: &'static CStr) -> Self {
        Self {
            name,
            _value: PhantomData,
        }
    }
    pub fn name(&self) -> &'static CStr {
        self.name
    }
}

pub const TIME_LIMIT: Parameter<f64> = Parameter::new(sys::CUOPT_TIME_LIMIT);
pub const ITERATION_LIMIT: Parameter<i32> = Parameter::new(sys::CUOPT_ITERATION_LIMIT);
pub const WORK_LIMIT: Parameter<f64> = Parameter::new(sys::CUOPT_WORK_LIMIT);
pub const NODE_LIMIT: Parameter<i32> = Parameter::new(sys::CUOPT_NODE_LIMIT);
pub const METHOD: Parameter<Method> = Parameter::new(sys::CUOPT_METHOD);
pub const PRESOLVE: Parameter<Presolve> = Parameter::new(sys::CUOPT_PRESOLVE);
pub const PDLP_PRECISION: Parameter<PdlpPrecision> = Parameter::new(sys::CUOPT_PDLP_PRECISION);
pub const LOG_TO_CONSOLE: Parameter<bool> = Parameter::new(sys::CUOPT_LOG_TO_CONSOLE);
pub const LOG_FILE: Parameter<String> = Parameter::new(sys::CUOPT_LOG_FILE);
pub const NUM_CPU_THREADS: Parameter<i32> = Parameter::new(sys::CUOPT_NUM_CPU_THREADS);
pub const NUM_GPUS: Parameter<i32> = Parameter::new(sys::CUOPT_NUM_GPUS);
pub const RANDOM_SEED: Parameter<i32> = Parameter::new(sys::CUOPT_RANDOM_SEED);
pub const MIP_RELATIVE_GAP: Parameter<f64> = Parameter::new(sys::CUOPT_MIP_RELATIVE_GAP);
pub const MIP_ABSOLUTE_GAP: Parameter<f64> = Parameter::new(sys::CUOPT_MIP_ABSOLUTE_GAP);
pub const MIP_HEURISTICS_ONLY: Parameter<bool> = Parameter::new(sys::CUOPT_MIP_HEURISTICS_ONLY);
pub const ABSOLUTE_PRIMAL_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_ABSOLUTE_PRIMAL_TOLERANCE);
pub const ABSOLUTE_DUAL_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_ABSOLUTE_DUAL_TOLERANCE);

pub const RELATIVE_PRIMAL_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_RELATIVE_PRIMAL_TOLERANCE);
pub const RELATIVE_DUAL_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_RELATIVE_DUAL_TOLERANCE);
pub const ABSOLUTE_GAP_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_ABSOLUTE_GAP_TOLERANCE);
pub const RELATIVE_GAP_TOLERANCE: Parameter<f64> =
    Parameter::new(sys::CUOPT_RELATIVE_GAP_TOLERANCE);
pub const DUAL_POSTSOLVE: Parameter<bool> = Parameter::new(sys::CUOPT_DUAL_POSTSOLVE);
pub const SEQUENCE_SOLVE: Parameter<bool> = Parameter::new(sys::CUOPT_SEQUENCE_SOLVE);

mod private {
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for f64 {}
    impl Sealed for bool {}
    impl Sealed for String {}
    impl Sealed for crate::Method {}
    impl Sealed for crate::Presolve {}
    impl Sealed for crate::PdlpPrecision {}
}

/// Supported typed setting values. Implementations are sealed to preserve validation.
pub trait ParameterValue: private::Sealed + Sized {
    #[doc(hidden)]
    fn set(
        settings: &mut crate::SolverOptions,
        name: &'static CStr,
        value: Self,
    ) -> crate::Result<()>;
    #[doc(hidden)]
    fn get(settings: &crate::SolverOptions, name: &CStr) -> crate::Result<Option<Self>>;
    #[doc(hidden)]
    fn read(
        context: &crate::CuOpt,
        options: &crate::SolverOptions,
        name: &CStr,
    ) -> crate::Result<Self>;
}
impl ParameterValue for i32 {
    fn set(s: &mut crate::SolverOptions, n: &'static CStr, v: Self) -> crate::Result<()> {
        s.set_integer_cstr(Cow::Borrowed(n), v)
    }

    fn get(s: &crate::SolverOptions, n: &CStr) -> crate::Result<Option<Self>> {
        s.integer_cstr(n)
    }

    fn read(
        context: &crate::CuOpt,
        options: &crate::SolverOptions,
        name: &CStr,
    ) -> crate::Result<Self> {
        crate::settings::NativeSettings::new(context.backend.clone(), options)?.integer(name)
    }
}
impl ParameterValue for f64 {
    fn set(s: &mut crate::SolverOptions, n: &'static CStr, v: Self) -> crate::Result<()> {
        s.set_float_cstr(Cow::Borrowed(n), v)
    }

    fn get(s: &crate::SolverOptions, n: &CStr) -> crate::Result<Option<Self>> {
        s.float_cstr(n)
    }

    fn read(
        context: &crate::CuOpt,
        options: &crate::SolverOptions,
        name: &CStr,
    ) -> crate::Result<Self> {
        crate::settings::NativeSettings::new(context.backend.clone(), options)?.float(name)
    }
}

impl ParameterValue for bool {
    fn set(s: &mut crate::SolverOptions, n: &'static CStr, v: Self) -> crate::Result<()> {
        s.set_integer_cstr(Cow::Borrowed(n), i32::from(v))
    }

    fn get(s: &crate::SolverOptions, n: &CStr) -> crate::Result<Option<Self>> {
        Ok(s.integer_cstr(n)?.map(|value| value != 0))
    }

    fn read(
        context: &crate::CuOpt,
        options: &crate::SolverOptions,
        name: &CStr,
    ) -> crate::Result<Self> {
        Ok(
            crate::settings::NativeSettings::new(context.backend.clone(), options)?
                .integer(name)?
                != 0,
        )
    }
}
impl ParameterValue for String {
    fn set(s: &mut crate::SolverOptions, n: &'static CStr, v: Self) -> crate::Result<()> {
        s.set_string_cstr(Cow::Borrowed(n), &v)
    }

    fn get(s: &crate::SolverOptions, n: &CStr) -> crate::Result<Option<Self>> {
        s.string_cstr(n)
    }

    fn read(
        context: &crate::CuOpt,
        options: &crate::SolverOptions,
        name: &CStr,
    ) -> crate::Result<Self> {
        crate::settings::NativeSettings::new(context.backend.clone(), options)?.string(name)
    }
}
macro_rules! enum_value {
    ($t:ty) => {
        impl ParameterValue for $t {
            fn set(s: &mut crate::SolverOptions, n: &'static CStr, v: Self) -> crate::Result<()> {
                s.set_integer_cstr(Cow::Borrowed(n), v.raw())
            }
            fn get(s: &crate::SolverOptions, n: &CStr) -> crate::Result<Option<Self>> {
                s.integer_cstr(n)?.map(Self::from_raw).transpose()
            }
            fn read(
                context: &crate::CuOpt,
                options: &crate::SolverOptions,
                name: &CStr,
            ) -> crate::Result<Self> {
                Self::from_raw(
                    crate::settings::NativeSettings::new(context.backend.clone(), options)?
                        .integer(name)?,
                )
            }
        }
    };
}
enum_value!(Method);
enum_value!(Presolve);
enum_value!(PdlpPrecision);
