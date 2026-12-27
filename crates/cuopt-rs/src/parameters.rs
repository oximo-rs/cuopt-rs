//! Typed keys for common settings.
//! Named access on `SolverOptions` covers every native parameter.

use crate::{Method, PdlpPrecision, Presolve, sys};
use std::{ffi::CStr, marker::PhantomData};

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

pub(crate) mod private {
    use crate::{Result, error::invalid};
    use std::ffi::CString;

    /// A value in one of the three types that cuOpt accepts.
    #[derive(Clone, Debug)]
    pub enum Value {
        Integer(i32),
        Float(f64),
        String(CString),
    }

    #[derive(Clone, Copy)]
    pub enum Kind {
        Integer,
        Float,
        String,
    }

    /// Changes a Rust type into one of the types of cuOpt, and the opposite.
    pub trait Convert: Sized {
        const KIND: Kind;
        fn into_value(self) -> Result<Value>;
        fn from_value(value: &Value) -> Result<Self>;
    }

    impl Convert for i32 {
        const KIND: Kind = Kind::Integer;

        fn into_value(self) -> Result<Value> {
            Ok(Value::Integer(self))
        }

        fn from_value(value: &Value) -> Result<Self> {
            match value {
                Value::Integer(value) => Ok(*value),
                _ => Err(invalid("parameter is not configured as an integer")),
            }
        }
    }

    impl Convert for f64 {
        const KIND: Kind = Kind::Float;

        fn into_value(self) -> Result<Value> {
            if self.is_nan() {
                return Err(invalid("parameter value cannot be NaN"));
            }
            Ok(Value::Float(self))
        }

        fn from_value(value: &Value) -> Result<Self> {
            match value {
                Value::Float(value) => Ok(*value),
                _ => Err(invalid("parameter is not configured as a float")),
            }
        }
    }

    impl Convert for String {
        const KIND: Kind = Kind::String;

        fn into_value(self) -> Result<Value> {
            Ok(Value::String(CString::new(self)?))
        }

        fn from_value(value: &Value) -> Result<Self> {
            match value {
                Value::String(value) => Ok(value.to_string_lossy().into_owned()),
                _ => Err(invalid("parameter is not configured as a string")),
            }
        }
    }

    /// For the types that are integers in cuOpt.
    macro_rules! convert_as_integer {
        ($type:ty, $to_integer:expr, $from_integer:expr) => {
            impl Convert for $type {
                const KIND: Kind = Kind::Integer;

                fn into_value(self) -> Result<Value> {
                    $to_integer(self).into_value()
                }

                fn from_value(value: &Value) -> Result<Self> {
                    i32::from_value(value).and_then($from_integer)
                }
            }
        };
    }
    convert_as_integer!(bool, i32::from, |value| Ok(value != 0));
    convert_as_integer!(crate::Method, crate::Method::raw, crate::Method::from_raw);
    convert_as_integer!(
        crate::Presolve,
        crate::Presolve::raw,
        crate::Presolve::from_raw
    );
    convert_as_integer!(
        crate::PdlpPrecision,
        crate::PdlpPrecision::raw,
        crate::PdlpPrecision::from_raw
    );
}

/// Supported typed setting values. Implementations are sealed to preserve validation.
pub trait ParameterValue: private::Convert {}
impl<T: private::Convert> ParameterValue for T {}
