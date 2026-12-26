//! Shared optimization types and conversions to native ABI values.

use crate::{Result, error::invalid, sys};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ObjectiveSense {
    #[default]
    Minimize,
    Maximize,
}
impl ObjectiveSense {
    pub(crate) fn raw(self) -> i32 {
        match self {
            Self::Minimize => sys::CUOPT_MINIMIZE,
            Self::Maximize => sys::CUOPT_MAXIMIZE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstraintSense {
    LessEqual,
    GreaterEqual,
    Equal,
}
impl ConstraintSense {
    pub(crate) fn raw(self) -> std::ffi::c_char {
        match self {
            Self::LessEqual => sys::CUOPT_LESS_THAN,
            Self::GreaterEqual => sys::CUOPT_GREATER_THAN,
            Self::Equal => sys::CUOPT_EQUAL,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VariableType {
    #[default]
    Continuous,
    Integer,
    Binary,
    SemiContinuous,
}
impl VariableType {
    pub(crate) fn raw(self) -> std::ffi::c_char {
        match self {
            Self::Continuous => sys::CUOPT_CONTINUOUS,
            Self::Integer | Self::Binary => sys::CUOPT_INTEGER,
            Self::SemiContinuous => sys::CUOPT_SEMI_CONTINUOUS,
        }
    }

    pub(crate) fn from_raw(value: std::ffi::c_char) -> Result<Self> {
        match value {
            sys::CUOPT_CONTINUOUS => Ok(Self::Continuous),
            sys::CUOPT_INTEGER => Ok(Self::Integer),
            sys::CUOPT_SEMI_CONTINUOUS => Ok(Self::SemiContinuous),
            _ => Err(invalid("unknown native variable type")),
        }
    }
}

/// Inclusive variable or row bounds; use infinities for an absent bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    pub lower: f64,
    pub upper: f64,
}
impl Bounds {
    pub const NONNEGATIVE: Self = Self {
        lower: 0.0,
        upper: f64::INFINITY,
    };

    pub const FREE: Self = Self {
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
    };

    pub const BINARY: Self = Self {
        lower: 0.0,
        upper: 1.0,
    };

    pub const fn new(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }

    pub(crate) fn validate(self) -> Result<()> {
        if self.lower.is_nan()
            || self.upper.is_nan()
            || self.lower > self.upper
            || self.lower == f64::INFINITY
            || self.upper == f64::NEG_INFINITY
        {
            Err(invalid(
                "bounds must be ordered, non-NaN, with a finite feasible interval",
            ))
        } else {
            Ok(())
        }
    }
}
impl Default for Bounds {
    fn default() -> Self {
        Self::NONNEGATIVE
    }
}

macro_rules! int_enum {
    ($name:ident { $($variant:ident = $constant:ident),* $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($variant),* }
        impl $name {
            pub fn raw(self) -> i32 { match self { $(Self::$variant => sys::$constant),* } }
            pub fn from_raw(value: i32) -> Result<Self> {
                match value { $(sys::$constant => Ok(Self::$variant),)* _ => Err(invalid(concat!("unknown ", stringify!($name)))) }
            }
        }
    };
}
int_enum!(Method { Concurrent = CUOPT_METHOD_CONCURRENT, Pdlp = CUOPT_METHOD_PDLP,
    DualSimplex = CUOPT_METHOD_DUAL_SIMPLEX, Barrier = CUOPT_METHOD_BARRIER,
    PrimalSimplex = CUOPT_METHOD_PRIMAL_SIMPLEX, Unset = CUOPT_METHOD_UNSET });
int_enum!(Presolve { Automatic = CUOPT_PRESOLVE_DEFAULT, Off = CUOPT_PRESOLVE_OFF,
    Papilo = CUOPT_PRESOLVE_PAPILO, Pslp = CUOPT_PRESOLVE_PSLP });
int_enum!(PdlpPrecision { Default = CUOPT_PDLP_DEFAULT_PRECISION, Single = CUOPT_PDLP_SINGLE_PRECISION,
    Double = CUOPT_PDLP_DOUBLE_PRECISION, Mixed = CUOPT_PDLP_MIXED_PRECISION });

/// Solver termination status, independent of C API success/failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TerminationStatus {
    NoTermination,
    Optimal,
    Infeasible,
    Unbounded,
    IterationLimit,
    TimeLimit,
    NumericalError,
    PrimalFeasible,
    FeasibleFound,
    ConcurrentLimit,
    WorkLimit,
    UnboundedOrInfeasible,
    Unknown(i32),
}
impl From<i32> for TerminationStatus {
    fn from(value: i32) -> Self {
        match value {
            sys::CUOPT_TERMINATION_STATUS_NO_TERMINATION => Self::NoTermination,
            sys::CUOPT_TERMINATION_STATUS_OPTIMAL => Self::Optimal,
            sys::CUOPT_TERMINATION_STATUS_INFEASIBLE => Self::Infeasible,
            sys::CUOPT_TERMINATION_STATUS_UNBOUNDED => Self::Unbounded,
            sys::CUOPT_TERMINATION_STATUS_ITERATION_LIMIT => Self::IterationLimit,
            sys::CUOPT_TERMINATION_STATUS_TIME_LIMIT => Self::TimeLimit,
            sys::CUOPT_TERMINATION_STATUS_NUMERICAL_ERROR => Self::NumericalError,
            sys::CUOPT_TERMINATION_STATUS_PRIMAL_FEASIBLE => Self::PrimalFeasible,
            sys::CUOPT_TERMINATION_STATUS_FEASIBLE_FOUND => Self::FeasibleFound,
            sys::CUOPT_TERMINATION_STATUS_CONCURRENT_LIMIT => Self::ConcurrentLimit,
            sys::CUOPT_TERMINATION_STATUS_WORK_LIMIT => Self::WorkLimit,
            sys::CUOPT_TERMINATION_STATUS_UNBOUNDED_OR_INFEASIBLE => Self::UnboundedOrInfeasible,
            other => Self::Unknown(other),
        }
    }
}

int_enum!(ProblemIntAttribute {
    NumVariables = CUOPT_ATTR_NUM_VARIABLES, NumConstraints = CUOPT_ATTR_NUM_CONSTRAINTS,
    NumNonzeros = CUOPT_ATTR_NUM_NONZEROS, NumIntegers = CUOPT_ATTR_NUM_INTEGERS,
    ObjectiveSense = CUOPT_ATTR_OBJECTIVE_SENSE, Category = CUOPT_ATTR_PROBLEM_CATEGORY,
    IsMip = CUOPT_ATTR_IS_MIP, HasQuadraticObjective = CUOPT_ATTR_HAS_QUADRATIC_OBJECTIVE,
    HasQuadraticConstraints = CUOPT_ATTR_HAS_QUADRATIC_CONSTRAINTS,
    NumLinearConstraints = CUOPT_ATTR_NUM_LINEAR_CONSTRAINTS, NumQuadraticConstraints = CUOPT_ATTR_NUM_QUADRATIC_CONSTRAINTS,
});
int_enum!(ProblemFloatAttribute { ObjectiveOffset = CUOPT_ATTR_OBJECTIVE_OFFSET, ObjectiveScalingFactor = CUOPT_ATTR_OBJECTIVE_SCALING_FACTOR });
int_enum!(ProblemFloatArray {
    ObjectiveCoefficients = CUOPT_ARRAY_ATTR_OBJECTIVE_COEFFICIENTS,
    VariableLowerBounds = CUOPT_ARRAY_ATTR_VARIABLE_LOWER_BOUNDS, VariableUpperBounds = CUOPT_ARRAY_ATTR_VARIABLE_UPPER_BOUNDS,
    ConstraintLowerBounds = CUOPT_ARRAY_ATTR_CONSTRAINT_LOWER_BOUNDS, ConstraintUpperBounds = CUOPT_ARRAY_ATTR_CONSTRAINT_UPPER_BOUNDS,
    ConstraintRhs = CUOPT_ARRAY_ATTR_CONSTRAINT_RHS,
});
int_enum!(ProblemCharArray { ConstraintSense = CUOPT_ARRAY_ATTR_CONSTRAINT_SENSE, VariableTypes = CUOPT_ARRAY_ATTR_VARIABLE_TYPES });
int_enum!(ProblemNames { Variables = CUOPT_STRING_ARRAY_VARIABLE_NAMES, Rows = CUOPT_STRING_ARRAY_ROW_NAMES });
int_enum!(SolutionIntAttribute { LpIterations = CUOPT_SOLUTION_ATTR_LP_NUM_ITERATIONS,
    LpSolvedBy = CUOPT_SOLUTION_ATTR_LP_SOLVED_BY, MipNodes = CUOPT_SOLUTION_ATTR_MIP_NUM_NODES,
    MipSimplexIterations = CUOPT_SOLUTION_ATTR_MIP_NUM_SIMPLEX_ITERATIONS });
int_enum!(SolutionFloatAttribute {
    LpPrimalResidual = CUOPT_SOLUTION_ATTR_LP_PRIMAL_RESIDUAL, LpDualResidual = CUOPT_SOLUTION_ATTR_LP_DUAL_RESIDUAL,
    LpGap = CUOPT_SOLUTION_ATTR_LP_GAP, MipPresolveTime = CUOPT_SOLUTION_ATTR_MIP_PRESOLVE_TIME,
    MipMaxConstraintViolation = CUOPT_SOLUTION_ATTR_MIP_MAX_CONSTRAINT_VIOLATION,
    MipMaxIntegerViolation = CUOPT_SOLUTION_ATTR_MIP_MAX_INT_VIOLATION,
    MipMaxBoundViolation = CUOPT_SOLUTION_ATTR_MIP_MAX_VARIABLE_BOUND_VIOLATION,
});
