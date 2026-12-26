//! Native and detached solution data with typed attribute access.

use crate::{
    CompilationMap, ConstraintId, Error, Method, Result, SolutionFloatAttribute,
    SolutionIntAttribute, TerminationStatus, VariableId,
    backend::Handle,
    error::{check, invalid},
    native, sys,
};
use std::sync::Arc;

// A temporary native owner used only while producing a snapshot.
pub(crate) struct NativeSolution {
    pub(crate) handle: Handle,
    pub(crate) variables: usize,
    pub(crate) constraints: usize,
    pub(crate) is_mip: bool,
    pub(crate) has_quadratic: bool,
}
impl NativeSolution {
    pub fn termination_status(&self) -> Result<TerminationStatus> {
        let mut value = 0;
        check(
            "cuOptGetTerminationStatus",
            native!(
                self.handle.backend,
                cuOptGetTerminationStatus(self.handle.raw(), &mut value)
            ),
        )?;
        Ok(value.into())
    }

    pub fn error_status(&self) -> Result<i32> {
        let mut value = 0;
        check(
            "cuOptGetErrorStatus",
            native!(
                self.handle.backend,
                cuOptGetErrorStatus(self.handle.raw(), &mut value)
            ),
        )?;
        Ok(value)
    }

    pub fn error_message(&self) -> Result<String> {
        for capacity in [256, 1024, 4096, 16384, 65536, 262144, 1048576] {
            let mut bytes = vec![0x7f; capacity];
            check(
                "cuOptGetErrorString",
                native!(
                    self.handle.backend,
                    cuOptGetErrorString(
                        self.handle.raw(),
                        bytes.as_mut_ptr().cast(),
                        capacity as i32
                    )
                ),
            )?;
            if let Some(end) = bytes.iter().position(|&byte| byte == 0)
                && end < capacity - 1
            {
                return Ok(String::from_utf8_lossy(&bytes[..end]).into_owned());
            }
        }
        Err(invalid("error message exceeds the 1 MiB buffer limit"))
    }

    fn vector(
        &self,
        operation: &'static str,
        n: usize,
        getter: unsafe extern "C" fn(sys::cuOptSolution, *mut f64) -> i32,
    ) -> Result<Option<Vec<f64>>> {
        self.handle.backend.api()?;
        let mut values = vec![0.0; n];

        // SAFETY: this live solution owns n original-model entries for this getter.
        let code = unsafe { getter(self.handle.raw(), values.as_mut_ptr()) };
        if code == sys::CUOPT_INVALID_ARGUMENT {
            return Ok(None);
        }

        check(operation, code)?;
        Ok(Some(values))
    }

    pub fn primal(&self) -> Result<Option<Vec<f64>>> {
        self.vector(
            "cuOptGetPrimalSolution",
            self.variables,
            self.handle.backend.table.cuOptGetPrimalSolution,
        )
    }

    pub fn dual(&self) -> Result<Option<Vec<f64>>> {
        if self.is_mip {
            return Ok(None);
        }
        self.vector(
            "cuOptGetDualSolution",
            self.constraints,
            self.handle.backend.table.cuOptGetDualSolution,
        )
    }

    pub fn reduced_costs(&self) -> Result<Option<Vec<f64>>> {
        if self.is_mip {
            return Ok(None);
        }
        self.vector(
            "cuOptGetReducedCosts",
            self.variables,
            self.handle.backend.table.cuOptGetReducedCosts,
        )
    }

    fn scalar(
        &self,
        operation: &'static str,
        getter: unsafe extern "C" fn(sys::cuOptSolution, *mut f64) -> i32,
    ) -> Result<Option<f64>> {
        self.handle.backend.api()?;
        let mut value = 0.0;

        // SAFETY: getter writes a single f64 to an initialized output and uses a live handle.
        let code = unsafe { getter(self.handle.raw(), &mut value) };
        if code == sys::CUOPT_INVALID_ARGUMENT {
            return Ok(None);
        }

        check(operation, code)?;
        Ok((!value.is_nan()).then_some(value))
    }

    pub fn objective_value(&self) -> Result<Option<f64>> {
        self.scalar(
            "cuOptGetObjectiveValue",
            self.handle.backend.table.cuOptGetObjectiveValue,
        )
    }

    pub fn dual_objective_value(&self) -> Result<Option<f64>> {
        if self.is_mip {
            return Ok(None);
        }
        self.scalar(
            "cuOptGetDualObjectiveValue",
            self.handle.backend.table.cuOptGetDualObjectiveValue,
        )
    }

    pub fn solve_time(&self) -> Result<Option<f64>> {
        self.scalar(
            "cuOptGetSolveTime",
            self.handle.backend.table.cuOptGetSolveTime,
        )
    }

    pub fn mip_gap(&self) -> Result<Option<f64>> {
        if !self.is_mip {
            return Ok(None);
        }
        self.scalar("cuOptGetMIPGap", self.handle.backend.table.cuOptGetMIPGap)
    }

    pub fn solution_bound(&self) -> Result<Option<f64>> {
        self.scalar(
            "cuOptGetSolutionBound",
            self.handle.backend.table.cuOptGetSolutionBound,
        )
    }

    pub fn integer_attribute(&self, attribute: SolutionIntAttribute) -> Result<Option<i32>> {
        let mut value = 0;
        let code = native!(
            self.handle.backend,
            cuOptGetSolutionIntAttribute(self.handle.raw(), attribute.raw(), &mut value)
        );
        if code == sys::CUOPT_INVALID_ARGUMENT {
            return Ok(None);
        }
        check("cuOptGetSolutionIntAttribute", code)?;
        Ok(Some(value))
    }

    pub fn float_attribute(&self, attribute: SolutionFloatAttribute) -> Result<Option<f64>> {
        let mut value = 0.0;
        let code = native!(
            self.handle.backend,
            cuOptGetSolutionFloatAttribute(self.handle.raw(), attribute.raw(), &mut value)
        );
        if code == sys::CUOPT_INVALID_ARGUMENT {
            return Ok(None);
        }

        check("cuOptGetSolutionFloatAttribute", code)?;
        Ok((!value.is_nan()).then_some(value))
    }
}

/// Solver statistics.
#[derive(Clone, Debug, Default)]
pub struct LpStatistics {
    pub iterations: Option<i32>,
    pub solved_by: Option<Method>,
    pub primal_residual: Option<f64>,
    pub dual_residual: Option<f64>,
    pub gap: Option<f64>,
}
#[derive(Clone, Debug, Default)]
pub struct MipStatistics {
    pub nodes: Option<i32>,
    pub simplex_iterations: Option<i32>,
    pub presolve_time: Option<f64>,
    pub max_constraint_violation: Option<f64>,
    pub max_integer_violation: Option<f64>,
    pub max_bound_violation: Option<f64>,
}

/// Arrays and statistics requested by a solve.
///
/// Available scalar results are captured for every policy.
/// The default is `PRIMAL`; use `ALL` for duals, reduced costs, and statistics.
///
/// cuOpt 26.10's unsized getters are unsafe for non-optimal quadratic results.
///
/// cuOpt 26.10 gives incorrect duals and reduced costs if it presolves a maximization LP
/// ([NVIDIA/cuopt#2146](https://github.com/NVIDIA/cuopt/issues/2146)). If you request one of them,
/// this crate gives cuOpt a copy of the problem that minimizes the opposite objective. The results
/// have the signs of the maximization, but the objective in the cuOpt log has the opposite sign.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotOptions {
    pub primal: bool,
    pub dual: bool,
    pub reduced_costs: bool,
    pub statistics: bool,
}
impl SnapshotOptions {
    pub const ALL: Self = Self {
        primal: true,
        dual: true,
        reduced_costs: true,
        statistics: true,
    };

    pub const PRIMAL: Self = Self {
        primal: true,
        dual: false,
        reduced_costs: false,
        statistics: false,
    };

    pub const SCALARS: Self = Self {
        primal: false,
        dual: false,
        reduced_costs: false,
        statistics: false,
    };
}
impl Default for SnapshotOptions {
    fn default() -> Self {
        Self::PRIMAL
    }
}

/// Native primal certification.
/// `Unavailable` means no certified solution or unverified iterate is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimalStatus {
    Unavailable,
    Unverified,
    Feasible,
    Optimal,
}

/// A borrowed primal vector already certified feasible.
///
/// Matrix-based solutions expose native indices through `values`.
#[derive(Clone, Copy, Debug)]
pub struct PrimalView<'a> {
    values: &'a [f64],
    mapping: Option<&'a CompilationMap>,
    status: PrimalStatus,
}
impl<'a> PrimalView<'a> {
    pub fn values(self) -> &'a [f64] {
        self.values
    }

    pub fn status(self) -> PrimalStatus {
        self.status
    }

    pub fn value(self, variable: VariableId) -> Result<f64> {
        let index = self
            .mapping
            .ok_or_else(|| invalid("this solution has no builder variable mapping"))?
            .variable_index(variable)?;

        Ok(self.values[index])
    }
}
impl AsRef<[f64]> for PrimalView<'_> {
    fn as_ref(&self) -> &[f64] {
        self.values
    }
}

/// A certified feasible solution with a finite objective.
#[derive(Clone, Copy, Debug)]
pub struct FeasibleSolution<'a> {
    solution: &'a Solution,
    objective: f64,
}
impl<'a> FeasibleSolution<'a> {
    pub fn status(self) -> PrimalStatus {
        self.solution.primal_status
    }

    pub fn objective_value(self) -> f64 {
        self.objective
    }

    pub fn mip_gap(self) -> Option<f64> {
        self.solution.mip_gap
    }

    pub fn primal(self) -> Option<PrimalView<'a>> {
        self.solution.feasible_primal()
    }

    pub fn values(self) -> Option<&'a [f64]> {
        self.primal().map(|p| p.values())
    }

    /// Validate a builder handle even when the vector was not retained.
    pub fn value(self, variable: VariableId) -> Result<Option<f64>> {
        self.solution.value(variable)
    }
}

/// An owned immutable result snapshot with no native handles or thread affinity.
#[derive(Clone, Debug)]
pub struct Solution {
    status: TerminationStatus,
    primal_status: PrimalStatus,
    primal: Option<Vec<f64>>,
    dual: Option<Vec<f64>>,
    reduced_costs: Option<Vec<f64>>,
    objective: Option<f64>,
    dual_objective: Option<f64>,
    solve_time: Option<f64>,
    mip_gap: Option<f64>,
    bound: Option<f64>,
    integers: [Option<i32>; 4],
    floats: [Option<f64>; 7],
    lp: Option<LpStatistics>,
    mip: Option<MipStatistics>,
    mapping: Option<Arc<CompilationMap>>,
    is_mip: bool,
    requested: SnapshotOptions,
}
impl NativeSolution {
    pub fn snapshot(
        self,
        mapping: Option<Arc<CompilationMap>>,
        options: SnapshotOptions,
    ) -> Result<Solution> {
        use SolutionFloatAttribute as F;
        use SolutionIntAttribute as I;
        let status = self.termination_status()?;

        // Empty native MIP results initialize objective/gap/violations to zero
        // and their getters still return success.
        let mip_incumbent = self.is_mip
            && matches!(
                status,
                TerminationStatus::Optimal | TerminationStatus::FeasibleFound
            );

        // cuOpt 26.10 can retain internal reformulation vectors after a failed or
        // limited quadratic solve.
        let vectors_safe = if self.has_quadratic {
            status == TerminationStatus::Optimal
        } else {
            !matches!(
                status,
                TerminationStatus::NumericalError
                    | TerminationStatus::NoTermination
                    | TerminationStatus::Unknown(_)
            )
        };

        let primal = if options.primal && vectors_safe && (!self.is_mip || mip_incumbent) {
            self.primal()?
        } else {
            None
        };

        let dual = if options.dual && vectors_safe {
            self.dual()?
        } else {
            None
        };

        let reduced_costs = if options.reduced_costs && vectors_safe {
            self.reduced_costs()?
        } else {
            None
        };

        let invalid_primal = matches!(
            status,
            TerminationStatus::NoTermination
                | TerminationStatus::Infeasible
                | TerminationStatus::Unbounded
                | TerminationStatus::UnboundedOrInfeasible
        );

        let objective = if invalid_primal || (self.is_mip && !mip_incumbent) {
            None
        } else {
            self.objective_value()?.filter(|v| v.is_finite())
        };

        let certification = match status {
            TerminationStatus::Optimal => PrimalStatus::Optimal,
            TerminationStatus::FeasibleFound => PrimalStatus::Feasible,
            TerminationStatus::PrimalFeasible if !self.is_mip => PrimalStatus::Feasible,
            _ => PrimalStatus::Unavailable,
        };

        let primal_status = if primal
            .as_ref()
            .is_some_and(|v| v.iter().any(|v| !v.is_finite()))
        {
            PrimalStatus::Unverified
        } else if certification != PrimalStatus::Unavailable {
            certification
        } else if primal.is_some() {
            PrimalStatus::Unverified
        } else {
            PrimalStatus::Unavailable
        };

        let dual_objective = self.dual_objective_value()?;
        let mut integers = [None; 4];
        let mut floats = [None; 7];
        if options.statistics {
            if self.is_mip {
                integers[2] = self.integer_attribute(I::MipNodes)?;
                integers[3] = self.integer_attribute(I::MipSimplexIterations)?;
                floats[3] = self.float_attribute(F::MipPresolveTime)?;
                if mip_incumbent {
                    floats[4] = self.float_attribute(F::MipMaxConstraintViolation)?;
                    floats[5] = self.float_attribute(F::MipMaxIntegerViolation)?;
                    floats[6] = self.float_attribute(F::MipMaxBoundViolation)?;
                }
            } else {
                integers[0] = self.integer_attribute(I::LpIterations)?;
                integers[1] = self.integer_attribute(I::LpSolvedBy)?;
                floats[0] = self.float_attribute(F::LpPrimalResidual)?;
                floats[1] = self.float_attribute(F::LpDualResidual)?;
                floats[2] = self.float_attribute(F::LpGap)?;
            }
        }

        let lp = (options.statistics && !self.is_mip).then(|| LpStatistics {
            iterations: integers[0],
            solved_by: integers[1].and_then(|v| Method::from_raw(v).ok()),
            primal_residual: floats[0],
            dual_residual: floats[1],
            gap: floats[2],
        });

        let mip = (options.statistics && self.is_mip).then(|| MipStatistics {
            nodes: integers[2],
            simplex_iterations: integers[3],
            presolve_time: floats[3],
            max_constraint_violation: floats[4],
            max_integer_violation: floats[5],
            max_bound_violation: floats[6],
        });

        Ok(Solution {
            status,
            primal_status,
            primal,
            dual,
            reduced_costs,
            objective,
            dual_objective,
            solve_time: self.solve_time()?,
            mip_gap: if mip_incumbent { self.mip_gap()? } else { None },
            bound: self.solution_bound()?,
            integers,
            floats,
            lp,
            mip,
            mapping,
            is_mip: self.is_mip,
            requested: options,
        })
    }
}
impl Solution {
    /// Changes the results of a minimization into those of the opposite maximization.
    pub(crate) fn with_opposite_objective(mut self) -> Self {
        let scalars = self.objective.iter_mut().chain(&mut self.dual_objective);
        let vectors = self.dual.iter_mut().chain(&mut self.reduced_costs);
        for value in scalars.chain(vectors.flatten()) {
            *value = -*value;
        }
        self
    }

    pub fn termination_status(&self) -> TerminationStatus {
        self.status
    }

    pub fn primal_status(&self) -> PrimalStatus {
        self.primal_status
    }

    /// Certified scalar results, with optionally retained primal values.
    pub fn feasible_solution(&self) -> Option<FeasibleSolution<'_>> {
        if matches!(
            self.primal_status,
            PrimalStatus::Feasible | PrimalStatus::Optimal
        ) {
            self.objective.map(|objective| FeasibleSolution {
                solution: self,
                objective,
            })
        } else {
            None
        }
    }

    /// Retained values, including uncertified or infeasible linear iterates.
    /// Non-optimal quadratic solves omit vectors to avoid a native buffer overrun.
    pub fn primal_iterate(&self) -> Option<&[f64]> {
        self.primal.as_deref()
    }

    /// The dual value of each constraint, in native row order.
    ///
    /// Returns [`Error::Unavailable`] if the problem is a MIP, if the solve did not request the
    /// duals (refer to [`SnapshotOptions`]), or if cuOpt gave no duals.
    pub fn dual(&self) -> Result<&[f64]> {
        self.lp_values(self.dual.as_deref(), self.requested.dual, "duals")
    }

    /// The reduced cost of each variable.
    ///
    /// Returns [`Error::Unavailable`] in the same conditions as [`Self::dual`].
    pub fn reduced_costs(&self) -> Result<&[f64]> {
        self.lp_values(
            self.reduced_costs.as_deref(),
            self.requested.reduced_costs,
            "reduced costs",
        )
    }

    fn lp_values<'a>(
        &self,
        values: Option<&'a [f64]>,
        requested: bool,
        name: &str,
    ) -> Result<&'a [f64]> {
        values.ok_or_else(|| {
            Error::Unavailable(if self.is_mip {
                format!("a problem with integer or semi-continuous variables has no {name}")
            } else if !requested {
                format!("the solve did not request the {name}: use `SnapshotOptions::ALL`")
            } else {
                format!("cuOpt gave no {name}, and the status is {:?}", self.status)
            })
        })
    }

    /// Explicitly copy the cached primal vector.
    pub fn primal_iterate_owned(&self) -> Option<Vec<f64>> {
        self.primal.clone()
    }

    pub fn dual_owned(&self) -> Result<Vec<f64>> {
        self.dual().map(<[f64]>::to_vec)
    }

    pub fn into_primal_iterate(self) -> Option<Vec<f64>> {
        self.primal
    }

    /// Native objective.
    /// LP limit iterates may be unverified.
    /// Use `feasible_solution` when a certified objective is required.
    pub fn objective_value(&self) -> Option<f64> {
        self.objective
    }

    pub fn dual_objective_value(&self) -> Option<f64> {
        self.dual_objective
    }

    pub fn solve_time(&self) -> Option<f64> {
        self.solve_time
    }

    pub fn mip_gap(&self) -> Option<f64> {
        self.mip_gap
    }

    pub fn solution_bound(&self) -> Option<f64> {
        self.bound
    }

    pub fn lp_statistics(&self) -> Option<&LpStatistics> {
        self.lp.as_ref()
    }

    pub fn mip_statistics(&self) -> Option<&MipStatistics> {
        self.mip.as_ref()
    }

    pub fn integer_attribute(&self, attribute: SolutionIntAttribute) -> Option<i32> {
        use SolutionIntAttribute::*;
        self.integers[match attribute {
            LpIterations => 0,
            LpSolvedBy => 1,
            MipNodes => 2,
            MipSimplexIterations => 3,
        }]
    }

    pub fn float_attribute(&self, attribute: SolutionFloatAttribute) -> Option<f64> {
        use SolutionFloatAttribute::*;
        self.floats[match attribute {
            LpPrimalResidual => 0,
            LpDualResidual => 1,
            LpGap => 2,
            MipPresolveTime => 3,
            MipMaxConstraintViolation => 4,
            MipMaxIntegerViolation => 5,
            MipMaxBoundViolation => 6,
        }]
    }

    /// Primal values certified feasible by native termination or a MIP incumbent.
    pub fn feasible_primal(&self) -> Option<PrimalView<'_>> {
        if matches!(
            self.primal_status,
            PrimalStatus::Feasible | PrimalStatus::Optimal
        ) {
            self.primal.as_deref().map(|values| PrimalView {
                values,
                mapping: self.mapping.as_deref(),
                status: self.primal_status,
            })
        } else {
            None
        }
    }

    /// A certified feasible value.
    /// Use iterate_value for an uncertified iterate.
    pub fn value(&self, variable: VariableId) -> Result<Option<f64>> {
        self.validate_variable(variable)?;
        Ok(self
            .feasible_primal()
            .map(|view| view.values[variable.index]))
    }

    pub fn iterate_value(&self, variable: VariableId) -> Result<Option<f64>> {
        self.validate_variable(variable)?;
        Ok(self.primal_iterate().map(|values| values[variable.index]))
    }

    pub fn compilation_map(&self) -> Option<&CompilationMap> {
        self.mapping.as_deref()
    }

    fn validate_variable(&self, variable: VariableId) -> Result<()> {
        if !self
            .mapping
            .as_ref()
            .is_some_and(|m| m.model == variable.model && variable.index < m.variables)
        {
            return Err(Error::InvalidInput(
                "variable does not belong to this compiled solution".into(),
            ));
        }

        Ok(())
    }

    pub fn native_row(&self, constraint: ConstraintId) -> Result<usize> {
        self.mapping
            .as_ref()
            .ok_or_else(|| invalid("this solution has no builder constraint mapping"))?
            .native_row(constraint)
    }

    /// Row dual for a builder constraint.
    /// Scalar quadratic-row duals are not conic dual vectors.
    ///
    /// Returns [`Error::Unavailable`] in the same conditions as [`Self::dual`], and if the value is
    /// not finite: cuOpt 26.10 gives NaN if the problem has quadratic constraints.
    pub fn constraint_dual(&self, constraint: ConstraintId) -> Result<f64> {
        let row = self.native_row(constraint)?;
        let value = self.dual()?.get(row).copied();
        value.filter(|value| value.is_finite()).ok_or_else(|| {
            Error::Unavailable("cuOpt gave no finite dual for this constraint".into())
        })
    }
}
