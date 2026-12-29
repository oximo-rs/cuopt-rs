//! Safe native problem handles, configuration, solving, and snapshots.

use crate::{
    Bounds, CompilationMap, ConstraintId, CscMatrix, CsrMatrix, CuOpt, Error, ObjectiveSense,
    Presolve, ProblemCharArray, ProblemData, ProblemFloatArray, ProblemFloatAttribute,
    ProblemIntAttribute, ProblemNames, QuadraticConstraint, QuadraticTerms, Result,
    SnapshotOptions, Solution, VariableType,
    backend::{Backend, Handle, Kind, flush_drops},
    error::{check, count, invalid, size, solve_error},
    native, parameters,
    settings::NativeSettings,
    solution::NativeSolution,
    sys,
};
use std::{
    borrow::Cow,
    cell::Cell,
    ffi::{CStr, CString},
    path::Path,
    rc::Rc,
    sync::Arc,
};

struct LinearStorage<'a> {
    matrix: &'a CsrMatrix,
    objective: &'a [f64],
    objective_sense: ObjectiveSense,
    objective_offset: f64,
    row_lower: Vec<f64>,
    row_upper: Vec<f64>,
    variable_lower: Vec<f64>,
    variable_upper: Vec<f64>,
    types: Vec<std::ffi::c_char>,
}
pub(crate) struct ProblemResource {
    pub handle: Handle,
    poisoned: Cell<bool>,
}

/// An owned native problem and its library context.
pub struct Problem {
    pub(crate) resource: Rc<ProblemResource>,
    pub(crate) mapping: Option<Arc<CompilationMap>>,
    // cuOpt 26.10 reformulates SC variables in place.
    semicontinuous: Option<ProblemData>,
}

impl CuOpt {
    /// Copies the data to cuOpt.
    ///
    /// A constraint without limits has no effect. In the native problem, it is the empty constraint
    /// `0 <= 1`, because cuOpt 26.10 can give incorrect results for a constraint without limits.
    pub fn create_linear_problem(&self, data: ProblemData) -> Result<Problem> {
        let mut problem = Problem::from_linear(self.backend.clone(), &data)?;
        if data.variable_types.contains(&VariableType::SemiContinuous) {
            problem.semicontinuous = Some(data);
        }
        Ok(problem)
    }

    /// Read an LP, MPS, or QPS file (including native-supported compressed forms).
    pub fn read_problem(&self, path: impl AsRef<Path>) -> Result<Problem> {
        let path = path_string(path.as_ref())?;
        let mut pointer = std::ptr::null_mut();
        let code = native!(self.backend, cuOptReadProblem(path.as_ptr(), &mut pointer));
        let handle = Handle::adopt(
            self.backend.clone(),
            pointer,
            Kind::Problem,
            "cuOptReadProblem",
            code,
        )?;
        let mut problem = Problem {
            resource: Rc::new(ProblemResource {
                handle,
                poisoned: Cell::new(false),
            }),
            mapping: None,
            semicontinuous: None,
        };

        let types = problem.variable_types()?;
        if types.contains(&VariableType::SemiContinuous) {
            if problem.has_quadratic()? {
                return Err(invalid("mixed-integer quadratic models are unsupported"));
            }
            let mut data = ProblemData::new(
                problem.constraint_matrix()?,
                problem.float_array(ProblemFloatArray::ObjectiveCoefficients)?,
                problem.variable_bounds()?,
                problem.constraint_bounds()?,
                types,
            )?;
            data.set_objective_sense(problem.objective_sense()?);
            data.set_objective_offset(
                problem.float_attribute(ProblemFloatAttribute::ObjectiveOffset)?,
            )?;
            problem.semicontinuous = Some(data);
        }

        Ok(problem)
    }
}

impl Problem {
    fn from_linear(backend: Rc<Backend>, data: &ProblemData) -> Result<Self> {
        // A constraint without limits has no effect. But with such a constraint, cuOpt 26.10 gives a
        // NaN objective (simplex) or a numerical error (barrier).
        let mut data = Cow::Borrowed(data);
        if data.constraint_bounds.contains(&Bounds::FREE) {
            data.to_mut().replace_constraints_without_limits();
        }
        let (row_lower, row_upper) = data
            .constraint_bounds
            .iter()
            .map(|b| (b.lower, b.upper))
            .unzip();
        let (variable_lower, variable_upper) = data
            .variable_bounds
            .iter()
            .map(|b| (b.lower, b.upper))
            .unzip();
        let linear = LinearStorage {
            matrix: &data.matrix,
            objective: &data.objective,
            objective_sense: data.objective_sense,
            objective_offset: data.objective_offset,
            row_lower,
            row_upper,
            variable_lower,
            variable_upper,
            types: data.variable_types.iter().map(|t| t.raw()).collect(),
        };
        let mut pointer = std::ptr::null_mut();
        let code = native!(
            backend,
            cuOptCreateRangedProblem(
                count(linear.matrix.rows)?,
                count(linear.matrix.columns)?,
                linear.objective_sense.raw(),
                linear.objective_offset,
                linear.objective.as_ptr(),
                linear.matrix.offsets.as_ptr(),
                linear.matrix.indices.as_ptr(),
                linear.matrix.values.as_ptr(),
                linear.row_lower.as_ptr(),
                linear.row_upper.as_ptr(),
                linear.variable_lower.as_ptr(),
                linear.variable_upper.as_ptr(),
                linear.types.as_ptr(),
                &mut pointer
            )
        );
        let handle = Handle::adopt(
            backend.clone(),
            pointer,
            Kind::Problem,
            "cuOptCreateRangedProblem",
            code,
        )?;

        Ok(Self {
            resource: Rc::new(ProblemResource {
                handle,
                poisoned: Cell::new(false),
            }),
            mapping: None,
            semicontinuous: None,
        })
    }

    fn handle(&self) -> &Handle {
        &self.resource.handle
    }

    pub fn integer_attribute(&self, attribute: ProblemIntAttribute) -> Result<i32> {
        let mut value = 0;
        check(
            "cuOptGetProblemIntAttribute",
            native!(
                self.handle().backend,
                cuOptGetProblemIntAttribute(self.handle().raw(), attribute.raw(), &mut value)
            ),
        )?;

        Ok(value)
    }

    pub fn float_attribute(&self, attribute: ProblemFloatAttribute) -> Result<f64> {
        let mut value = 0.0;
        check(
            "cuOptGetProblemFloatAttribute",
            native!(
                self.handle().backend,
                cuOptGetProblemFloatAttribute(self.handle().raw(), attribute.raw(), &mut value)
            ),
        )?;

        Ok(value)
    }

    pub fn num_variables(&self) -> Result<usize> {
        size(self.integer_attribute(ProblemIntAttribute::NumVariables)?)
    }

    pub fn num_constraints(&self) -> Result<usize> {
        size(self.integer_attribute(ProblemIntAttribute::NumConstraints)?)
    }

    pub fn num_linear_constraints(&self) -> Result<usize> {
        size(self.integer_attribute(ProblemIntAttribute::NumLinearConstraints)?)
    }

    pub fn is_mip(&self) -> Result<bool> {
        Ok(self.integer_attribute(ProblemIntAttribute::IsMip)? != 0)
    }

    pub(crate) fn has_quadratic(&self) -> Result<bool> {
        Ok(
            self.integer_attribute(ProblemIntAttribute::HasQuadraticObjective)? != 0
                || self.has_quadratic_constraints()?,
        )
    }

    fn has_quadratic_constraints(&self) -> Result<bool> {
        Ok(self.integer_attribute(ProblemIntAttribute::HasQuadraticConstraints)? != 0)
    }

    pub fn objective_sense(&self) -> Result<ObjectiveSense> {
        match self.integer_attribute(ProblemIntAttribute::ObjectiveSense)? {
            sys::CUOPT_MINIMIZE => Ok(ObjectiveSense::Minimize),
            sys::CUOPT_MAXIMIZE => Ok(ObjectiveSense::Maximize),
            _ => Err(invalid("unknown objective sense")),
        }
    }

    pub fn float_array(&self, attribute: ProblemFloatArray) -> Result<Vec<f64>> {
        let n = match attribute {
            ProblemFloatArray::ObjectiveCoefficients
            | ProblemFloatArray::VariableLowerBounds
            | ProblemFloatArray::VariableUpperBounds => self.num_variables()?,
            _ => self.num_linear_constraints()?,
        };
        let mut values = vec![0.0; n];
        check(
            "cuOptGetProblemFloatArrayAttribute",
            native!(
                self.handle().backend,
                cuOptGetProblemFloatArrayAttribute(
                    self.handle().raw(),
                    attribute.raw(),
                    values.as_mut_ptr(),
                    count(n)?
                )
            ),
        )?;
        Ok(values)
    }

    fn variable_bounds(&self) -> Result<Vec<Bounds>> {
        self.bounds(
            ProblemFloatArray::VariableLowerBounds,
            ProblemFloatArray::VariableUpperBounds,
        )
    }

    fn constraint_bounds(&self) -> Result<Vec<Bounds>> {
        self.bounds(
            ProblemFloatArray::ConstraintLowerBounds,
            ProblemFloatArray::ConstraintUpperBounds,
        )
    }

    fn bounds(&self, lower: ProblemFloatArray, upper: ProblemFloatArray) -> Result<Vec<Bounds>> {
        let upper = self.float_array(upper)?;
        Ok(self
            .float_array(lower)?
            .into_iter()
            .zip(upper)
            .map(|(lower, upper)| Bounds::new(lower, upper))
            .collect())
    }

    pub fn char_array(&self, attribute: ProblemCharArray) -> Result<Vec<std::ffi::c_char>> {
        let n = if attribute == ProblemCharArray::VariableTypes {
            self.num_variables()?
        } else {
            self.num_linear_constraints()?
        };
        let mut values = vec![0; n];
        check(
            "cuOptGetProblemCharArrayAttribute",
            native!(
                self.handle().backend,
                cuOptGetProblemCharArrayAttribute(
                    self.handle().raw(),
                    attribute.raw(),
                    values.as_mut_ptr(),
                    count(n)?
                )
            ),
        )?;
        Ok(values)
    }

    pub fn variable_types(&self) -> Result<Vec<VariableType>> {
        self.char_array(ProblemCharArray::VariableTypes)?
            .into_iter()
            .map(VariableType::from_raw)
            .collect()
    }

    /// Copy borrowed native names into owned Rust strings. `None` means names are absent.
    pub fn names(&self, attribute: ProblemNames) -> Result<Option<Vec<String>>> {
        let n = if attribute == ProblemNames::Variables {
            self.num_variables()?
        } else {
            self.num_linear_constraints()?
        };
        let mut pointers = vec![std::ptr::null(); n];
        let code = native!(
            self.handle().backend,
            cuOptGetProblemStringArrayAttribute(
                self.handle().raw(),
                attribute.raw(),
                pointers.as_mut_ptr(),
                count(n)?
            )
        );
        if code == sys::CUOPT_INVALID_ARGUMENT {
            return Ok(None);
        }
        check("cuOptGetProblemStringArrayAttribute", code)?;
        pointers
            .into_iter()
            .map(|pointer| {
                if pointer.is_null() {
                    return Err(invalid("null name returned by native library"));
                }

                // SAFETY: native names are NUL-terminated and remain live with this immutable problem.
                Ok(unsafe { CStr::from_ptr(pointer) }
                    .to_string_lossy()
                    .into_owned())
            })
            .collect::<Result<Vec<_>>>()
            .map(Some)
    }

    pub fn constraint_matrix(&self) -> Result<CsrMatrix> {
        let rows = self.num_linear_constraints()?;
        let columns = self.num_variables()?;
        let nnz = size(self.integer_attribute(ProblemIntAttribute::NumNonzeros)?)?;
        let mut offsets = vec![0; rows + 1];
        let mut indices = vec![0; nnz];
        let mut values = vec![0.0; nnz];
        check(
            "cuOptGetConstraintMatrixCSR",
            native!(
                self.handle().backend,
                cuOptGetConstraintMatrixCSR(
                    self.handle().raw(),
                    offsets.as_mut_ptr(),
                    indices.as_mut_ptr(),
                    values.as_mut_ptr()
                )
            ),
        )?;
        CsrMatrix::new(rows, columns, offsets, indices, values)
    }

    pub fn constraint_matrix_csc(&self) -> Result<CscMatrix> {
        let rows = self.num_linear_constraints()?;
        let columns = self.num_variables()?;
        let nnz = size(self.integer_attribute(ProblemIntAttribute::NumNonzeros)?)?;
        let mut offsets = vec![0; columns + 1];
        let mut indices = vec![0; nnz];
        let mut values = vec![0.0; nnz];
        check(
            "cuOptGetConstraintMatrixCSC",
            native!(
                self.handle().backend,
                cuOptGetConstraintMatrixCSC(
                    self.handle().raw(),
                    offsets.as_mut_ptr(),
                    indices.as_mut_ptr(),
                    values.as_mut_ptr()
                )
            ),
        )?;
        Ok(CscMatrix(CsrMatrix::new(
            columns, rows, offsets, indices, values,
        )?))
    }

    /// The name in an MPS file and the bounds of each semi-continuous variable.
    fn semicontinuous_variables(&self) -> Result<Vec<(String, Bounds)>> {
        let types = self.variable_types()?;
        if !types.contains(&VariableType::SemiContinuous) {
            return Ok(Vec::new());
        }
        let names = self.names(ProblemNames::Variables)?;
        let bounds = self.variable_bounds()?;
        Ok((0..types.len())
            .filter(|&index| types[index] == VariableType::SemiContinuous)
            .map(|index| {
                let name = match &names {
                    Some(names) => names[index].clone(),
                    // cuOpt gives this name to a variable without a name.
                    None => format!("C{index}"),
                };
                (name, bounds[index])
            })
            .collect())
    }

    /// Write MPS transactionally.
    pub fn write_mps(&self, path: impl AsRef<Path>) -> Result<()> {
        crate::backend::check_reentry()?;
        let linear = self.num_linear_constraints()?;
        let quadratic =
            size(self.integer_attribute(ProblemIntAttribute::NumQuadraticConstraints)?)?;
        let semi = self.semicontinuous_variables()?;
        crate::mps::write(path.as_ref(), linear, quadratic, &semi, |temporary| {
            let path = path_string(temporary)?;
            check(
                "cuOptWriteProblem",
                native!(
                    self.handle().backend,
                    cuOptWriteProblem(
                        self.handle().raw(),
                        path.as_ptr(),
                        sys::CUOPT_FILE_FORMAT_MPS
                    )
                ),
            )
        })
    }

    pub fn native_row(&self, constraint: ConstraintId) -> Result<usize> {
        self.mapping
            .as_ref()
            .ok_or_else(|| invalid("this problem has no builder constraint mapping"))?
            .native_row(constraint)
    }

    pub fn compilation_map(&self) -> Option<&CompilationMap> {
        self.mapping.as_deref()
    }

    pub fn set_quadratic_objective(&mut self, terms: QuadraticTerms) -> Result<()> {
        terms.validate(self.num_variables()?)?;

        if self.is_mip()? {
            return Err(invalid("mixed-integer quadratic models are unsupported"));
        }
        if terms.values.is_empty() {
            return Err(invalid(
                "cuOpt requires at least one nonzero quadratic entry; recompile a linear model to remove its quadratic objective",
            ));
        }
        if self.resource.poisoned.get() {
            return Err(invalid(
                "a failed native mutation requires recompiling the problem",
            ));
        }

        let result = check(
            "cuOptSetQuadraticObjective",
            native!(
                self.handle().backend,
                cuOptSetQuadraticObjective(
                    self.handle().raw(),
                    count(terms.values.len())?,
                    terms.rows.as_ptr(),
                    terms.columns.as_ptr(),
                    terms.values.as_ptr()
                )
            ),
        );
        if result.is_err() {
            self.resource.poisoned.set(true);
        }

        result
    }

    pub fn add_quadratic_constraint(&mut self, constraint: QuadraticConstraint) -> Result<()> {
        constraint.validate(self.num_variables()?)?;
        if self.is_mip()? {
            return Err(invalid("mixed-integer quadratic models are unsupported"));
        }
        count(self.num_constraints()? + 1)?;
        if self.resource.poisoned.get() {
            return Err(invalid(
                "a failed native mutation requires recompiling the problem",
            ));
        }
        let quadratic = &constraint.quadratic;
        let result = check(
            "cuOptAddQuadraticConstraint",
            native!(
                self.handle().backend,
                cuOptAddQuadraticConstraint(
                    self.handle().raw(),
                    count(quadratic.values.len())?,
                    quadratic.rows.as_ptr(),
                    quadratic.columns.as_ptr(),
                    quadratic.values.as_ptr(),
                    count(constraint.linear.values.len())?,
                    constraint.linear.indices.as_ptr(),
                    constraint.linear.values.as_ptr(),
                    constraint.sense.raw(),
                    constraint.rhs
                )
            ),
        );
        if result.is_err() {
            self.resource.poisoned.set(true);
        }

        result
    }

    /// Makes a new native LP that minimizes the opposite objective.
    fn opposite_minimization(&self) -> Result<Self> {
        let mut objective = self.float_array(ProblemFloatArray::ObjectiveCoefficients)?;
        for coefficient in &mut objective {
            *coefficient = -*coefficient;
        }
        // cuOpt already accepted this data. Do not validate it again: for example, cuOpt gives the
        // status `Infeasible` if a lower bound is more than the upper bound.
        let data = ProblemData {
            matrix: self.constraint_matrix()?,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            objective_offset: -self.float_attribute(ProblemFloatAttribute::ObjectiveOffset)?,
            variable_bounds: self.variable_bounds()?,
            constraint_bounds: self.constraint_bounds()?,
            variable_types: self.variable_types()?,
        };
        let mut problem = Self::from_linear(self.handle().backend.clone(), &data)?;
        problem.mapping = self.mapping.clone();
        Ok(problem)
    }

    /// Solve synchronously. Optimization termination is returned through `Solution`.
    pub(crate) fn solve_native(
        &mut self,
        settings: &NativeSettings,
        snapshot: SnapshotOptions,
    ) -> Result<Solution> {
        if !Rc::ptr_eq(&self.handle().backend, &settings.handle.backend) {
            return Err(Error::CrossContext);
        }
        if self.resource.poisoned.get() {
            return Err(invalid(
                "a failed native mutation requires recompiling the problem",
            ));
        }
        if let Some(data) = &self.semicontinuous {
            let mut disposable = Self::from_linear(self.handle().backend.clone(), data)?;
            disposable.mapping = self.mapping.clone();
            return disposable.solve_native(settings, snapshot);
        }

        let variables = self.num_variables()?;
        let constraints = self.num_constraints()?;
        let is_mip = self.is_mip()?;
        let has_quadratic = self.has_quadratic()?;
        let has_quadratic_constraints = self.has_quadratic_constraints()?;

        // cuOpt 26.10 gives incorrect dual values and reduced costs if it presolves a maximization
        // LP: its postsolve expects the signs of a minimization. Thus, solve the opposite
        // minimization, and change the signs of the results.
        // TODO: when https://github.com/NVIDIA/cuopt/issues/2146 is closed and in the release that
        // this crate uses, revert the pull requests #1 and #16 of cuopt-rs.
        if (snapshot.dual || snapshot.reduced_costs)
            && !is_mip
            && !has_quadratic
            && self.objective_sense()? == ObjectiveSense::Maximize
            && settings.integer(parameters::PRESOLVE.name())? != Presolve::Off.raw()
        {
            // cuOpt writes these files during the solve. They would describe the copy: the signs
            // are opposite, and there are no names.
            for file in [
                sys::CUOPT_USER_PROBLEM_FILE,
                sys::CUOPT_PRESOLVE_FILE,
                sys::CUOPT_SOLUTION_FILE,
            ] {
                if !settings.string(file)?.is_empty() {
                    return Err(invalid(format!(
                        "cuOpt cannot write {file:?} for a maximization LP with presolve and dual \
                         values: use `Presolve::Off`, or do not request the dual values"
                    )));
                }
            }

            let solution = self
                .opposite_minimization()?
                .solve_native(settings, snapshot)?;
            return Ok(solution.with_opposite_objective());
        }

        let mut pointer = std::ptr::null_mut();
        let code = native!(
            self.handle().backend,
            cuOptSolve(self.handle().raw(), settings.handle.raw(), &mut pointer)
        );

        flush_drops();
        let handle = Handle::adopt(
            self.handle().backend.clone(),
            pointer,
            Kind::Solution,
            "cuOptSolve",
            sys::CUOPT_SUCCESS,
        );

        settings.callback_result()?;
        match handle {
            Ok(mut handle) => {
                handle.retain(self.resource.clone());
                let solution = NativeSolution {
                    handle,
                    variables,
                    constraints,
                    is_mip,
                    has_quadratic,
                    has_quadratic_constraints,
                };
                let solution_code = solution.error_status()?;
                if code != sys::CUOPT_SUCCESS || solution_code != sys::CUOPT_SUCCESS {
                    let code = if code != sys::CUOPT_SUCCESS {
                        code
                    } else {
                        solution_code
                    };
                    let text = solution.error_message().ok();
                    return Err(solve_error(code, text.as_deref()));
                }
                solution.snapshot(self.mapping.clone(), snapshot)
            }
            Err(_) if code != sys::CUOPT_SUCCESS => Err(solve_error(code, None)),
            Err(error) => Err(error),
        }
    }
}

fn path_string(path: &Path) -> Result<CString> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() {
        return Err(invalid("file path cannot be empty"));
    }
    Ok(CString::new(bytes)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failed_quadratic_mutations_poison_the_problem() {
        let context = crate::tests::native_mock::context();
        let mut model = crate::Model::new();
        model.add_variable(crate::Variable::continuous()).unwrap();
        let mut problem = model.compile(&context).unwrap();
        let terms = || QuadraticTerms::new(1, vec![0], vec![0], vec![1.0]).unwrap();
        for _ in 0..40 {
            problem.set_quadratic_objective(terms()).unwrap();
        }
        crate::tests::native_mock::fail_quadratic();
        assert!(problem.set_quadratic_objective(terms()).is_err());
        assert!(problem.resource.poisoned.get());
        for _ in 0..40 {
            assert!(problem.set_quadratic_objective(terms()).is_err());
        }
        assert!(problem.solve(&crate::SolverOptions::new()).is_err());
    }
}
