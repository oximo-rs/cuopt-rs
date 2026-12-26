//! Algebraic modeling API, including expression building and compilation.

use crate::{
    Bounds, ConstraintSense, CsrMatrix, CuOpt, ObjectiveSense, Problem, ProblemData,
    QuadraticConstraint, QuadraticTerms, Result, SparseVector, VariableType,
    error::{count, invalid},
};
use smallvec::{SmallVec, smallvec};
use std::{
    borrow::Cow,
    collections::HashSet,
    iter::Sum,
    ops::{Add, AddAssign, Mul, Neg, Sub},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

static NEXT_MODEL: AtomicU64 = AtomicU64::new(1);

/// Model-specific variable handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariableId {
    pub(crate) model: u64,
    pub(crate) index: usize,
}
impl VariableId {
    pub fn index(self) -> usize {
        self.index
    }

    pub fn leq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).leq(rhs)
    }

    pub fn geq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).geq(rhs)
    }

    pub fn eq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).eq(rhs)
    }

    pub fn between(self, lower: f64, upper: f64) -> Constraint {
        LinearExpr::from(self).between(lower, upper)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConstraintId {
    model: u64,
    index: usize,
}
impl ConstraintId {
    /// Stable builder insertion index.
    /// Use `CompilationMap::native_row` for native row order.
    pub fn index(self) -> usize {
        self.index
    }
}

/// Builder variable specification.
/// Defaults to nonnegative and continuous.
#[derive(Clone, Copy, Debug, Default)]
pub struct Variable {
    pub bounds: Bounds,
    pub kind: VariableType,
}
impl Variable {
    pub fn continuous() -> Self {
        Self::default()
    }

    pub fn integer() -> Self {
        Self {
            kind: VariableType::Integer,
            ..Self::default()
        }
    }

    pub fn binary() -> Self {
        Self {
            bounds: Bounds::BINARY,
            kind: VariableType::Binary,
        }
    }

    pub fn semicontinuous(lower: f64, upper: f64) -> Self {
        Self {
            bounds: Bounds::new(lower, upper),
            kind: VariableType::SemiContinuous,
        }
    }

    pub fn bounds(mut self, lower: f64, upper: f64) -> Self {
        self.bounds = Bounds::new(lower, upper);
        self
    }

    pub(crate) fn validate(mut self) -> Result<Self> {
        self.bounds.validate()?;
        if self.kind == VariableType::Binary {
            self.bounds.lower = self.bounds.lower.max(0.0);
            self.bounds.upper = self.bounds.upper.min(1.0);
            self.bounds.validate()?;
        }
        if self.kind == VariableType::SemiContinuous
            && (self.bounds.lower < 0.0 || !self.bounds.upper.is_finite())
        {
            return Err(invalid(
                "semicontinuous variables need nonnegative lower and finite upper bounds",
            ));
        }

        Ok(self)
    }
}

/// An affine expression, retaining terms until validated normalization.
#[derive(Clone, Debug, Default)]
pub struct LinearExpr {
    constant: f64,
    terms: SmallVec<[(VariableId, f64); 1]>,
}
impl From<f64> for LinearExpr {
    fn from(constant: f64) -> Self {
        Self {
            constant,
            terms: SmallVec::new(),
        }
    }
}
impl From<VariableId> for LinearExpr {
    fn from(variable: VariableId) -> Self {
        Self {
            constant: 0.0,
            terms: smallvec![(variable, 1.0)],
        }
    }
}
impl From<&LinearExpr> for LinearExpr {
    fn from(value: &LinearExpr) -> Self {
        value.clone()
    }
}
impl LinearExpr {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn leq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).leq(rhs)
    }

    pub fn geq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).geq(rhs)
    }

    pub fn eq(self, rhs: impl Into<QuadraticExpr>) -> Constraint {
        QuadraticExpr::from(self).eq(rhs)
    }

    /// A single ranged row: `lower <= self <= upper`.
    pub fn between(self, lower: f64, upper: f64) -> Constraint {
        Constraint {
            expression: self.into(),
            bounds: Bounds::new(lower, upper),
        }
    }
}
impl<T: Into<LinearExpr>> Add<T> for LinearExpr {
    type Output = Self;
    fn add(mut self, rhs: T) -> Self {
        self += rhs;
        self
    }
}
impl<T: Into<LinearExpr>> AddAssign<T> for LinearExpr {
    fn add_assign(&mut self, rhs: T) {
        let rhs = rhs.into();
        self.constant += rhs.constant;
        if !rhs.terms.is_empty() {
            self.terms.extend(rhs.terms);
        }
    }
}
impl<T: Into<LinearExpr>> Sub<T> for LinearExpr {
    type Output = Self;
    fn sub(self, rhs: T) -> Self {
        self + -rhs.into()
    }
}
impl Neg for LinearExpr {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.0
    }
}
impl Mul<f64> for LinearExpr {
    type Output = Self;
    fn mul(mut self, factor: f64) -> Self {
        self.constant *= factor;
        for (_, value) in &mut self.terms {
            *value *= factor;
        }
        self
    }
}
impl<T: Into<LinearExpr>> Add<T> for VariableId {
    type Output = LinearExpr;
    fn add(self, rhs: T) -> LinearExpr {
        LinearExpr::from(self) + rhs
    }
}
impl<T: Into<LinearExpr>> Sub<T> for VariableId {
    type Output = LinearExpr;
    fn sub(self, rhs: T) -> LinearExpr {
        LinearExpr::from(self) - rhs
    }
}
impl Neg for VariableId {
    type Output = LinearExpr;
    fn neg(self) -> LinearExpr {
        LinearExpr::from(self) * -1.0
    }
}
impl Mul<f64> for VariableId {
    type Output = LinearExpr;
    fn mul(self, rhs: f64) -> LinearExpr {
        LinearExpr::from(self) * rhs
    }
}

/// A polynomial of degree at most two.
#[derive(Clone, Debug, Default)]
pub struct QuadraticExpr {
    linear: LinearExpr,
    terms: SmallVec<[(VariableId, VariableId, f64); 1]>,
}
impl From<f64> for QuadraticExpr {
    fn from(value: f64) -> Self {
        LinearExpr::from(value).into()
    }
}
impl From<VariableId> for QuadraticExpr {
    fn from(value: VariableId) -> Self {
        LinearExpr::from(value).into()
    }
}
impl From<LinearExpr> for QuadraticExpr {
    fn from(linear: LinearExpr) -> Self {
        Self {
            linear,
            terms: SmallVec::new(),
        }
    }
}
impl From<&LinearExpr> for QuadraticExpr {
    fn from(value: &LinearExpr) -> Self {
        value.clone().into()
    }
}
impl From<&QuadraticExpr> for QuadraticExpr {
    fn from(value: &QuadraticExpr) -> Self {
        value.clone()
    }
}
impl QuadraticExpr {
    pub fn leq(self, rhs: impl Into<Self>) -> Constraint {
        Constraint {
            expression: self - rhs,
            bounds: Bounds::new(f64::NEG_INFINITY, 0.0),
        }
    }

    pub fn geq(self, rhs: impl Into<Self>) -> Constraint {
        Constraint {
            expression: self - rhs,
            bounds: Bounds::new(0.0, f64::INFINITY),
        }
    }

    pub fn eq(self, rhs: impl Into<Self>) -> Constraint {
        Constraint {
            expression: self - rhs,
            bounds: Bounds::new(0.0, 0.0),
        }
    }

    #[inline]
    fn normalize(self, model: u64, variables: usize) -> Result<Normalized> {
        if !self.linear.constant.is_finite() {
            return Err(invalid("expression constant must be finite"));
        }
        let validate = |variable: VariableId, coefficient: f64| -> Result<()> {
            if variable.model != model || variable.index >= variables {
                return Err(invalid("expression contains a variable from another model"));
            }
            if !coefficient.is_finite() {
                return Err(invalid("expression coefficient must be finite"));
            }
            Ok(())
        };

        count(variables)?;
        count(self.linear.terms.len())?;
        count(self.terms.len())?;
        let mut linear = SmallVec::with_capacity(self.linear.terms.len());
        for &(variable, coefficient) in &self.linear.terms {
            validate(variable, coefficient)?;
            linear.push((variable.index as i32, coefficient));
        }

        let mut quadratic = Vec::with_capacity(self.terms.len());
        for (row, column, coefficient) in self.terms {
            validate(row, coefficient)?;
            validate(column, coefficient)?;
            quadratic.push((
                (
                    row.index.min(column.index) as i32,
                    row.index.max(column.index) as i32,
                ),
                coefficient,
            ));
        }

        let quadratic = QuadraticTerms::from_validated_entries(quadratic)?;
        let length = crate::data::normalize_slice(&mut linear)?;
        linear.truncate(length);
        Ok(Normalized {
            constant: self.linear.constant,
            linear,
            quadratic,
        })
    }
}
impl<T: Into<QuadraticExpr>> Add<T> for QuadraticExpr {
    type Output = Self;
    fn add(mut self, rhs: T) -> Self {
        self += rhs;
        self
    }
}
impl<T: Into<QuadraticExpr>> Sub<T> for QuadraticExpr {
    type Output = Self;
    fn sub(self, rhs: T) -> Self {
        self + -rhs.into()
    }
}
impl<T: Into<QuadraticExpr>> AddAssign<T> for QuadraticExpr {
    fn add_assign(&mut self, rhs: T) {
        let rhs = rhs.into();
        self.linear += rhs.linear;
        if !rhs.terms.is_empty() {
            self.terms.extend(rhs.terms);
        }
    }
}
impl Neg for QuadraticExpr {
    type Output = Self;
    fn neg(self) -> Self {
        self * -1.0
    }
}
impl Mul<f64> for QuadraticExpr {
    type Output = Self;
    fn mul(mut self, factor: f64) -> Self {
        self.linear = self.linear * factor;
        for (_, _, value) in &mut self.terms {
            *value *= factor;
        }
        self
    }
}
impl Mul<LinearExpr> for LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: LinearExpr) -> QuadraticExpr {
        let mut linear = LinearExpr::from(self.constant * rhs.constant);
        if rhs.constant != 0.0 || rhs.terms.is_empty() {
            linear
                .terms
                .extend(self.terms.iter().map(|&(v, c)| (v, c * rhs.constant)));
        }

        if self.constant != 0.0 || self.terms.is_empty() {
            linear
                .terms
                .extend(rhs.terms.iter().map(|&(v, c)| (v, c * self.constant)));
        }

        let capacity = self
            .terms
            .len()
            .checked_mul(rhs.terms.len())
            .expect("quadratic expression size overflow");
        let mut terms = SmallVec::with_capacity(capacity);
        for &(a, c) in &self.terms {
            terms.extend(rhs.terms.iter().map(|&(b, d)| (a, b, c * d)));
        }
        QuadraticExpr { linear, terms }
    }
}
impl Mul<VariableId> for VariableId {
    type Output = QuadraticExpr;
    fn mul(self, rhs: VariableId) -> QuadraticExpr {
        QuadraticExpr {
            linear: LinearExpr::new(),
            terms: smallvec![(self, rhs, 1.0)],
        }
    }
}
impl Mul<VariableId> for LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: VariableId) -> QuadraticExpr {
        self * LinearExpr::from(rhs)
    }
}
impl Mul<LinearExpr> for VariableId {
    type Output = QuadraticExpr;
    fn mul(self, rhs: LinearExpr) -> QuadraticExpr {
        LinearExpr::from(self) * rhs
    }
}

macro_rules! quadratic_rhs {
    ($left:ty) => {
        impl Add<QuadraticExpr> for $left {
            type Output = QuadraticExpr;
            fn add(self, rhs: QuadraticExpr) -> QuadraticExpr {
                QuadraticExpr::from(self) + rhs
            }
        }
        impl Sub<QuadraticExpr> for $left {
            type Output = QuadraticExpr;
            fn sub(self, rhs: QuadraticExpr) -> QuadraticExpr {
                QuadraticExpr::from(self) - rhs
            }
        }
    };
}
quadratic_rhs!(LinearExpr);
quadratic_rhs!(VariableId);
macro_rules! scalar_lhs {
    ($right:ty, $output:ty) => {
        impl Add<$right> for f64 {
            type Output = $output;
            fn add(self, rhs: $right) -> $output {
                <$output>::from(self) + rhs
            }
        }
        impl Sub<$right> for f64 {
            type Output = $output;
            fn sub(self, rhs: $right) -> $output {
                <$output>::from(self) - rhs
            }
        }
        impl Mul<$right> for f64 {
            type Output = $output;
            fn mul(self, rhs: $right) -> $output {
                rhs * self
            }
        }
    };
}
scalar_lhs!(VariableId, LinearExpr);
scalar_lhs!(LinearExpr, LinearExpr);
scalar_lhs!(QuadraticExpr, QuadraticExpr);

/// A relation constructed with `.leq`, `.geq`, `.eq`, or affine `.between`.
#[derive(Clone, Debug)]
pub struct Constraint {
    expression: QuadraticExpr,
    bounds: Bounds,
}

#[derive(Clone, Debug)]
struct Normalized {
    constant: f64,
    linear: SmallVec<[(i32, f64); 1]>,
    quadratic: QuadraticTerms,
}

/// CPU-only compiled data, useful for inspection or serialization by the caller.
#[derive(Clone, Debug)]
pub struct CompiledModelData {
    pub(crate) linear: ProblemData,
    pub(crate) quadratic_objective: QuadraticTerms,
    pub(crate) quadratic_constraints: Vec<QuadraticConstraint>,
    pub(crate) mapping: Option<Arc<CompilationMap>>,
}
impl CompiledModelData {
    pub fn linear(&self) -> &ProblemData {
        &self.linear
    }

    /// Editing matrix data detaches builder handles from this snapshot.
    pub fn linear_mut(&mut self) -> &mut ProblemData {
        self.mapping = None;
        &mut self.linear
    }

    /// Replace linear objective coefficients without detaching builder handles.
    pub fn set_objective_coefficients(&mut self, coefficients: Vec<f64>) -> Result<()> {
        self.linear.set_objective_coefficients(coefficients)
    }

    pub fn set_objective_coefficient(&mut self, variable: VariableId, value: f64) -> Result<()> {
        self.set_objective_coefficient_at(self.variable_index(variable)?, value)
    }

    pub fn set_objective_coefficient_at(&mut self, index: usize, value: f64) -> Result<()> {
        self.linear.set_objective_coefficient(index, value)
    }

    pub fn set_objective_offset(&mut self, offset: f64) -> Result<()> {
        self.linear.set_objective_offset(offset)
    }

    pub fn set_objective_sense(&mut self, sense: ObjectiveSense) {
        self.linear.set_objective_sense(sense);
    }

    pub fn set_variable_bounds(&mut self, variable: VariableId, bounds: Bounds) -> Result<()> {
        self.set_variable_bounds_at(self.variable_index(variable)?, bounds)
    }

    pub fn set_variable_bounds_at(&mut self, index: usize, bounds: Bounds) -> Result<()> {
        self.linear.set_variable_bounds(index, bounds)
    }

    /// Set bounds on a linear builder row.
    /// Quadratic rows use `set_quadratic_constraint`.
    pub fn set_constraint_bounds(
        &mut self,
        constraint: ConstraintId,
        bounds: Bounds,
    ) -> Result<()> {
        let row = self
            .mapping
            .as_ref()
            .ok_or_else(|| invalid("compiled data has no builder mapping"))?
            .native_row(constraint)?;
        self.set_constraint_bounds_at(row, bounds)
    }

    pub fn set_constraint_bounds_at(&mut self, row: usize, bounds: Bounds) -> Result<()> {
        self.linear.set_constraint_bounds(row, bounds)
    }

    /// Replace a quadratic builder row without changing row identities or ordering.
    pub fn set_quadratic_constraint(
        &mut self,
        id: ConstraintId,
        constraint: QuadraticConstraint,
    ) -> Result<()> {
        let mapping = self
            .mapping
            .as_ref()
            .ok_or_else(|| invalid("compiled data has no builder mapping"))?;
        let row = mapping
            .native_row(id)?
            .checked_sub(mapping.linear_rows)
            .ok_or_else(|| invalid("row is not a quadratic constraint"))?;
        constraint.validate(self.linear.matrix.columns())?;
        *self
            .quadratic_constraints
            .get_mut(row)
            .ok_or_else(|| invalid("quadratic row out of range"))? = constraint;
        Ok(())
    }

    fn variable_index(&self, variable: VariableId) -> Result<usize> {
        self.mapping
            .as_ref()
            .ok_or_else(|| invalid("compiled data has no builder mapping"))?
            .variable_index(variable)
    }

    pub fn quadratic_objective(&self) -> &QuadraticTerms {
        &self.quadratic_objective
    }

    pub fn set_quadratic_objective(&mut self, terms: QuadraticTerms) -> Result<()> {
        terms.validate(self.linear.matrix.columns())?;
        self.quadratic_objective = terms;
        Ok(())
    }

    pub fn quadratic_constraints(&self) -> &[QuadraticConstraint] {
        &self.quadratic_constraints
    }

    /// Editing quadratic rows detaches builder handles from this snapshot.
    pub fn quadratic_constraints_mut(&mut self) -> &mut Vec<QuadraticConstraint> {
        self.mapping = None;
        &mut self.quadratic_constraints
    }

    pub fn mapping(&self) -> Option<&CompilationMap> {
        self.mapping.as_deref()
    }

    pub fn into_parts(self) -> (ProblemData, QuadraticTerms, Vec<QuadraticConstraint>) {
        (
            self.linear,
            self.quadratic_objective,
            self.quadratic_constraints,
        )
    }

    pub fn new(linear: ProblemData) -> Self {
        Self {
            linear,
            quadratic_objective: QuadraticTerms::default(),
            quadratic_constraints: Vec::new(),
            mapping: None,
        }
    }

    pub fn compile(self, cuopt: &CuOpt) -> Result<Problem> {
        self.quadratic_objective
            .validate(self.linear.matrix.columns())?;
        for constraint in &self.quadratic_constraints {
            constraint.validate(self.linear.matrix.columns())?;
        }
        if let Some(mapping) = &self.mapping {
            mapping.validate(
                self.linear.matrix.columns(),
                self.linear.matrix.rows(),
                self.quadratic_constraints.len(),
            )?;
        }
        let mut problem = cuopt.create_linear_problem(self.linear)?;
        if !self.quadratic_objective.values.is_empty() {
            problem.set_quadratic_objective(self.quadratic_objective)?;
        }
        for constraint in self.quadratic_constraints {
            problem.add_quadratic_constraint(constraint)?;
        }
        problem.mapping = self.mapping;
        Ok(problem)
    }
}

/// Mapping for one compiled snapshot.
/// Builder row order may differ from native order.
#[derive(Clone, Debug)]
pub struct CompilationMap {
    pub(crate) model: u64,
    pub(crate) variables: usize,
    rows: Vec<usize>,
    linear_rows: usize,
}
impl CompilationMap {
    /// Original/native variable order is identical to builder variable order.
    /// Validate snapshot ownership.
    pub fn variable_index(&self, variable: VariableId) -> Result<usize> {
        if variable.model != self.model || variable.index >= self.variables {
            return Err(invalid(
                "variable does not belong to this compiled snapshot",
            ));
        }

        Ok(variable.index)
    }

    pub fn native_row(&self, constraint: ConstraintId) -> Result<usize> {
        if constraint.model != self.model {
            return Err(invalid("constraint belongs to another model"));
        }
        self.rows
            .get(constraint.index)
            .copied()
            .ok_or_else(|| invalid("constraint is newer than this compiled snapshot"))
    }

    fn validate(&self, variables: usize, linear: usize, quadratic: usize) -> Result<()> {
        if self.variables != variables
            || self.linear_rows != linear
            || self.rows.len() != linear + quadratic
        {
            return Err(invalid(
                "compiled data dimensions were changed without clearing its mapping",
            ));
        }

        Ok(())
    }
}

/// Rows and auxiliary variables introduced by a conic constraint.
#[derive(Clone, Debug)]
pub struct ConeId {
    pub constraint: ConstraintId,
    pub linking_constraints: Vec<ConstraintId>,
    pub auxiliary_variables: Vec<VariableId>,
}

#[derive(Clone, Debug)]
struct StoredConstraint {
    expression: Normalized,
    bounds: Bounds,
}

/// Pure Rust algebraic model.
/// Recompile after editing to obtain a new native problem.
pub struct Model {
    identity: u64,
    variables: Vec<Variable>,
    constraints: Vec<StoredConstraint>,
    objective: Normalized,
    sense: ObjectiveSense,
}
impl Default for Model {
    fn default() -> Self {
        Self::new()
    }
}
impl Model {
    pub fn new() -> Self {
        let identity = loop {
            let value = NEXT_MODEL.load(Ordering::Relaxed);
            let next = value
                .checked_add(1)
                .expect("model identity space exhausted");
            if NEXT_MODEL
                .compare_exchange_weak(value, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break value;
            }
        };

        Self {
            identity,
            variables: Vec::new(),
            constraints: Vec::new(),
            objective: Normalized {
                constant: 0.0,
                linear: SmallVec::new(),
                quadratic: QuadraticTerms::default(),
            },
            sense: ObjectiveSense::Minimize,
        }
    }

    pub fn add_variable(&mut self, specification: Variable) -> Result<VariableId> {
        count(
            self.variables
                .len()
                .checked_add(1)
                .ok_or_else(|| invalid("variable count overflow"))?,
        )?;
        let specification = specification.validate()?;
        let variable = VariableId {
            model: self.identity,
            index: self.variables.len(),
        };
        self.variables.push(specification);

        Ok(variable)
    }

    pub fn set_variable_bounds(&mut self, variable: VariableId, bounds: Bounds) -> Result<()> {
        if variable.model != self.identity || variable.index >= self.variables.len() {
            return Err(invalid("foreign variable handle"));
        }
        let specification = Variable {
            bounds,
            kind: self.variables[variable.index].kind,
        }
        .validate()?;
        self.variables[variable.index] = specification;
        Ok(())
    }

    pub fn add_constraint(&mut self, constraint: Constraint) -> Result<ConstraintId> {
        let constraint = self.validate_constraint(constraint)?;
        count(
            self.constraints
                .len()
                .checked_add(1)
                .ok_or_else(|| invalid("constraint count overflow"))?,
        )?;
        let id = ConstraintId {
            model: self.identity,
            index: self.constraints.len(),
        };
        self.constraints.push(constraint);

        Ok(id)
    }

    pub fn set_constraint(&mut self, id: ConstraintId, constraint: Constraint) -> Result<()> {
        if id.model != self.identity || id.index >= self.constraints.len() {
            return Err(invalid("foreign constraint handle"));
        }
        let constraint = self.validate_constraint(constraint)?;
        self.constraints[id.index] = constraint;
        Ok(())
    }

    #[inline]
    fn validate_constraint(&self, constraint: Constraint) -> Result<StoredConstraint> {
        let mut normalized = constraint
            .expression
            .normalize(self.identity, self.variables.len())?;
        constraint.bounds.validate()?;
        let bounds = Bounds::new(
            constraint.bounds.lower - normalized.constant,
            constraint.bounds.upper - normalized.constant,
        );

        bounds.validate()?;
        if (constraint.bounds.lower.is_finite() && !bounds.lower.is_finite())
            || (constraint.bounds.upper.is_finite() && !bounds.upper.is_finite())
        {
            return Err(invalid("constraint endpoint shift overflow"));
        }

        if !normalized.quadratic.values.is_empty()
            && !((bounds.lower == f64::NEG_INFINITY && bounds.upper.is_finite())
                || (bounds.upper == f64::INFINITY && bounds.lower.is_finite()))
        {
            return Err(invalid(
                "quadratic constraints require one finite endpoint and <= or >= sense",
            ));
        }

        normalized.constant = 0.0;
        Ok(StoredConstraint {
            expression: normalized,
            bounds,
        })
    }

    pub fn set_objective(
        &mut self,
        sense: ObjectiveSense,
        expression: impl Into<QuadraticExpr>,
    ) -> Result<()> {
        self.objective = expression
            .into()
            .normalize(self.identity, self.variables.len())?;
        self.sense = sense;
        Ok(())
    }

    pub fn minimize(&mut self, expression: impl Into<QuadraticExpr>) -> Result<()> {
        self.set_objective(ObjectiveSense::Minimize, expression)
    }

    pub fn maximize(&mut self, expression: impl Into<QuadraticExpr>) -> Result<()> {
        self.set_objective(ObjectiveSense::Maximize, expression)
    }

    pub fn num_variables(&self) -> usize {
        self.variables.len()
    }

    pub fn num_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Compile without loading or calling cuOpt.
    /// Linear rows precede quadratic rows.
    pub fn to_data(&self) -> Result<CompiledModelData> {
        Self::build_data(
            self.identity,
            &self.variables,
            self.sense,
            Cow::Borrowed(&self.objective),
            self.constraints.iter().map(Cow::Borrowed),
            self.data_shape()?,
        )
    }

    /// Consume the model and transfer its quadratic buffers into compiled data.
    /// Variable and constraint handles remain valid for this compiled snapshot.
    pub fn into_data(self) -> Result<CompiledModelData> {
        let shape = self.data_shape()?;
        Self::build_data(
            self.identity,
            &self.variables,
            self.sense,
            Cow::Owned(self.objective),
            self.constraints.into_iter().map(Cow::Owned),
            shape,
        )
    }

    fn data_shape(&self) -> Result<(usize, usize)> {
        let mut linear_count = 0;
        let mut nnz = 0usize;
        for c in &self.constraints {
            if c.expression.quadratic.values.is_empty() {
                linear_count += 1;
                nnz = nnz
                    .checked_add(c.expression.linear.len())
                    .ok_or_else(|| invalid("nonzero count overflow"))?;
            }
        }

        count(nnz)?;
        Ok((linear_count, nnz))
    }

    fn build_data<'a>(
        identity: u64,
        variables: &[Variable],
        sense: ObjectiveSense,
        objective: Cow<'a, Normalized>,
        constraints: impl ExactSizeIterator<Item = Cow<'a, StoredConstraint>>,
        (linear_count, nnz): (usize, usize),
    ) -> Result<CompiledModelData> {
        let n = variables.len();
        if n == 0 {
            return Err(invalid("a model must contain at least one variable"));
        }

        let mut objective_coefficients = vec![0.0; n];
        for &(index, value) in &objective.linear {
            objective_coefficients[index as usize] = value;
        }

        let objective_offset = objective.constant;
        let quadratic_objective = match objective {
            Cow::Borrowed(o) => o.quadratic.clone(),
            Cow::Owned(o) => o.quadratic,
        };
        let mut offsets = Vec::with_capacity(linear_count + 1);
        offsets.push(0);
        let mut indices = Vec::with_capacity(nnz);
        let mut values = Vec::with_capacity(nnz);
        let mut bounds = Vec::with_capacity(linear_count);
        let mut quadratic_constraints = Vec::with_capacity(constraints.len() - linear_count);
        let mut rows = Vec::with_capacity(constraints.len());
        for constraint in constraints {
            let normalized = &constraint.expression;
            if normalized.quadratic.values.is_empty() {
                rows.push(bounds.len());
                for &(index, value) in &normalized.linear {
                    indices.push(index);
                    values.push(value);
                }
                offsets.push(count(values.len())?);
                bounds.push(constraint.bounds);
            } else {
                rows.push(linear_count + quadratic_constraints.len());
                let (sense, rhs) = if constraint.bounds.lower == f64::NEG_INFINITY {
                    (ConstraintSense::LessEqual, constraint.bounds.upper)
                } else {
                    (ConstraintSense::GreaterEqual, constraint.bounds.lower)
                };

                let (quadratic, linear_indices, linear_values) = match constraint {
                    Cow::Owned(c) => {
                        let (indices, values) = c.expression.linear.into_iter().unzip();
                        (c.expression.quadratic, indices, values)
                    }
                    Cow::Borrowed(c) => {
                        let (indices, values) = c.expression.linear.iter().copied().unzip();
                        (c.expression.quadratic.clone(), indices, values)
                    }
                };

                quadratic_constraints.push(QuadraticConstraint::new(
                    quadratic,
                    SparseVector::from_canonical(n, linear_indices, linear_values)?,
                    sense,
                    rhs,
                )?);
            }
        }

        // Model insertion already validated variables, coefficients, shifted
        // bounds, and counts.
        let linear = ProblemData {
            matrix: CsrMatrix::from_canonical(bounds.len(), n, offsets, indices, values)?,
            objective: objective_coefficients,
            objective_sense: sense,
            objective_offset,
            variable_bounds: variables.iter().map(|v| v.bounds).collect(),
            constraint_bounds: bounds,
            variable_types: variables.iter().map(|v| v.kind).collect(),
        };

        Ok(CompiledModelData {
            linear,
            quadratic_objective,
            quadratic_constraints,
            mapping: Some(Arc::new(CompilationMap {
                model: identity,
                variables: n,
                rows,
                linear_rows: linear_count,
            })),
        })
    }

    pub fn compile(&self, cuopt: &CuOpt) -> Result<Problem> {
        self.to_data()?.compile(cuopt)
    }

    /// Consume the model and compile it, transferring owned quadratic storage.
    pub fn into_problem(self, cuopt: &CuOpt) -> Result<Problem> {
        self.into_data()?.compile(cuopt)
    }
}

impl LinearExpr {
    pub fn with_capacity(terms: usize) -> Self {
        Self {
            constant: 0.0,
            terms: SmallVec::with_capacity(terms),
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        self.terms.reserve(additional);
    }

    pub fn add_term(&mut self, variable: VariableId, coefficient: f64) -> &mut Self {
        self.terms.push((variable, coefficient));
        self
    }

    pub fn from_terms(terms: impl IntoIterator<Item = (VariableId, f64)>) -> Self {
        let mut expression = Self::new();
        expression.extend(terms);
        expression
    }
}
impl Extend<(VariableId, f64)> for LinearExpr {
    fn extend<T: IntoIterator<Item = (VariableId, f64)>>(&mut self, terms: T) {
        self.terms.extend(terms);
    }
}
impl Sum for LinearExpr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::new(), |a, b| a + b)
    }
}
impl Sum<VariableId> for LinearExpr {
    fn sum<I: Iterator<Item = VariableId>>(iter: I) -> Self {
        Self::from_terms(iter.map(|v| (v, 1.0)))
    }
}
impl<'a> Sum<&'a LinearExpr> for LinearExpr {
    fn sum<I: Iterator<Item = &'a LinearExpr>>(iter: I) -> Self {
        iter.fold(Self::new(), |a, b| a + b)
    }
}
impl QuadraticExpr {
    pub fn with_capacity(linear_terms: usize, quadratic_terms: usize) -> Self {
        Self {
            linear: LinearExpr::with_capacity(linear_terms),
            terms: SmallVec::with_capacity(quadratic_terms),
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        self.terms.reserve(additional);
    }

    pub fn add_term(&mut self, a: VariableId, b: VariableId, coefficient: f64) -> &mut Self {
        self.terms.push((a, b, coefficient));
        self
    }
}
impl Extend<(VariableId, VariableId, f64)> for QuadraticExpr {
    fn extend<T: IntoIterator<Item = (VariableId, VariableId, f64)>>(&mut self, terms: T) {
        self.terms.extend(terms);
    }
}
impl Sum for QuadraticExpr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| a + b)
    }
}
impl<'a> Sum<&'a QuadraticExpr> for QuadraticExpr {
    fn sum<I: Iterator<Item = &'a QuadraticExpr>>(iter: I) -> Self {
        iter.fold(Self::default(), |a, b| a + b)
    }
}
impl<T: Into<LinearExpr>> Add<T> for &LinearExpr {
    type Output = LinearExpr;
    fn add(self, rhs: T) -> LinearExpr {
        self.clone() + rhs
    }
}
impl<T: Into<LinearExpr>> Sub<T> for &LinearExpr {
    type Output = LinearExpr;
    fn sub(self, rhs: T) -> LinearExpr {
        self.clone() - rhs
    }
}
impl<T: Into<QuadraticExpr>> Add<T> for &QuadraticExpr {
    type Output = QuadraticExpr;
    fn add(self, rhs: T) -> QuadraticExpr {
        self.clone() + rhs
    }
}
impl<T: Into<QuadraticExpr>> Sub<T> for &QuadraticExpr {
    type Output = QuadraticExpr;
    fn sub(self, rhs: T) -> QuadraticExpr {
        self.clone() - rhs
    }
}
impl Mul<f64> for &LinearExpr {
    type Output = LinearExpr;
    fn mul(self, rhs: f64) -> LinearExpr {
        self.clone() * rhs
    }
}
impl Mul<f64> for &QuadraticExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: f64) -> QuadraticExpr {
        self.clone() * rhs
    }
}
impl Mul<&LinearExpr> for f64 {
    type Output = LinearExpr;
    fn mul(self, rhs: &LinearExpr) -> LinearExpr {
        rhs * self
    }
}
impl Mul<&QuadraticExpr> for f64 {
    type Output = QuadraticExpr;
    fn mul(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        rhs * self
    }
}
impl Mul<&LinearExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: &LinearExpr) -> QuadraticExpr {
        self.clone() * rhs.clone()
    }
}
impl Mul<LinearExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: LinearExpr) -> QuadraticExpr {
        self.clone() * rhs
    }
}
impl Mul<&LinearExpr> for LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: &LinearExpr) -> QuadraticExpr {
        self * rhs.clone()
    }
}
impl Mul<VariableId> for &LinearExpr {
    type Output = QuadraticExpr;
    fn mul(self, rhs: VariableId) -> QuadraticExpr {
        self.clone() * rhs
    }
}
impl Mul<&LinearExpr> for VariableId {
    type Output = QuadraticExpr;
    fn mul(self, rhs: &LinearExpr) -> QuadraticExpr {
        self * rhs.clone()
    }
}
impl Add<&QuadraticExpr> for LinearExpr {
    type Output = QuadraticExpr;
    fn add(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) + rhs
    }
}
impl Sub<&QuadraticExpr> for LinearExpr {
    type Output = QuadraticExpr;
    fn sub(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) - rhs
    }
}
impl Add<&QuadraticExpr> for VariableId {
    type Output = QuadraticExpr;
    fn add(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) + rhs
    }
}
impl Sub<&QuadraticExpr> for VariableId {
    type Output = QuadraticExpr;
    fn sub(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) - rhs
    }
}

impl Model {
    /// Validate the whole batch before modifying the model.
    pub fn add_variables(
        &mut self,
        specifications: impl IntoIterator<Item = Variable>,
    ) -> Result<Vec<VariableId>> {
        let specifications: Vec<_> = specifications
            .into_iter()
            .map(Variable::validate)
            .collect::<Result<_>>()?;
        count(
            self.variables
                .len()
                .checked_add(specifications.len())
                .ok_or_else(|| invalid("variable count overflow"))?,
        )?;

        let start = self.variables.len();
        self.variables.extend(specifications);
        Ok((start..self.variables.len())
            .map(|index| VariableId {
                model: self.identity,
                index,
            })
            .collect())
    }

    /// Validate the whole batch before modifying the model.
    pub fn add_constraints(
        &mut self,
        constraints: impl IntoIterator<Item = Constraint>,
    ) -> Result<Vec<ConstraintId>> {
        let constraints: Vec<_> = constraints
            .into_iter()
            .map(|c| self.validate_constraint(c))
            .collect::<Result<_>>()?;
        count(
            self.constraints
                .len()
                .checked_add(constraints.len())
                .ok_or_else(|| invalid("constraint count overflow"))?,
        )?;

        let start = self.constraints.len();
        self.constraints.extend(constraints);
        Ok((start..self.constraints.len())
            .map(|index| ConstraintId {
                model: self.identity,
                index,
            })
            .collect())
    }

    /// Add `||components||_2 <= radius`, including the nonnegative head domain.
    /// On validation failure the model is unchanged.
    pub fn add_second_order_cone<T: Into<LinearExpr>>(
        &mut self,
        components: impl IntoIterator<Item = T>,
        radius: impl Into<LinearExpr>,
    ) -> Result<ConeId> {
        self.add_cone(
            components.into_iter().map(Into::into).collect(),
            [radius.into()],
        )
    }

    /// Add `sum(components^2) <= 2*u*v`, with `u,v >= 0`.
    pub fn add_rotated_second_order_cone<T: Into<LinearExpr>>(
        &mut self,
        components: impl IntoIterator<Item = T>,
        u: impl Into<LinearExpr>,
        v: impl Into<LinearExpr>,
    ) -> Result<ConeId> {
        self.add_cone(
            components.into_iter().map(Into::into).collect(),
            [u.into(), v.into()],
        )
    }

    fn add_cone<const HEADS: usize>(
        &mut self,
        components: Vec<LinearExpr>,
        heads: [LinearExpr; HEADS],
    ) -> Result<ConeId> {
        if components.is_empty() {
            return Err(invalid("a cone needs at least one component"));
        }

        let (variables, constraints) = (self.variables.len(), self.constraints.len());
        let result = (|| {
            let mut auxiliary_variables = Vec::new();
            let mut linking_constraints = Vec::new();
            let mut used = HashSet::with_capacity(components.len() + heads.len());
            let mut quadratic = QuadraticExpr::with_capacity(0, components.len() + 1);
            for expression in components {
                let v = self.lift_coordinate(
                    expression,
                    &mut used,
                    &mut auxiliary_variables,
                    &mut linking_constraints,
                )?;
                quadratic.add_term(v, v, 1.0);
            }
            let mut head_variables = SmallVec::<[VariableId; 2]>::new();
            for expression in heads {
                let v = self.lift_coordinate(
                    expression,
                    &mut used,
                    &mut auxiliary_variables,
                    &mut linking_constraints,
                )?;
                linking_constraints.push(self.add_constraint(v.geq(0.0))?);
                head_variables.push(v);
            }
            if head_variables.len() == 1 {
                quadratic.add_term(head_variables[0], head_variables[0], -1.0);
            } else {
                quadratic.add_term(head_variables[0], head_variables[1], -2.0);
            }
            let constraint = self.add_constraint(quadratic.leq(0.0))?;
            Ok(ConeId {
                constraint,
                linking_constraints,
                auxiliary_variables,
            })
        })();
        if result.is_err() {
            self.variables.truncate(variables);
            self.constraints.truncate(constraints);
        }

        result
    }

    fn lift_coordinate(
        &mut self,
        expression: LinearExpr,
        used: &mut HashSet<usize>,
        variables: &mut Vec<VariableId>,
        constraints: &mut Vec<ConstraintId>,
    ) -> Result<VariableId> {
        let mut normalized =
            QuadraticExpr::from(expression).normalize(self.identity, self.variables.len())?;
        if normalized.constant == 0.0 && normalized.linear.len() == 1 {
            let (index, value) = normalized.linear[0];
            if value == 1.0 && used.insert(index as usize) {
                return Ok(VariableId {
                    model: self.identity,
                    index: index as usize,
                });
            }
        }
        let variable =
            self.add_variable(Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY))?;
        used.insert(variable.index);
        variables.push(variable);
        normalized.linear.push((count(variable.index)?, -1.0));
        count(
            self.constraints
                .len()
                .checked_add(1)
                .ok_or_else(|| invalid("constraint count overflow"))?,
        )?;
        let id = ConstraintId {
            model: self.identity,
            index: self.constraints.len(),
        };
        let rhs = -normalized.constant;
        normalized.constant = 0.0;
        self.constraints.push(StoredConstraint {
            expression: normalized,
            bounds: Bounds::new(rhs, rhs),
        });
        constraints.push(id);

        Ok(variable)
    }
}

impl Neg for &LinearExpr {
    type Output = LinearExpr;
    fn neg(self) -> LinearExpr {
        -self.clone()
    }
}
impl Neg for &QuadraticExpr {
    type Output = QuadraticExpr;
    fn neg(self) -> QuadraticExpr {
        -self.clone()
    }
}
impl Add<QuadraticExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn add(self, rhs: QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) + rhs
    }
}
impl Sub<QuadraticExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn sub(self, rhs: QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) - rhs
    }
}
impl Add<&QuadraticExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn add(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) + rhs
    }
}
impl Sub<&QuadraticExpr> for &LinearExpr {
    type Output = QuadraticExpr;
    fn sub(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) - rhs
    }
}
impl Add<&LinearExpr> for f64 {
    type Output = LinearExpr;
    fn add(self, rhs: &LinearExpr) -> LinearExpr {
        LinearExpr::from(self) + rhs
    }
}
impl Sub<&LinearExpr> for f64 {
    type Output = LinearExpr;
    fn sub(self, rhs: &LinearExpr) -> LinearExpr {
        LinearExpr::from(self) - rhs
    }
}
impl Add<&QuadraticExpr> for f64 {
    type Output = QuadraticExpr;
    fn add(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) + rhs
    }
}
impl Sub<&QuadraticExpr> for f64 {
    type Output = QuadraticExpr;
    fn sub(self, rhs: &QuadraticExpr) -> QuadraticExpr {
        QuadraticExpr::from(self) - rhs
    }
}
impl<'a> Sum<&'a VariableId> for LinearExpr {
    fn sum<I: Iterator<Item = &'a VariableId>>(iter: I) -> Self {
        iter.copied().sum()
    }
}
impl QuadraticExpr {
    pub fn from_terms(terms: impl IntoIterator<Item = (VariableId, VariableId, f64)>) -> Self {
        let mut expression = Self::default();
        expression.extend(terms);
        expression
    }
    pub fn add_linear_term(&mut self, variable: VariableId, coefficient: f64) -> &mut Self {
        self.linear.add_term(variable, coefficient);
        self
    }
}

#[cfg(test)]
mod ownership_tests {
    use super::*;

    #[test]
    fn consuming_compilation_transfers_quadratic_storage_and_preserves_mappings() {
        let mut model = Model::new();
        let x = model.add_variable(Variable::continuous()).unwrap();
        model.minimize(x * x + x + 2.0).unwrap();
        let q = model.add_constraint((x * x + x).leq(4.0)).unwrap();
        let l = model.add_constraint(x.geq(1.0)).unwrap();
        let expected = model.to_data().unwrap();
        let objective_pointer = model.objective.quadratic.values().as_ptr();
        let row_pointer = model.constraints[0].expression.quadratic.values().as_ptr();
        let data = model.into_data().unwrap();
        assert_eq!(
            data.quadratic_objective().values().as_ptr(),
            objective_pointer
        );
        assert_eq!(
            data.quadratic_constraints()[0]
                .quadratic()
                .values()
                .as_ptr(),
            row_pointer
        );
        assert_eq!(data.linear().matrix, expected.linear().matrix);
        assert_eq!(data.linear().objective, expected.linear().objective);
        assert_eq!(data.linear().objective_offset, 2.0);
        assert_eq!(data.quadratic_objective(), expected.quadratic_objective());
        assert_eq!(
            data.quadratic_constraints()[0].linear(),
            expected.quadratic_constraints()[0].linear()
        );
        assert_eq!(data.mapping().unwrap().native_row(q).unwrap(), 1);
        assert_eq!(data.mapping().unwrap().native_row(l).unwrap(), 0);
        assert_eq!(data.mapping().unwrap().variable_index(x).unwrap(), 0);
    }
}
