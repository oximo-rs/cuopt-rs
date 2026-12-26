//! Validated, owned sparse matrices and optimization problem data.

use crate::{
    Bounds, ConstraintSense, ObjectiveSense, Result, VariableType,
    error::{count, invalid},
};

/// Owned CSR matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) offsets: Vec<i32>,
    pub(crate) indices: Vec<i32>,
    pub(crate) values: Vec<f64>,
}

/// Owned CSC matrix returned by native problem inspection.
#[derive(Clone, Debug, PartialEq)]
pub struct CscMatrix(pub(crate) CsrMatrix);
impl CscMatrix {
    // CSC is stored internally as the CSR of the transposed matrix.
    pub fn rows(&self) -> usize {
        self.0.columns()
    }

    pub fn columns(&self) -> usize {
        self.0.rows()
    }

    pub fn column_offsets(&self) -> &[i32] {
        &self.0.offsets
    }

    pub fn row_indices(&self) -> &[i32] {
        &self.0.indices
    }

    pub fn values(&self) -> &[f64] {
        &self.0.values
    }
}
impl CsrMatrix {
    pub fn new(
        rows: usize,
        columns: usize,
        offsets: Vec<i32>,
        indices: Vec<i32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        let matrix = Self {
            rows,
            columns,
            offsets,
            indices,
            values,
        };
        matrix.validate_storage()?;
        if matrix.is_canonical() {
            return Ok(matrix);
        }
        let Self {
            mut offsets,
            mut indices,
            mut values,
            ..
        } = matrix;

        let mut write = 0;
        let mut start = 0;
        let mut scratch = Vec::new();
        for row in 0..rows {
            let end = offsets[row + 1] as usize;
            offsets[row] = write as i32; // validated input nnz bounds every output count
            if indices[start..end]
                .windows(2)
                .all(|pair| pair[0] <= pair[1])
            {
                // Sorted duplicates/zeros can be reduced in one pass without a tree.
                let mut position = start;
                while position < end {
                    let index = indices[position];
                    let mut value = values[position];
                    position += 1;
                    while position < end && indices[position] == index {
                        value += values[position];
                        position += 1;
                    }
                    if !value.is_finite() {
                        return Err(invalid("duplicate coefficient sum overflow"));
                    }
                    if value != 0.0 {
                        indices[write] = index;
                        values[write] = value;
                        write += 1;
                    }
                }
            } else {
                scratch.clear();
                scratch.extend((start..end).map(|position| (indices[position], values[position])));
                scratch = normalize_terms(scratch)?;
                for &(index, value) in &scratch {
                    indices[write] = index;
                    values[write] = value;
                    write += 1;
                }
            }
            start = end;
        }

        offsets[rows] = write as i32;
        indices.truncate(write);
        values.truncate(write);

        Ok(Self {
            rows,
            columns,
            offsets,
            indices,
            values,
        })
    }

    /// Validate canonical CSR.
    /// Columns must be strictly increasing in each row and values must be nonzero.
    pub fn from_canonical(
        rows: usize,
        columns: usize,
        offsets: Vec<i32>,
        indices: Vec<i32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        let matrix = Self {
            rows,
            columns,
            offsets,
            indices,
            values,
        };
        matrix.validate_storage()?;
        if !matrix.is_canonical() {
            return Err(invalid(
                "canonical CSR needs strictly increasing columns and nonzero values",
            ));
        }

        Ok(matrix)
    }

    fn validate_storage(&self) -> Result<()> {
        let Self {
            rows,
            columns,
            offsets,
            indices,
            values,
        } = self;
        let (rows, columns) = (*rows, *columns);
        count(
            rows.checked_add(1)
                .ok_or_else(|| invalid("row count overflow"))?,
        )?;
        count(columns)?;
        count(values.len())?;
        if offsets.len() != rows + 1
            || offsets.first() != Some(&0)
            || offsets.last().copied() != Some(count(values.len())?)
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(invalid(
                "CSR offsets must start at zero, be monotone, and end at nnz",
            ));
        }
        if indices.len() != values.len() || indices.iter().any(|&i| i < 0 || i as usize >= columns)
        {
            return Err(invalid(
                "CSR column indices must match values and lie within the matrix",
            ));
        }
        finite(values)?;

        Ok(())
    }

    fn is_canonical(&self) -> bool {
        !self.values.contains(&0.0)
            && self.offsets.windows(2).all(|range| {
                self.indices[range[0] as usize..range[1] as usize]
                    .windows(2)
                    .all(|pair| pair[0] < pair[1])
            })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn columns(&self) -> usize {
        self.columns
    }

    pub fn row_offsets(&self) -> &[i32] {
        &self.offsets
    }

    pub fn column_indices(&self) -> &[i32] {
        &self.indices
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Coordinate entries for the literal polynomial `x' Q x` (no implicit factor 1/2).
/// Opposite off-diagonal entries are combined.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuadraticTerms {
    pub(crate) rows: Vec<i32>,
    pub(crate) columns: Vec<i32>,
    pub(crate) values: Vec<f64>,
}
impl QuadraticTerms {
    /// Normalize literal monomials, combining symmetric pairs and duplicate entries.
    pub fn from_terms(
        num_variables: usize,
        terms: impl IntoIterator<Item = (i32, i32, f64)>,
    ) -> Result<Self> {
        count(num_variables)?;
        let terms = terms.into_iter();
        let mut entries = Vec::with_capacity(terms.size_hint().0);
        for (row, column, value) in terms {
            if row < 0
                || column < 0
                || row as usize >= num_variables
                || column as usize >= num_variables
                || !value.is_finite()
            {
                return Err(invalid(
                    "quadratic terms need valid variable indices and finite values",
                ));
            }
            entries.push(((row.min(column), row.max(column)), value));
        }

        count(entries.len())?;
        Self::from_validated_entries(entries)
    }

    // Internal normalization entry point after builder ownership, index, and
    // coefficient checks.
    pub(crate) fn from_validated_entries(entries: Vec<((i32, i32), f64)>) -> Result<Self> {
        let entries = normalize_terms(entries)?;
        let mut result = Self {
            rows: Vec::with_capacity(entries.len()),
            columns: Vec::with_capacity(entries.len()),
            values: Vec::with_capacity(entries.len()),
        };
        for ((row, column), value) in entries {
            result.rows.push(row);
            result.columns.push(column);
            result.values.push(value);
        }

        Ok(result)
    }

    /// Construct a `QuadraticTerms` instance from raw storage.
    pub fn new(
        num_variables: usize,
        rows: Vec<i32>,
        columns: Vec<i32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::validate_storage(num_variables, &rows, &columns, &values)?;
        if Self::is_canonical(&rows, &columns, &values) {
            return Ok(Self {
                rows,
                columns,
                values,
            });
        }
        Self::from_validated_entries(
            rows.into_iter()
                .zip(columns)
                .zip(values)
                .map(|((row, column), value)| ((row.min(column), row.max(column)), value))
                .collect(),
        )
    }

    /// Retain canonical upper-triangular triplets.
    pub fn from_canonical(
        num_variables: usize,
        rows: Vec<i32>,
        columns: Vec<i32>,
        values: Vec<f64>,
    ) -> Result<Self> {
        Self::validate_storage(num_variables, &rows, &columns, &values)?;
        if !Self::is_canonical(&rows, &columns, &values) {
            return Err(invalid(
                "canonical quadratic terms need ordered unique upper-triangular indices and nonzero values",
            ));
        }

        Ok(Self {
            rows,
            columns,
            values,
        })
    }

    /// Validate the storage of quadratic terms.
    fn validate_storage(
        num_variables: usize,
        rows: &[i32],
        columns: &[i32],
        values: &[f64],
    ) -> Result<()> {
        count(num_variables)?;
        count(values.len())?;
        finite(values)?;
        if rows.len() != values.len()
            || columns.len() != values.len()
            || rows
                .iter()
                .chain(columns)
                .any(|&i| i < 0 || i as usize >= num_variables)
        {
            return Err(invalid(
                "quadratic triplets must have matching lengths and valid variable indices",
            ));
        }

        Ok(())
    }

    /// Check if the quadratic terms are in canonical upper-triangular form.
    fn is_canonical(rows: &[i32], columns: &[i32], values: &[f64]) -> bool {
        !values.contains(&0.0)
            && rows.iter().zip(columns).all(|(r, c)| r <= c)
            && rows
                .iter()
                .zip(columns)
                .zip(rows.iter().zip(columns).skip(1))
                .all(|(a, b)| a < b)
    }

    pub fn row_indices(&self) -> &[i32] {
        &self.rows
    }

    pub fn column_indices(&self) -> &[i32] {
        &self.columns
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Validate the quadratic terms against the number of variables.
    pub(crate) fn validate(&self, variables: usize) -> Result<()> {
        if self
            .rows
            .iter()
            .chain(&self.columns)
            .any(|&i| i < 0 || i as usize >= variables)
        {
            Err(invalid(
                "quadratic terms were built for a different number of variables",
            ))
        } else {
            Ok(())
        }
    }
}

/// A validated sparse vector with an explicit dimension.
/// Entries are unique, increasing, finite, and nonzero.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseVector {
    dimension: usize,
    pub(crate) indices: Vec<i32>,
    pub(crate) values: Vec<f64>,
}
impl SparseVector {
    pub fn new(dimension: usize, indices: Vec<i32>, values: Vec<f64>) -> Result<Self> {
        Self::validate_storage(dimension, &indices, &values)?;
        if Self::is_canonical(&indices, &values) {
            return Ok(Self {
                dimension,
                indices,
                values,
            });
        }
        Self::from_terms(dimension, indices.into_iter().zip(values))
    }

    pub fn from_terms(
        dimension: usize,
        terms: impl IntoIterator<Item = (i32, f64)>,
    ) -> Result<Self> {
        let terms: Vec<_> = terms.into_iter().collect();
        count(dimension)?;
        count(terms.len())?;
        if terms
            .iter()
            .any(|&(i, v)| i < 0 || i as usize >= dimension || !v.is_finite())
        {
            return Err(invalid(
                "sparse vector entries must have valid indices and finite values",
            ));
        }
        let (indices, values) = normalize_terms(terms)?.into_iter().unzip();
        Ok(Self {
            dimension,
            indices,
            values,
        })
    }

    /// Validate canonical storage.
    pub fn from_canonical(dimension: usize, indices: Vec<i32>, values: Vec<f64>) -> Result<Self> {
        Self::validate_storage(dimension, &indices, &values)?;
        if !Self::is_canonical(&indices, &values) {
            return Err(invalid(
                "canonical sparse vectors need increasing unique indices and nonzero values",
            ));
        }
        Ok(Self {
            dimension,
            indices,
            values,
        })
    }

    pub fn zeros(dimension: usize) -> Result<Self> {
        Self::from_canonical(dimension, Vec::new(), Vec::new())
    }

    fn validate_storage(dimension: usize, indices: &[i32], values: &[f64]) -> Result<()> {
        count(dimension)?;
        count(values.len())?;
        if indices.len() != values.len()
            || indices.iter().any(|&i| i < 0 || i as usize >= dimension)
        {
            return Err(invalid("sparse vector storage must match its dimension"));
        }
        finite(values)
    }

    fn is_canonical(indices: &[i32], values: &[f64]) -> bool {
        !values.contains(&0.0) && indices.windows(2).all(|p| p[0] < p[1])
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    pub fn into_parts(self) -> (usize, Vec<i32>, Vec<f64>) {
        (self.dimension, self.indices, self.values)
    }

    pub(crate) fn validate_dimension(&self, dimension: usize) -> Result<()> {
        if self.dimension != dimension {
            return Err(invalid(
                "sparse vector dimension does not match the problem",
            ));
        }

        Ok(())
    }
}

/// A validated quadratic inequality.
/// Construct linear entries with `SparseVector`.
#[derive(Clone, Debug)]
pub struct QuadraticConstraint {
    pub(crate) quadratic: QuadraticTerms,
    pub(crate) linear: SparseVector,
    pub(crate) sense: ConstraintSense,
    pub(crate) rhs: f64,
}
impl QuadraticConstraint {
    pub fn new(
        quadratic: QuadraticTerms,
        linear: SparseVector,
        sense: ConstraintSense,
        rhs: f64,
    ) -> Result<Self> {
        let constraint = Self {
            quadratic,
            linear,
            sense,
            rhs,
        };
        constraint.validate(constraint.linear.dimension())?;
        Ok(constraint)
    }

    pub fn quadratic(&self) -> &QuadraticTerms {
        &self.quadratic
    }

    pub fn linear(&self) -> &SparseVector {
        &self.linear
    }

    pub fn sense(&self) -> ConstraintSense {
        self.sense
    }

    pub fn rhs(&self) -> f64 {
        self.rhs
    }

    pub fn into_parts(self) -> (QuadraticTerms, SparseVector, ConstraintSense, f64) {
        (self.quadratic, self.linear, self.sense, self.rhs)
    }

    pub(crate) fn validate(&self, variables: usize) -> Result<()> {
        self.quadratic.validate(variables)?;
        self.linear.validate_dimension(variables)?;
        if self.quadratic.values.is_empty()
            || self.sense == ConstraintSense::Equal
            || !self.rhs.is_finite()
        {
            return Err(invalid(
                "quadratic constraints need nonzero quadratic terms, a finite rhs, and <= or >= sense",
            ));
        }

        Ok(())
    }
}

/// A validated, owned ranged linear model.
/// Setters preserve dimensions and fail atomically.
/// Binary bounds are intersected with [0, 1] during construction.
#[derive(Clone, Debug, PartialEq)]
pub struct ProblemData {
    pub(crate) matrix: CsrMatrix,
    pub(crate) objective: Vec<f64>,
    pub(crate) objective_sense: ObjectiveSense,
    pub(crate) objective_offset: f64,
    pub(crate) variable_bounds: Vec<Bounds>,
    pub(crate) constraint_bounds: Vec<Bounds>,
    pub(crate) variable_types: Vec<VariableType>,
}
impl ProblemData {
    /// Construct a minimization problem with zero objective offset.
    pub fn new(
        matrix: CsrMatrix,
        objective: Vec<f64>,
        mut variable_bounds: Vec<Bounds>,
        constraint_bounds: Vec<Bounds>,
        variable_types: Vec<VariableType>,
    ) -> Result<Self> {
        let n = matrix.columns;
        if n == 0
            || objective.len() != n
            || variable_bounds.len() != n
            || variable_types.len() != n
            || constraint_bounds.len() != matrix.rows
        {
            return Err(invalid(
                "model dimensions do not match matrix dimensions, or no variables exist",
            ));
        }
        finite(&objective)?;
        for (bounds, &kind) in variable_bounds.iter_mut().zip(&variable_types) {
            *bounds = crate::Variable {
                bounds: *bounds,
                kind,
            }
            .validate()?
            .bounds;
        }
        for &bounds in &constraint_bounds {
            bounds.validate()?;
        }

        Ok(Self {
            matrix,
            objective,
            objective_sense: ObjectiveSense::Minimize,
            objective_offset: 0.0,
            variable_bounds,
            constraint_bounds,
            variable_types,
        })
    }

    /// Replaces each constraint that has no limits with the empty constraint `0 <= 1`.
    ///
    /// The positions of the constraints do not change.
    pub(crate) fn replace_constraints_without_limits(&mut self) {
        let CsrMatrix {
            offsets,
            indices,
            values,
            ..
        } = &mut self.matrix;
        let (mut start, mut write) = (0, 0);
        for (row, bounds) in self.constraint_bounds.iter_mut().enumerate() {
            let end = offsets[row + 1] as usize;
            if *bounds == Bounds::FREE {
                bounds.upper = 1.0;
            } else {
                indices.copy_within(start..end, write);
                values.copy_within(start..end, write);
                write += end - start;
            }
            offsets[row + 1] = write as i32; // The initial number of nonzeros is an `i32`.
            start = end;
        }
        indices.truncate(write);
        values.truncate(write);
    }

    pub fn matrix(&self) -> &CsrMatrix {
        &self.matrix
    }

    pub fn objective(&self) -> &[f64] {
        &self.objective
    }

    pub fn objective_sense(&self) -> ObjectiveSense {
        self.objective_sense
    }

    pub fn objective_offset(&self) -> f64 {
        self.objective_offset
    }

    pub fn variable_bounds(&self) -> &[Bounds] {
        &self.variable_bounds
    }

    pub fn constraint_bounds(&self) -> &[Bounds] {
        &self.constraint_bounds
    }

    pub fn variable_types(&self) -> &[VariableType] {
        &self.variable_types
    }

    /// Replace a matrix with the same shape. Row identities may change.
    pub fn set_matrix(&mut self, matrix: CsrMatrix) -> Result<()> {
        if matrix.rows != self.matrix.rows || matrix.columns != self.matrix.columns {
            return Err(invalid("replacement matrix must have the same dimensions"));
        }
        self.matrix = matrix;

        Ok(())
    }

    pub fn set_objective_coefficients(&mut self, coefficients: Vec<f64>) -> Result<()> {
        if coefficients.len() != self.matrix.columns {
            return Err(invalid("objective dimension does not match the problem"));
        }
        finite(&coefficients)?;
        self.objective = coefficients;
        Ok(())
    }

    pub fn set_objective_coefficient(&mut self, index: usize, value: f64) -> Result<()> {
        finite(&[value])?;
        *self
            .objective
            .get_mut(index)
            .ok_or_else(|| invalid("variable index out of range"))? = value;
        Ok(())
    }

    pub fn set_objective_sense(&mut self, sense: ObjectiveSense) {
        self.objective_sense = sense;
    }

    pub fn set_objective_offset(&mut self, offset: f64) -> Result<()> {
        finite(&[offset])?;
        self.objective_offset = offset;

        Ok(())
    }

    pub fn set_variable(&mut self, index: usize, specification: crate::Variable) -> Result<()> {
        if index >= self.matrix.columns {
            return Err(invalid("variable index out of range"));
        }
        let specification = specification.validate()?;
        self.variable_bounds[index] = specification.bounds;
        self.variable_types[index] = specification.kind;
        Ok(())
    }

    pub fn set_variable_bounds(&mut self, index: usize, bounds: Bounds) -> Result<()> {
        let kind = *self
            .variable_types
            .get(index)
            .ok_or_else(|| invalid("variable index out of range"))?;
        self.set_variable(index, crate::Variable { bounds, kind })
    }

    pub fn set_constraint_bounds(&mut self, row: usize, bounds: Bounds) -> Result<()> {
        bounds.validate()?;
        *self
            .constraint_bounds
            .get_mut(row)
            .ok_or_else(|| invalid("linear row index out of range"))? = bounds;

        Ok(())
    }
}

pub(crate) fn finite(values: &[f64]) -> Result<()> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(invalid("coefficients and offsets must be finite"))
    }
}

pub(crate) fn normalize_terms<K: Copy + Ord>(mut terms: Vec<(K, f64)>) -> Result<Vec<(K, f64)>> {
    let length = normalize_slice(&mut terms)?;
    terms.truncate(length);

    Ok(terms)
}

pub(crate) fn normalize_slice<K: Copy + Ord>(terms: &mut [(K, f64)]) -> Result<usize> {
    if !terms.windows(2).all(|pair| pair[0].0 <= pair[1].0) {
        if terms.windows(2).all(|pair| pair[0].0 >= pair[1].0) {
            terms.reverse();
            let mut start = 0;
            while start < terms.len() {
                let mut end = start + 1;
                while end < terms.len() && terms[end].0 == terms[start].0 {
                    end += 1;
                }
                terms[start..end].reverse();
                start = end;
            }
        } else {
            terms.sort_by_key(|entry| entry.0);
        }
    }

    let mut write = 0;
    let mut read = 0;
    while read < terms.len() {
        let (key, mut value) = terms[read];
        read += 1;
        while read < terms.len() && terms[read].0 == key {
            value += terms[read].1;
            read += 1;
        }
        if !value.is_finite() {
            return Err(invalid("coefficient sum overflow"));
        }
        if value != 0.0 {
            terms[write] = (key, value);
            write += 1;
        }
    }

    Ok(write)
}
