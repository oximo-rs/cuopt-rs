//! Unit tests for model construction, validation, and native-facing behavior.

pub(crate) mod native_mock;
mod stubs;

use crate::*;

#[test]
fn noncanonical_csr_compacts_all_original_allocations_and_keeps_empty_rows() {
    let offsets = vec![0, 5, 5, 9, 9];
    let indices = vec![2, 0, 2, 1, 1, 0, 0, 1, 2];
    let values = vec![3.0, 2.0, -3.0, 4.0, -4.0, 1.0, -1.0, 0.0, 7.0];
    let pointers = (offsets.as_ptr(), indices.as_ptr(), values.as_ptr());
    let matrix = CsrMatrix::new(4, 3, offsets, indices, values).unwrap();
    assert_eq!(
        (
            matrix.row_offsets().as_ptr(),
            matrix.column_indices().as_ptr(),
            matrix.values().as_ptr()
        ),
        pointers
    );
    assert_eq!(matrix.row_offsets(), [0, 1, 1, 2, 2]);
    assert_eq!(matrix.column_indices(), [0, 2]);
    assert_eq!(matrix.values(), [2.0, 7.0]);
}

#[test]
fn ranged_relations_keep_one_row_and_validate_shifts_atomically() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let q = model.add_constraint((x * x).leq(9.0)).unwrap();
    let row = model
        .add_constraint((2.0 * x + 3.0).between(1.0, 7.0))
        .unwrap();
    let data = model.to_data().unwrap();
    assert_eq!(data.linear().matrix().rows(), 1);
    assert_eq!(data.linear().constraint_bounds(), [Bounds::new(-2.0, 4.0)]);
    assert_eq!(data.mapping().unwrap().native_row(row).unwrap(), 0);
    assert_eq!(data.mapping().unwrap().native_row(q).unwrap(), 1);

    for relation in [
        x.between(2.0, 1.0),
        x.between(f64::NAN, 1.0),
        (x + f64::MAX).between(-f64::MAX, 0.0),
    ] {
        assert!(model.set_constraint(row, relation).is_err());
    }
    assert_eq!(model.to_data().unwrap().linear(), data.linear());

    model
        .set_constraint(row, x.between(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    assert_eq!(
        model.to_data().unwrap().linear().constraint_bounds(),
        [Bounds::FREE]
    );
}

#[test]
fn problem_data_is_validated_on_construction_and_numeric_edits_are_atomic() {
    let matrix = CsrMatrix::new(0, 1, vec![0], vec![], vec![]).unwrap();
    assert!(
        ProblemData::new(
            matrix.clone(),
            vec![],
            vec![Bounds::BINARY],
            vec![],
            vec![VariableType::Binary]
        )
        .is_err()
    );
    assert!(
        ProblemData::new(
            matrix.clone(),
            vec![1.0],
            vec![Bounds::new(f64::NAN, 1.0)],
            vec![],
            vec![VariableType::Binary]
        )
        .is_err()
    );
    assert!(
        ProblemData::new(
            matrix.clone(),
            vec![1.0],
            vec![Bounds::BINARY],
            vec![Bounds::FREE],
            vec![VariableType::Binary]
        )
        .is_err()
    );

    let mut data = ProblemData::new(
        matrix,
        vec![1.0],
        vec![Bounds::new(-5.0, 2.0)],
        vec![],
        vec![VariableType::Binary],
    )
    .unwrap();
    assert_eq!(data.variable_bounds(), [Bounds::BINARY]);

    let before = data.clone();
    assert!(data.set_variable_bounds(0, Bounds::new(2.0, 3.0)).is_err());
    assert!(
        data.set_variable(0, Variable::semicontinuous(1.0, f64::INFINITY))
            .is_err()
    );
    assert!(data.set_objective_coefficients(vec![f64::NAN]).is_err());
    assert!(data.set_objective_offset(f64::INFINITY).is_err());
    assert!(
        data.set_matrix(CsrMatrix::new(0, 2, vec![0], vec![], vec![]).unwrap())
            .is_err()
    );
    assert_eq!(data, before);
    data.set_variable(0, Variable::continuous().bounds(-2.0, 3.0))
        .unwrap();
    assert_eq!(data.variable_types(), [VariableType::Continuous]);
    assert_eq!(data.variable_bounds(), [Bounds::new(-2.0, 3.0)]);
}

#[test]
fn csr_rejects_malformed_storage_and_normalizes_duplicates() {
    for offsets in [vec![], vec![1, 1], vec![0, -1], vec![0, 2]] {
        assert!(CsrMatrix::new(1, 2, offsets, vec![0], vec![1.0]).is_err());
    }
    assert!(CsrMatrix::new(1, 2, vec![0, 1], vec![2], vec![1.0]).is_err());
    assert!(CsrMatrix::new(1, 2, vec![0, 1], vec![0], vec![f64::NAN]).is_err());
    assert!(CsrMatrix::new(1, 2, vec![0, 2], vec![0, 0], vec![f64::MAX, f64::MAX]).is_err());
    assert!(CsrMatrix::new(usize::MAX, 0, vec![], vec![], vec![]).is_err());

    let matrix = CsrMatrix::new(
        2,
        2,
        vec![0, 4, 4],
        vec![1, 0, 1, 0],
        vec![3.0, 2.0, -1.0, -2.0],
    )
    .unwrap();
    assert_eq!(matrix.row_offsets(), &[0, 1, 1]);
    assert_eq!(matrix.column_indices(), &[1]);
    assert_eq!(matrix.values(), &[2.0]);
    assert!(CsrMatrix::new(0, 2, vec![0], vec![], vec![]).is_ok());
}

#[test]
fn algebraic_linear_compilation_preserves_order_constants_and_bounds() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::binary()).unwrap();
    let y = model
        .add_variable(Variable::continuous().bounds(-2.0, 10.0))
        .unwrap();
    model.maximize(2.0 * x + y + x - x + 7.0).unwrap();
    model.add_constraint((2.0 * x + y + 3.0).leq(9.0)).unwrap();
    model.add_constraint((y - x).geq(1.0)).unwrap();
    model.add_constraint(x.eq(1.0)).unwrap();

    let data = model.to_data().unwrap().linear;
    assert_eq!(data.objective, [2.0, 1.0]);
    assert_eq!(data.objective_offset, 7.0);
    assert_eq!(data.objective_sense, ObjectiveSense::Maximize);
    assert_eq!(
        data.variable_bounds,
        [Bounds::BINARY, Bounds::new(-2.0, 10.0)]
    );
    assert_eq!(data.matrix.row_offsets(), &[0, 2, 4, 5]);
    assert_eq!(data.matrix.column_indices(), &[0, 1, 0, 1, 0]);
    assert_eq!(data.matrix.values(), &[2.0, 1.0, -1.0, 1.0, 1.0]);
    assert_eq!(
        data.constraint_bounds,
        [
            Bounds::new(f64::NEG_INFINITY, 6.0),
            Bounds::new(1.0, f64::INFINITY),
            Bounds::new(1.0, 1.0)
        ]
    );
}

#[test]
fn quadratic_products_use_literal_polynomial_coefficients() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let y = model.add_variable(Variable::continuous()).unwrap();
    model
        .minimize((x + 2.0) * (y - 3.0) + x * y + y * x + 2.0 * x * x)
        .unwrap();
    model.add_constraint((x * x + y).leq(4.0)).unwrap();
    model.add_constraint(x.geq(1.0)).unwrap();

    let data = model.to_data().unwrap();
    assert_eq!(data.linear.objective, [-3.0, 2.0]);
    assert_eq!(data.linear.objective_offset, -6.0);
    assert_eq!(data.quadratic_objective.row_indices(), &[0, 0]);
    assert_eq!(data.quadratic_objective.column_indices(), &[0, 1]);
    assert_eq!(data.quadratic_objective.values(), &[2.0, 3.0]);
    assert_eq!(data.linear.matrix.rows(), 1);
    assert_eq!(data.quadratic_constraints.len(), 1);
    assert_eq!(data.quadratic_constraints[0].linear().indices(), [1]);
    assert_eq!(data.quadratic_constraints[0].rhs, 4.0);
    assert!(model.add_constraint((x * x).eq(2.0)).is_err());
    assert!(model.add_constraint((x * x - x * x + x).eq(2.0)).is_ok());
}

#[test]
fn model_rejects_foreign_handles_even_if_their_coefficient_is_zero() {
    let mut a = Model::new();
    let mut b = Model::new();
    let x = a.add_variable(Variable::continuous()).unwrap();
    let y = b.add_variable(Variable::continuous()).unwrap();
    assert!(a.minimize(x + 0.0 * y).is_err());
    assert!(a.minimize(x * y).is_err());
    assert!(a.add_constraint(y.leq(x)).is_err());
    assert!(a.set_variable_bounds(y, Bounds::BINARY).is_err());
    assert!(a.minimize(f64::MAX * x + f64::MAX * x).is_err());
    assert!(a.minimize(f64::INFINITY * x).is_err());

    let foreign = b.add_constraint(y.leq(2.0)).unwrap();
    assert!(a.set_constraint(foreign, x.leq(2.0)).is_err());
}

#[test]
fn validation_rejects_nan_and_inverted_binary_or_semicontinuous_bounds() {
    let mut model = Model::new();
    assert!(
        model
            .add_variable(Variable::binary().bounds(f64::NAN, 1.0))
            .is_err()
    );
    assert!(
        model
            .add_variable(Variable::binary().bounds(2.0, 3.0))
            .is_err()
    );
    assert!(
        model
            .add_variable(Variable::semicontinuous(1.0, f64::INFINITY))
            .is_err()
    );

    let x = model
        .add_variable(Variable::binary().bounds(-10.0, 2.0))
        .unwrap();
    assert_eq!(
        model.to_data().unwrap().linear.variable_bounds,
        [Bounds::BINARY]
    );
    model.set_variable_bounds(x, Bounds::new(1.0, 1.0)).unwrap();
    assert_eq!(
        model.to_data().unwrap().linear.variable_bounds,
        [Bounds::new(1.0, 1.0)]
    );

    let mut data = model.to_data().unwrap().linear;
    let unchanged = data.clone();
    assert!(data.set_constraint_bounds(0, Bounds::FREE).is_err());
    assert!(data.set_objective_coefficient(0, f64::INFINITY).is_err());
    assert_eq!(data, unchanged);
    assert!(Model::new().to_data().is_err());
}

#[test]
fn compiled_data_is_a_snapshot_and_edits_preserve_handle_indices() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let constraint = model.add_constraint(x.leq(2.0)).unwrap();
    let original = model.to_data().unwrap();
    model.add_variable(Variable::integer()).unwrap();
    model.set_constraint(constraint, x.leq(3.0)).unwrap();
    assert_eq!(original.linear.matrix.columns(), 1);
    assert_eq!(original.linear.constraint_bounds[0].upper, 2.0);
    assert_eq!(
        model.to_data().unwrap().linear.constraint_bounds[0].upper,
        3.0
    );
}

#[test]
fn quadratic_triplets_validate_and_combine_symmetric_entries() {
    let terms = QuadraticTerms::new(2, vec![1, 0, 0], vec![0, 1, 0], vec![1.0, 2.0, 4.0]).unwrap();
    assert_eq!(terms.row_indices(), &[0, 0]);
    assert_eq!(terms.column_indices(), &[0, 1]);
    assert_eq!(terms.values(), &[4.0, 3.0]);
    assert!(QuadraticTerms::new(2, vec![2], vec![0], vec![1.0]).is_err());
    assert!(QuadraticTerms::new(2, vec![], vec![0], vec![1.0]).is_err());
}

#[test]
fn canonical_csr_reuses_buffers_and_rejects_noncanonical_rows() {
    let offsets = vec![0, 2, 3];
    let indices = vec![0, 2, 1];
    let values = vec![1.0, 2.0, 3.0];
    let pointers = (offsets.as_ptr(), indices.as_ptr(), values.as_ptr());
    let matrix = CsrMatrix::from_canonical(2, 3, offsets, indices, values).unwrap();
    assert_eq!(
        (
            matrix.row_offsets().as_ptr(),
            matrix.column_indices().as_ptr(),
            matrix.values().as_ptr()
        ),
        pointers
    );
    assert!(CsrMatrix::from_canonical(1, 2, vec![0, 2], vec![1, 0], vec![1.0, 1.0]).is_err());
    assert!(CsrMatrix::from_canonical(1, 2, vec![0, 2], vec![0, 0], vec![1.0, 1.0]).is_err());
    assert!(CsrMatrix::from_canonical(1, 2, vec![0, 1], vec![0], vec![0.0]).is_err());
}

#[test]
fn compilation_maps_follow_row_kind_edits_and_reject_foreign_or_new_handles() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let q = model.add_constraint((x * x).leq(4.0)).unwrap();
    let l = model.add_constraint(x.geq(1.0)).unwrap();

    let first = model.to_data().unwrap();
    let map = first.mapping.unwrap();
    assert_eq!(map.native_row(q).unwrap(), 1);
    assert_eq!(map.native_row(l).unwrap(), 0);

    model.set_constraint(q, x.leq(3.0)).unwrap();
    model.set_constraint(l, (x * x).leq(4.0)).unwrap();
    let map2 = model.to_data().unwrap().mapping.unwrap();
    assert_eq!(map2.native_row(q).unwrap(), 0);
    assert_eq!(map2.native_row(l).unwrap(), 1);
    assert_eq!(map.native_row(q).unwrap(), 1);

    let new = model.add_constraint(x.leq(2.0)).unwrap();
    assert!(map.native_row(new).is_err());

    let mut foreign = Model::new();
    let y = foreign.add_variable(Variable::continuous()).unwrap();
    assert!(
        map.native_row(foreign.add_constraint(y.geq(0.0)).unwrap())
            .is_err()
    );
}

#[test]
fn bulk_expressions_borrowed_operators_and_atomic_batches() {
    let mut model = Model::new();
    let variables = model.add_variables([Variable::continuous(); 3]).unwrap();
    let [x, y, z] = variables[..] else {
        unreachable!()
    };
    let linear = LinearExpr::from_terms([(x, 2.0), (y, 3.0)]);
    let sum: LinearExpr = variables.iter().copied().sum();
    let mut quadratic = QuadraticExpr::with_capacity(3, 2);
    quadratic.extend([(x, x, 1.0), (y, z, 2.0)]);
    model.minimize(&quadratic + &linear * &sum).unwrap();
    let data = model.to_data().unwrap();
    assert_eq!(
        data.quadratic_objective.values(),
        &[3.0, 5.0, 2.0, 3.0, 5.0]
    );

    let before = model.num_variables();
    assert!(
        model
            .add_variables([Variable::continuous(), Variable::binary().bounds(2.0, 3.0)])
            .is_err()
    );
    assert_eq!(model.num_variables(), before);

    let mut other = Model::new();
    let foreign = other.add_variable(Variable::continuous()).unwrap();
    assert!(
        model
            .add_constraints([x.geq(1.0), foreign.leq(2.0)])
            .is_err()
    );
    assert_eq!(model.num_constraints(), 0);
    assert_eq!(
        model.add_constraints([x.geq(1.0), y.leq(z)]).unwrap().len(),
        2
    );
}

#[test]
fn cones_lift_affine_coordinates_enforce_domain_and_fail_atomically() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let t = model
        .add_variable(Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY))
        .unwrap();
    let cone = model.add_second_order_cone([x], t).unwrap();
    assert!(cone.auxiliary_variables.is_empty());
    assert_eq!(cone.linking_constraints.len(), 1);

    let data = model.to_data().unwrap();
    assert_eq!(data.quadratic_constraints.len(), 1);
    assert_eq!(
        data.linear.constraint_bounds[0],
        Bounds::new(0.0, f64::INFINITY)
    );

    let affine = model.add_second_order_cone([x + 1.0], t + 2.0).unwrap();
    assert_eq!(affine.auxiliary_variables.len(), 2);
    assert_eq!(affine.linking_constraints.len(), 3);

    let mut other = Model::new();
    let y = other.add_variable(Variable::continuous()).unwrap();
    let counts = (model.num_variables(), model.num_constraints());
    assert!(model.add_second_order_cone([x + y], t).is_err());
    assert!(model.add_second_order_cone([f64::INFINITY * x], t).is_err());
    assert_eq!((model.num_variables(), model.num_constraints()), counts);
}

#[test]
fn cone_domain_survives_variable_bounds_edits() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let t = model.add_variable(Variable::continuous()).unwrap();
    let cone = model.add_second_order_cone([x], t).unwrap();
    assert_eq!(cone.linking_constraints.len(), 1);

    model
        .set_variable_bounds(t, Bounds::new(-2.0, 2.0))
        .unwrap();
    let data = model.to_data().unwrap();
    assert_eq!(data.linear().constraint_bounds, [Bounds::NONNEGATIVE]);
    assert_eq!(data.linear().matrix.column_indices(), [t.index() as i32]);
}

#[test]
fn structural_edits_detach_builder_mappings() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let row = model.add_constraint(x.geq(1.0)).unwrap();
    let mut data = model.to_data().unwrap();
    let snapshot = data.clone();
    assert_eq!(snapshot.mapping().unwrap().native_row(row).unwrap(), 0);

    data.linear_mut().constraint_bounds[0] = Bounds::FREE;
    assert!(data.mapping().is_none());
    assert!(snapshot.mapping().is_some());

    let mut data = snapshot.clone();
    data.set_quadratic_objective(QuadraticTerms::new(1, vec![0], vec![0], vec![1.0]).unwrap())
        .unwrap();
    assert!(data.mapping().is_some());

    data.quadratic_constraints_mut().clear();
    assert!(data.mapping().is_none());
}

#[test]
fn canonical_quadratic_storage_is_reused_and_checked() {
    let rows = vec![0, 0, 1];
    let columns = vec![0, 1, 1];
    let values = vec![1.0, 2.0, 3.0];
    let pointers = (rows.as_ptr(), columns.as_ptr(), values.as_ptr());
    let terms = QuadraticTerms::from_canonical(2, rows, columns, values).unwrap();
    assert_eq!(
        pointers,
        (
            terms.row_indices().as_ptr(),
            terms.column_indices().as_ptr(),
            terms.values().as_ptr()
        )
    );

    let rows = vec![0, 1];
    let columns = vec![0, 1];
    let values = vec![1.0, 2.0];
    let pointer = values.as_ptr();
    assert_eq!(
        QuadraticTerms::new(2, rows, columns, values)
            .unwrap()
            .values()
            .as_ptr(),
        pointer
    );

    for (rows, columns, values) in [
        (vec![1], vec![0], vec![1.0]),
        (vec![0, 0], vec![1, 0], vec![1.0, 1.0]),
        (vec![0, 0], vec![1, 1], vec![1.0, 1.0]),
        (vec![0], vec![0], vec![0.0]),
        (vec![0], vec![0], vec![f64::INFINITY]),
    ] {
        assert!(QuadraticTerms::from_canonical(2, rows, columns, values).is_err());
    }
}

#[test]
fn sparse_normalization_matches_a_tree_reference() {
    use std::collections::BTreeMap;
    let mut seed = 123456789_u64;
    for length in [0, 1, 15, 128, 1024] {
        let mut expected = BTreeMap::<(i32, i32), f64>::new();
        let (mut rows, mut columns, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..length {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let row = (seed % 16) as i32;
            let column = ((seed >> 16) % 16) as i32;
            let value = ((seed >> 32) % 11) as f64 - 5.0;
            rows.push(row);
            columns.push(column);
            values.push(value);
            *expected
                .entry((row.min(column), row.max(column)))
                .or_default() += value;
        }

        expected.retain(|_, v| *v != 0.0);
        let terms = QuadraticTerms::new(16, rows, columns.clone(), values.clone()).unwrap();
        let actual: BTreeMap<_, _> = terms
            .row_indices()
            .iter()
            .zip(terms.column_indices())
            .zip(terms.values())
            .map(|((&r, &c), &v)| ((r, c), v))
            .collect();
        assert_eq!(actual, expected);

        let mut expected = BTreeMap::<i32, f64>::new();
        for (&column, &value) in columns.iter().zip(&values) {
            *expected.entry(column).or_default() += value;
        }
        expected.retain(|_, v| *v != 0.0);
        let matrix = CsrMatrix::new(1, 16, vec![0, length], columns, values).unwrap();
        assert_eq!(
            matrix
                .column_indices()
                .iter()
                .copied()
                .zip(matrix.values().iter().copied())
                .collect::<BTreeMap<_, _>>(),
            expected
        );
    }
}

#[test]
fn zero_products_preserve_ownership_and_nonfinite_validation() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::continuous()).unwrap();
    let mut foreign = Model::new();
    let y = foreign.add_variable(Variable::continuous()).unwrap();
    assert!(
        model
            .minimize(LinearExpr::from(y) * LinearExpr::from(0.0))
            .is_err()
    );
    assert!(
        model
            .minimize(LinearExpr::from(0.0) * LinearExpr::from(y))
            .is_err()
    );
    assert!(
        model
            .minimize((f64::INFINITY * x) * LinearExpr::from(0.0))
            .is_err()
    );
    assert!(
        model
            .minimize(LinearExpr::from(0.0) * (f64::INFINITY * x))
            .is_err()
    );
}

#[test]
fn descending_duplicate_runs_preserve_summation_order() {
    let rows = vec![1, 1, 1, 0];
    let columns = rows.clone();
    let values = vec![1e16, -1e16, 1.0, 2.0];
    let terms = QuadraticTerms::new(2, rows, columns.clone(), values.clone()).unwrap();
    assert_eq!(terms.values(), [2.0, 1.0]);

    let matrix = CsrMatrix::new(1, 2, vec![0, 4], columns, values).unwrap();
    assert_eq!(matrix.values(), [2.0, 1.0]);
}

#[test]
fn sparse_vectors_normalize_duplicates_and_validate_their_dimension() {
    let vector = SparseVector::new(3, vec![2, 0, 2, 1], vec![1.0, 2.0, -1.0, 0.0]).unwrap();
    assert_eq!(vector.indices(), [0]);
    assert_eq!(vector.values(), [2.0]);
    assert_eq!(vector.dimension(), 3);
    assert!(SparseVector::new(1, vec![0], vec![]).is_err());
    assert!(SparseVector::new(1, vec![1], vec![1.0]).is_err());
    assert!(SparseVector::new(1, vec![0], vec![f64::NAN]).is_err());
    assert!(SparseVector::new(1, vec![0, 0], vec![f64::MAX; 2]).is_err());
    assert!(SparseVector::from_canonical(1, vec![0, 0], vec![1.0, 1.0]).is_err());
    assert!(SparseVector::from_canonical(1, vec![0], vec![0.0]).is_err());

    let (indices, values) = (vec![0, 2], vec![1.0, 3.0]);
    let pointers = (indices.as_ptr(), values.as_ptr());
    let canonical = SparseVector::from_canonical(3, indices, values).unwrap();
    assert_eq!(
        (canonical.indices().as_ptr(), canonical.values().as_ptr()),
        pointers
    );

    let terms = QuadraticTerms::from_terms(1, [(0, 0, 1.0)]).unwrap();
    assert!(
        QuadraticConstraint::new(
            terms.clone(),
            SparseVector::zeros(0).unwrap(),
            ConstraintSense::LessEqual,
            1.0
        )
        .is_err()
    );
    assert!(
        QuadraticConstraint::new(
            terms.clone(),
            SparseVector::zeros(1).unwrap(),
            ConstraintSense::Equal,
            1.0
        )
        .is_err()
    );

    let constraint = QuadraticConstraint::new(
        terms,
        SparseVector::zeros(2).unwrap(),
        ConstraintSense::LessEqual,
        1.0,
    )
    .unwrap();
    assert!(constraint.validate(1).is_err());
}

#[test]
fn targeted_compiled_edits_preserve_mappings_and_fail_atomically() {
    let mut model = Model::new();
    let x = model.add_variable(Variable::binary()).unwrap();
    let q = model.add_constraint((x * x).leq(4.0)).unwrap();
    let l = model.add_constraint(x.geq(0.0)).unwrap();
    let mut data = model.into_data().unwrap();
    let original = data.mapping.clone().unwrap();
    data.set_objective_coefficients(vec![2.0]).unwrap();
    data.set_objective_coefficient(x, 3.0).unwrap();
    data.set_objective_offset(7.0).unwrap();
    data.set_objective_sense(ObjectiveSense::Maximize);
    data.set_variable_bounds(x, Bounds::new(-1.0, 2.0)).unwrap();
    data.set_constraint_bounds(l, Bounds::new(0.5, 1.0))
        .unwrap();
    data.set_quadratic_constraint(
        q,
        QuadraticConstraint::new(
            QuadraticTerms::from_terms(1, [(0, 0, 2.0)]).unwrap(),
            SparseVector::zeros(1).unwrap(),
            ConstraintSense::LessEqual,
            3.0,
        )
        .unwrap(),
    )
    .unwrap();
    assert!(std::sync::Arc::ptr_eq(
        &original,
        data.mapping.as_ref().unwrap()
    ));
    assert_eq!(data.linear().variable_bounds, [Bounds::BINARY]);
    assert_eq!(data.linear().objective, [3.0]);
    assert_eq!(data.linear().constraint_bounds, [Bounds::new(0.5, 1.0)]);
    assert_eq!(data.quadratic_constraints()[0].rhs(), 3.0);

    let mut foreign = Model::new();
    let other = foreign.add_variable(Variable::continuous()).unwrap();
    assert!(data.set_objective_coefficient(other, 1.0).is_err());
    assert!(data.set_objective_coefficients(vec![]).is_err());
    assert!(data.set_objective_coefficient(x, f64::NAN).is_err());
    assert!(data.set_objective_offset(f64::INFINITY).is_err());
    assert!(data.set_variable_bounds(x, Bounds::new(2.0, 3.0)).is_err());
    assert!(data.set_constraint_bounds(q, Bounds::FREE).is_err());
    assert_eq!(data.linear().objective, [3.0]);
    assert_eq!(data.linear().objective_offset, 7.0);
    assert_eq!(data.linear().variable_bounds, [Bounds::BINARY]);
    assert_eq!(data.mapping().unwrap().native_row(l).unwrap(), 0);
    assert_eq!(data.mapping().unwrap().native_row(q).unwrap(), 1);

    let context = native_mock::context();
    let mut linear_data = CompiledModelData::new(data.linear().clone());
    linear_data.set_objective_coefficient_at(0, 4.0).unwrap();
    linear_data
        .set_variable_bounds_at(0, Bounds::BINARY)
        .unwrap();
    linear_data
        .set_constraint_bounds_at(0, Bounds::FREE)
        .unwrap();
    assert!(linear_data.compile(&context).is_ok());
}

#[test]
fn cones_keep_distinct_coordinates_and_rotated_cones_stay_compact() {
    let mut model = Model::new();
    let vars = model.add_variables([Variable::continuous(); 3]).unwrap();
    let [x, u, v] = vars[..] else { unreachable!() };
    let repeated = model.add_second_order_cone([x, x], v).unwrap();
    assert_eq!(repeated.auxiliary_variables.len(), 1);

    let alias = model.add_second_order_cone([x], x).unwrap();
    assert_eq!(alias.auxiliary_variables.len(), 1);

    let rotated = model.add_rotated_second_order_cone([x], u, v).unwrap();
    assert!(rotated.auxiliary_variables.is_empty());
    assert_eq!(rotated.linking_constraints.len(), 2);

    let same_heads = model.add_rotated_second_order_cone([x], u, u).unwrap();
    assert_eq!(same_heads.auxiliary_variables.len(), 1);

    let counts = (model.num_variables(), model.num_constraints());
    let mut foreign = Model::new();
    let other = foreign.add_variable(Variable::continuous()).unwrap();
    assert!(model.add_rotated_second_order_cone([x], u, other).is_err());
    assert_eq!((model.num_variables(), model.num_constraints()), counts);

    let data = model.into_data().unwrap();
    for q in data.quadratic_constraints() {
        assert_eq!(
            q.quadratic().values().iter().filter(|&&v| v == 1.0).count(),
            if q.quadratic().values().len() == 3 {
                2
            } else {
                1
            }
        );
    }
}
