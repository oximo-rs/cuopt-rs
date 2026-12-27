# How to use cuopt-rs

This page continues the [quick start](README.md#quick-start). The examples use its `model`, `options`, `cuopt` and `problem`. All the types are in `cuopt_rs`.

- [Write a model](#write-a-model)
- [Read the results](#read-the-results)
- [Options, starting points and callbacks](#options-starting-points-and-callbacks)
- [Change a model and solve it again](#change-a-model-and-solve-it-again)
- [Quadratic problems and cones](#quadratic-problems-and-cones)
- [Matrices and MPS files](#matrices-and-mps-files)

## Write a model

**By default, the lower limit of a variable is 0.** If a variable can be negative, set its limits.

| Variable | Values |
|---|---|
| `Variable::continuous()` | 0 or more |
| `Variable::continuous().bounds(f64::NEG_INFINITY, f64::INFINITY)` | All |
| `Variable::integer().bounds(0.0, 10.0)` | Integers from 0 to 10 |
| `Variable::binary()` | 0 or 1 |
| `Variable::semicontinuous(2.0, 8.0)` | 0, or from 2 to 8 |

```rust,ignore
model.add_constraint((x + 2.0 * y).leq(4.0))?;
model.add_constraint(x.geq(y))?;
model.add_constraint((x - y).eq(1.0))?;
model.add_constraint((x + y).between(1.0, 3.0))?;
```

For many variables, use `add_variables` and a sum:

```rust,ignore
let costs = [3.0, 1.0, 2.0];
let items = model.add_variables([Variable::binary(); 3])?;
let count: LinearExpr = items.iter().sum();
model.add_constraint(count.leq(2.0))?;
model.minimize(LinearExpr::from_terms(items.iter().copied().zip(costs)))?;
```

## Read the results

Always examine the status first. An infeasible problem is not an `Error`.

| To get | Use |
|---|---|
| The reason why the solver stopped | `solution.termination_status()` |
| The value of a variable | `solution.feasible_primal()`, then `point.value(x)?` |
| The objective value | `solution.objective_value()` |
| The dual value of a constraint | `solution.constraint_dual(row)?` |
| The reduced costs | `solution.reduced_costs()?`, then `costs[x.index()]` |
| The gap and the bound of a MIP | `solution.mip_gap()` and `solution.solution_bound()` |

For the dual values and the reduced costs, the error tells why there is no value. The other values are an `Option`: they are `None` if cuOpt did not calculate them.

By default, a solve copies only the values of the variables. For the dual values and the reduced costs, use `solve_with_snapshot` with `SnapshotOptions::ALL`. A problem with integer variables has no dual values.

`feasible_primal()` is `None` if there is no feasible solution. If an LP stops at a limit, `solution.iterate_value(x)?` can give the last value of a variable, but this value can be infeasible. A quadratic problem gives values only if its status is `Optimal`.

## Options, starting points and callbacks

`parameters` contains the usual options. For all the others, use their cuOpt name:

```rust,ignore
options.set(parameters::METHOD, Method::Pdlp)?;
options.set(parameters::MIP_RELATIVE_GAP, 0.01)?;
options.set_float("mip_integrality_tolerance", 1e-6)?;
```

To use a starting point or a callback, make a session:

```rust,ignore
let mut session = problem.session(&options)?;
session.on_log(|line| {
    println!("{line}");
    Ok(())
})?;
session.on_incumbent(|incumbent| {
    println!("new solution: {}", incumbent.objective);
    Ok(())
})?;
let solution = session.solve()?;
```

| Starting point | Needs | Order of the values |
|---|---|---|
| `set_pdlp_primal_start` | An LP and `Method::Pdlp` | The variables, as you added them |
| `set_pdlp_dual_start` | An LP and `Method::Pdlp` | The constraints, as you added them |
| `add_mip_start` | Integer variables and `Presolve::Off` | The variables, as you added them |

Refer also to the [known problems](README.md#known-problems-in-cuopt-2610) of the starting points.

## Change a model and solve it again

A `problem` does not change when you change its `model`. Compile the model again:

```rust,ignore
model.set_variable_bounds(y, Bounds::new(0.0, 2.0))?;
model.set_constraint(capacity, (x + y).leq(5.0))?;
let mut problem = model.compile(&cuopt)?;
```

To change only some numbers of a large model, change its data. `x`, `y` and `capacity` stay valid:

```rust,ignore
let mut data = model.to_data()?;
for limit in [4.0, 5.0, 6.0] {
    data.set_constraint_bounds(capacity, Bounds::new(f64::NEG_INFINITY, limit))?;
    data.set_objective_coefficient(x, limit / 2.0)?;
    let solution = data.clone().compile(&cuopt)?.solve(&options)?;
    println!("{limit}: {:?}", solution.objective_value());
}
```

## Quadratic problems and cones

Use `Method::Barrier`. Write the products directly. There is no factor 1/2.

```rust,ignore
let t = model.add_variable(Variable::continuous())?;
model.minimize((x - 1.0) * (x - 1.0) + y * y)?;
model.add_constraint((x * x + y * y).leq(4.0))?;

model.add_second_order_cone([x, y], t)?; // sqrt(x^2 + y^2) <= t
model.add_rotated_second_order_cone([x, y], t, 1.0)?; // x^2 + y^2 <= 2 * t * 1

options.set(parameters::METHOD, Method::Barrier)?;
```

The problem must be convex. You cannot use a quadratic equality, or integer variables in a quadratic problem.

In `solution.dual()`, the quadratic constraints and the cones come after the linear constraints. `solution.native_row(row)?` gives the position of a constraint.

## Matrices and MPS files

If you already have a sparse matrix (CSR), you do not need a `Model`:

```rust,ignore
// Minimize x + 2y, with x + y >= 3, x >= 0 and y >= 0.
let data = ProblemData::new(
    // Rows, columns, row offsets, column indices, values.
    CsrMatrix::new(1, 2, vec![0, 2], vec![0, 1], vec![1.0, 1.0])?,
    vec![1.0, 2.0],
    vec![Bounds::NONNEGATIVE; 2],
    vec![Bounds::new(3.0, f64::INFINITY)],
    vec![VariableType::Continuous; 2],
)?;
let mut problem = cuopt.create_linear_problem(data)?;
```

For a maximization, call `data.set_objective_sense(ObjectiveSense::Maximize)` first.

You can also read an LP, MPS or QPS file, and write an MPS file:

```rust,ignore
problem.write_mps("problem.mps")?;
let mut problem = cuopt.read_problem("problem.mps")?;
```

These problems have no `x` or `capacity`. Read all the values together, with `point.values()` and `solution.dual()`.
