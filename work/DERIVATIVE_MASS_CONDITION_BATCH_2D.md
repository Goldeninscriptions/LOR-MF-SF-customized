# 2D derivative-space mass condition-number sweep

This experiment uses standard Hermitian EPS problems, `A x = lambda x`.
It does not form an inverse and does not solve a generalized eigenproblem.

For each `(p,n)`, the four mass targets are complete two-dimensional
operators:

- `exact_dx`: exact B-spline mass on the `(p-1,p)` derivative space;
- `greville_dx`: `T_x^T M_gx T_x` on that same 2D space;
- `exact_dy`: exact B-spline mass on the `(p,p-1)` derivative space;
- `greville_dy`: `T_y^T M_gy T_y` on that same 2D space.

The implementation applies each full 2D tensor operator through a distributed
PETSc `MatShell`. EPS therefore acts on the complete 2D coefficient vector;
the reported answer is **not** computed by multiplying two 1D condition
numbers. Endpoints in the derivative spaces are retained.

The physical rectangle is `(0,2)x(0,1)`. Thus the dx/dy mass factors carry
weights `1/2` and `2`. These weights scale the reported eigenvalues but, being
positive scalars, do not change an individual matrix's condition number.

Build:

```bash
cmake --build build -j
```

Preview all commands without running them:

```bash
BATCH_DRY_RUN=1 ./work/run_derivative_mass_condition_batch_2d.sh
```

Run the complete sequential sweep:

```bash
RESUME=1 REUSE_EXISTING_K=1 \
  ./work/run_derivative_mass_condition_batch_2d.sh
```

Successful existing K results under `work/results/eps_condition_batch_2d` are
reused by default. If a K result is missing, it is computed by the existing K
runner. To force fresh K runs, set `REUSE_EXISTING_K=0`.

Restrict the sweep, for example:

```bash
P_LIST="3 7" N_LIST="64 128" \
  ./work/run_derivative_mass_condition_batch_2d.sh
```

Results are written to
`work/results/derivative_mass_condition_batch_2d`; console logs go to
`work/logs/derivative_mass_condition_batch_2d`; the combined table is
`summary.tsv`. Runs are strictly sequential. `RESUME=1` skips only files that
explicitly report a converged EPS result with the expected target. Failures
remain marked as failures and do not stop later cases by default.

The matrix condition number is basis-dependent. These direct values provide
the requested size comparison, but by themselves do not constitute a spectral
equivalence bound between the exact and transformed matrices.
