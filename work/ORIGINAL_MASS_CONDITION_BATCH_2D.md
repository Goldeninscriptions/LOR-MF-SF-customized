# Original `(p,p)` B-spline mass spectral experiment

This experiment is separate from the derivative-space mass operators used
inside the stiffness preconditioner. It uses the original scalar solution
space

```text
V_h^(p,p) = S_x^p tensor S_y^p.
```

The three targets are:

- `m`: the standard Hermitian condition number of the exact high-order mass
  `M`;
- `pm`: the standard Hermitian condition number of
  `P_m = T_(p,p)^T M_g^(p,p) T_(p,p)`;
- `pminv_m`: the generalized Hermitian-definite problem
  `M v = lambda P_m v`, whose extreme-eigenvalue ratio is
  `kappa(P_m^-1 M)`.

`T_(p,p)` evaluates the original degree-`p` tensor-product B-spline basis on
its own Greville grid. `M_g^(p,p)` is the Q1 consistent mass matrix on that
same grid; it is not lumped. The implementation uses distributed full-2D
`MatShell` operators. In particular, the `pm` result is obtained from EPS on
the complete 2D operator and not from multiplying 1D condition numbers.

For the homogeneous Dirichlet benchmark, only the boundary coefficients of
the original `(p,p)` solution space are removed. This gives the same free
subsystem used by `K` in `(M+K)u=b`. The physical domain is
`(0,2)x(0,1)`; the volume factor `2` scales both `M` and `P_m`, hence cancels
from the generalized eigenvalues.

Build and preview:

```bash
cd /home/xuanming/Desktop/Customized/LOR-MF-SF-customized
cmake --build build -j
BATCH_DRY_RUN=1 ./work/run_original_mass_condition_batch_2d.sh
```

Run all 135 jobs strictly sequentially:

```bash
BATCH_DRY_RUN=0 RESUME=1 CONTINUE_ON_ERROR=1 \
  ./work/run_original_mass_condition_batch_2d.sh
```

Restrict a run:

```bash
P_LIST="3 7" N_LIST="64 128" BATCH_DRY_RUN=0 \
  ./work/run_original_mass_condition_batch_2d.sh
```

The default rank map is `1` for `n<=64`, then `2,7,27,56` for
`n=128,256,512,1024`. Override a single-case run with `MPI_RANKS`. BLAS and
OpenMP thread counts default to one. No two experiments are launched at the
same time, and a batch lock rejects a second concurrent invocation.

Outputs:

- results and `summary.tsv`:
  `work/results/eps_original_mass_condition_batch_2d`;
- console logs:
  `work/logs/eps_original_mass_condition_batch_2d`.

`RESUME=1` skips only a converged result with the expected target, original
scalar-mass identity, and Dirichlet restriction. Failed and dry-run entries
are never marked successful.
