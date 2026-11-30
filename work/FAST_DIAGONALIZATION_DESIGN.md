# 2D Fast Diagonalization implementation map

This implementation adds a serial correctness backend for the existing
derivative-space Greville five-matrix preconditioner. It does not change the
high-order stiffness matrix or any existing solver mode.

## Mathematical and code mapping

- `assemble_derivative_greville_fd_factors_1d` in
  `DerivativeGrevilleStiffness.cpp` reuses the existing exact derivative map,
  trimmed derivative knot vector, Greville collocation, consistent P1 mass and
  endpoint restriction. It returns
  `A=R^T D^T T_q^T M_g(q) T_q D R` and
  `B=R^T T_p^T M_g(p) T_p R`.
- `FastDiagonalizationPC.cpp` converts only these one-dimensional sparse
  matrices to dense column-major storage and calls PETSc's ABI-compatible
  `LAPACKsygv_` with `itype=1`. It checks symmetry, generalized eigen residual,
  B-orthogonality, positive eigenvalues and positive tensor denominators.
- The cached inverse action is
  `U_x^T R U_y`, entrywise division by
  `alpha*lambda_x+beta*lambda_y`, then `U_x Z U_y^T`. Four BLAS GEMMs and two
  reusable `mx*my` arrays are used; no eigenproblem or allocation occurs in
  the array-level apply.
- `right_fgmres_fd` connects the fixed action to right-preconditioned PETSc
  FGMRES through `PCSHELL`. `K` is supplied as the KSP operator and placeholder
  `Pmat`; the shell owns the actual five-matrix FD inverse. Production setup
  does not assemble a two-dimensional preconditioner.

The driver validates the actual reduced ID map before setup. It requires full
boundary Dirichlet elimination and
`free_id(i,j)=i+mx*j`. It also validates an axis-aligned affine rectangle and
equal degree `p>=2`. The current assembled derivative-Greville convention is
restricted to unit parameter intervals, so FD rejects nonunit intervals rather
than applying inconsistent geometric factors. For a physical rectangle the
weights are `alpha=Ly/Lx` and `beta=Lx/Ly`.

## Validation executable

`fast_diagonalization_validation` uses `p=2,3,5`, a non-square `4x7` mesh and
the physical rectangle `(0,2)x(0,1)`. It independently assembles the existing
2D `P_DMG`, explicitly forms the small Kronecker sum, and checks:

- relative Frobenius identity and three deterministic matrix actions;
- generalized eigen residual and B-orthogonality (enforced by FD setup);
- three solves with `||P_DMG z-r||/||r|| <= 1e-9`;
- one setup, cached eigenvector preservation and workspace reuse;
- the one-dimensional `p=2` identity between FD's `A` and exact spline
  stiffness.

The explicit 2D Kronecker matrix exists only in this small validation program.

## Limits and future MPI design

The current backend requires MPI size one, real double PETSc, 2D, a single
tensor-product patch, full Dirichlet boundaries and affine axis-aligned
geometry. It rejects unsupported cases explicitly. A scalable MPI backend
would distribute the coefficient matrix, perform validated distributed dense
transforms in each direction with the required redistributions/collectives,
and reverse them. Applying local BLAS to arbitrary PETSc ownership slices is
not equivalent. A root gather/scatter backend is intentionally not presented
as scalable FD.

Setup stores `O(mx^2+my^2)` eigenvectors and `O(mx*my)` workspace and costs
cubic work in each 1D size. Each apply costs approximately
`4 mx^2 my + 4 mx my^2` floating-point operations. This can be expensive for
million-unknown 2D cases and no speedup over AMG is assumed.

## Commands (not executed during implementation)

```bash
cmake --build build -j
./build/fast_diagonalization_validation
ctest --test-dir build -R fast_diagonalization --output-on-failure
```

```bash
PRECONDITIONER_MATRIX_SOURCE=derivative_greville_mass \
COMPUTE_UNPRECONDITIONED_SOLUTION=false \
./work/run_case.sh 1 work/input/square_2d.txt \
  k_refine 3 16,16 greville right_fgmres_fd work/results/fd_p3_n16.log
```

An MPI rejection check can be made directly after building:

```bash
mpirun -n 2 ./build/assembled_driver \
  -geometry work/input/square_2d.txt -refinement k_refine -p 3 -n 4,7 \
  -lor_points greville -lor_pc right_fgmres_fd -preconditioner_side right \
  -preconditioner_matrix_source derivative_greville_mass \
  -compute_solution true -compute_unpreconditioned_solution false \
  -compute_l2_error false -compute_condition_number false \
  -compute_spectral_condition_number false -output work/results/fd_reject.log
```

The last command is expected to fail with the serial-only diagnostic.
