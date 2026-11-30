# Distributed 2D derivative-Greville fast diagonalization

`right_fgmres_fd` applies the unchanged five-matrix derivative-Greville
preconditioner with a true distributed two-slab algorithm. The original
serial raw-array implementation remains an independent validation oracle.

Rank 0 constructs

`A_l U_l = B_l U_l Lambda_l`, `U_l^T B_l U_l = I`, `l=x,y`,

using the endpoint-restricted derivative-space factors and LAPACK `sygv`.
It broadcasts the two dense 1D eigenvector matrices, eigenvalues and rectangle
weights exactly once in PC setup. No rank gathers a global 2D right-hand side.
For the required unit parameter domain the cached weights are
`alpha=Ly/Lx`, `beta=Lx/Ly`; the one-dimensional factors are not physically
scaled a second time.

The input keeps its arbitrary standard contiguous PETSc ownership and x-fast
global ID `i+mx*j`. Cached `MPI_Alltoallv` pack/unpack plans perform:

1. PETSc Vec to a balanced Y slab (`mx x local_my`, leading dimension `mx`);
2. local `U_x^T R`;
3. Y slab to X slab (`local_mx x my`, leading dimension `local_mx`);
4. local right multiplication by `U_y`, diagonal scaling with global `(i,j)`,
   and right multiplication by `U_y^T`;
5. X slab to Y slab, local multiplication by `U_x`, then Y slab to PETSc Vec.

Counts, displacements, local index maps, send/receive buffers and all four
work arrays are allocated once. The reverse plans preserve the exact ordering
of the forward plans. Nonuniform partitions, `mx != my`, nondivisible extents
and positive `Lx != Ly` are supported. This backend deliberately rejects
`MPI size > min(mx,my)` because that would create an empty slab.

Supported scope is real-double PETSc, one 2D tensor-product patch, degree
`p>=2`, full Dirichlet boundary, unit parameter intervals and an axis-aligned
affine rectangle. It does not implement ADI, 3D, multipatch, curved geometry,
root gather, nested Krylov solves or a dense 2D inverse.

Each rank stores replicated `O(mx^2+my^2)` 1D eigendata and approximately
`O(mx*my/np)` slab work/exchange storage. Setup reports rank-maximum 1D build,
eigensolve, broadcast, plan and total times. Apply reports rank-maximum PETSc
to slab, both slab transposes combined, four GEMMs combined, diagonal scaling,
slab to PETSc and total time. Memory is the maximum per rank; the detected
BLAS thread environment is also recorded.

## User-run validation commands

These commands were written but not executed during implementation.

```bash
cmake --build build -j
./build/fast_diagonalization_validation
mpirun -n 2 ./build/fast_diagonalization_mpi_validation \
  -p 3 -ex 8 -ey 12 -lx 2 -ly 1
mpirun -n 4 ./build/fast_diagonalization_mpi_validation \
  -p 5 -ex 9 -ey 7 -lx 1 -ly 2.5
mpirun -n 8 ./build/fast_diagonalization_mpi_validation \
  -p 3 -ex 8 -ey 12 -lx 2 -ly 1
ctest --test-dir build -R fast_diagonalization --output-on-failure
```

The MPI validation uses deliberately uneven PETSc ownership that splits an
x-line. It checks an exact integer-valued layout round trip, multiple inverse
residuals against independently assembled `P_DMG`, agreement with the serial
oracle, and exactly two root eigensolves across the communicator.

For sequential strong-scaling runs against direct K-GAMG, with all common
BLAS thread variables fixed to one:

```bash
bash work/run_fd_strong_scaling_2d.sh
```

The script covers `p=3,5,7`, `n=256,512,1024` and
`np=1,2,4,8,16,32,56` where slabs are nonempty. It records each case in a
separate output and never overlaps cases in memory.
