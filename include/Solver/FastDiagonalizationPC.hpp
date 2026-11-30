#ifndef LOR_SOLVER_FAST_DIAGONALIZATION_PC_HPP
#define LOR_SOLVER_FAST_DIAGONALIZATION_PC_HPP

#include <petscksp.h>

#include <array>
#include <vector>

namespace lor
{

enum class FastDiagonalizationOperatorSource
{
    derivative_greville_mass,
    high_order_stiffness
};

// Configuration for the exact inverse action of the assembled derivative-
// space Greville five-matrix preconditioner. Knot vectors use [0,1].
struct FastDiagonalizationOptions2D
{
    int degree = 0;
    std::array<std::vector<double>, 2> knots;
    double length_x = 1.0;
    double length_y = 1.0;
    FastDiagonalizationOperatorSource operator_source =
        FastDiagonalizationOperatorSource::derivative_greville_mass;
    PetscReal validation_tolerance = 1.0e-9;
    bool retain_1d_operators = false; // Validation only; false in production.
};

// Three-dimensional tensor-sum analogue.  The initial 3D backend deliberately
// uses a replicated transformed vector on every rank: this remains robust when
// the requested MPI count exceeds a directional free-space extent (the
// p=7,n=32 diagnostic uses 56 ranks for 37 free coefficients per direction).
struct FastDiagonalizationOptions3D
{
    int degree = 0;
    std::array<std::vector<double>, 3> knots;
    std::array<double, 3> lengths{1.0, 1.0, 1.0};
    FastDiagonalizationOperatorSource operator_source =
        FastDiagonalizationOperatorSource::derivative_greville_mass;
    PetscReal validation_tolerance = 1.0e-9;
    bool retain_1d_operators = false;
};

// Column-major one-dimensional generalized eigensystem. Operators are kept
// only when retain_1d_operators is requested by a small validation case.
struct FastDiagonalizationEigensystem1D
{
    PetscInt size = 0;
    std::vector<PetscScalar> derivative_operator; // A
    std::vector<PetscScalar> mass_operator;       // B
    std::vector<PetscScalar> eigenvectors;        // U, columns are vectors
    std::vector<PetscReal> eigenvalues;
    PetscReal derivative_symmetry_error = 0.0;
    PetscReal mass_symmetry_error = 0.0;
    PetscReal eigen_residual = 0.0;
    PetscReal mass_orthogonality_error = 0.0;
};

struct FastDiagonalizationStatistics
{
    PetscLogDouble assembly_1d_seconds = 0.0;
    PetscLogDouble eigendecomposition_seconds = 0.0;
    PetscLogDouble broadcast_seconds = 0.0;
    PetscLogDouble communication_plan_seconds = 0.0;
    PetscLogDouble setup_seconds = 0.0;
    PetscInt setup_calls = 0;
    PetscInt eigensolve_calls = 0;
    PetscInt apply_calls = 0;
    PetscLogDouble apply_total_seconds = 0.0;
    PetscLogDouble petsc_to_slab_seconds = 0.0;
    PetscLogDouble slab_transpose_seconds = 0.0;
    PetscLogDouble gemm_seconds = 0.0;
    PetscLogDouble diagonal_scale_seconds = 0.0;
    PetscLogDouble slab_to_petsc_seconds = 0.0;
    PetscLogDouble estimated_memory_bytes = 0.0;
    PetscInt blas_threads = -1;
};

// Cached pack/unpack description for one directed redistribution. Indices are
// local offsets in the source and target arrays. MPI counts are checked during
// setup and no allocation or plan construction occurs in PCApply.
struct FastDiagonalizationExchangePlan
{
    std::vector<PetscMPIInt> send_counts;
    std::vector<PetscMPIInt> send_displacements;
    std::vector<PetscMPIInt> receive_counts;
    std::vector<PetscMPIInt> receive_displacements;
    std::vector<PetscInt> send_indices;
    std::vector<PetscInt> receive_indices;
    std::vector<PetscScalar> send_buffer;
    std::vector<PetscScalar> receive_buffer;
};

// Reusable distributed FD state. Y slabs are mx-by-local_my column-major;
// X slabs are local_mx-by-my column-major. Only the 1D eigendata are
// replicated. The context is not thread-safe because apply reuses buffers.
struct FastDiagonalizationContext2D
{
    FastDiagonalizationOptions2D options;
    FastDiagonalizationEigensystem1D x;
    FastDiagonalizationEigensystem1D y;
    PetscReal alpha = 0.0;
    PetscReal beta = 0.0;
    MPI_Comm communicator = MPI_COMM_NULL; // Non-owning PETSc communicator.
    PetscMPIInt rank = 0;
    PetscMPIInt ranks = 1;
    PetscInt x_begin = 0;
    PetscInt x_end = 0;
    PetscInt y_begin = 0;
    PetscInt y_end = 0;
    PetscInt vector_begin = 0;
    PetscInt vector_end = 0;
    std::vector<PetscInt> x_offsets;
    std::vector<PetscInt> y_offsets;
    std::vector<PetscInt> vector_offsets;
    FastDiagonalizationExchangePlan petsc_to_y;
    FastDiagonalizationExchangePlan y_to_petsc;
    FastDiagonalizationExchangePlan y_to_x;
    FastDiagonalizationExchangePlan x_to_y;
    // The first two buffers are the two Y-slab work arrays and preserve the
    // serial validation API. The latter two are X-slab work arrays.
    std::vector<PetscScalar> work_first;
    std::vector<PetscScalar> work_second;
    std::vector<PetscScalar> x_work_first;
    std::vector<PetscScalar> x_work_second;
    std::vector<PetscReal> diagonal_inverse; // local_mx-by-my, column-major.
    FastDiagonalizationStatistics statistics;
    bool setup_complete = false;
};

// Reusable replicated 3D FD state. PETSc vectors retain their ordinary
// contiguous ownership, while PCApply all-gathers one x-fast mx*my*mz tensor,
// performs the six dense directional transforms locally, and copies back only
// the owned output interval. This is a correctness/diagnostic backend for the
// requested moderate 32^3 experiment, not a claim of scalable 3D FD.
struct FastDiagonalizationContext3D
{
    FastDiagonalizationOptions3D options;
    FastDiagonalizationEigensystem1D x;
    FastDiagonalizationEigensystem1D y;
    FastDiagonalizationEigensystem1D z;
    std::array<PetscReal, 3> weights{};
    MPI_Comm communicator = MPI_COMM_NULL;
    PetscMPIInt rank = 0;
    PetscMPIInt ranks = 1;
    PetscInt vector_begin = 0;
    PetscInt vector_end = 0;
    std::vector<PetscMPIInt> vector_counts;
    std::vector<PetscMPIInt> vector_displacements;
    std::vector<PetscScalar> gathered;
    std::vector<PetscScalar> work_first;
    std::vector<PetscScalar> work_second;
    std::vector<PetscReal> diagonal_inverse;
    FastDiagonalizationStatistics statistics;
    bool setup_complete = false;
};

PetscErrorCode setup_fast_diagonalization_2d(
    MPI_Comm comm, const FastDiagonalizationOptions2D &options,
    FastDiagonalizationContext2D *context);

// Distributed setup derives the original arbitrary PETSc ownership from
// layout_template, then constructs reusable PETSc<->Y and Y<->X exchanges.
PetscErrorCode setup_fast_diagonalization_2d(
    MPI_Comm comm, const FastDiagonalizationOptions2D &options,
    Vec layout_template, FastDiagonalizationContext2D *context);

// Apply U diag(alpha*lambda_x+beta*lambda_y)^{-1} U^T to one x-fast
// column-major vector. Input and output must not alias.
PetscErrorCode apply_fast_diagonalization_2d(
    FastDiagonalizationContext2D *context,
    const PetscScalar *input, PetscScalar *output);
PetscErrorCode apply_fast_diagonalization_2d(
    FastDiagonalizationContext2D *context, Vec input, Vec output);

// Test-only identity path through all four cached redistributions. It performs
// no eigentransform and is useful for exact integer-pattern movement checks.
PetscErrorCode fast_diagonalization_layout_round_trip(
    FastDiagonalizationContext2D *context, Vec input, Vec output);

PetscLogDouble fast_diagonalization_apply_average_seconds(
    const FastDiagonalizationContext2D &context) noexcept;

PetscErrorCode setup_fast_diagonalization_3d(
    MPI_Comm comm, const FastDiagonalizationOptions3D &options,
    Vec layout_template, FastDiagonalizationContext3D *context);

PetscErrorCode apply_fast_diagonalization_3d(
    FastDiagonalizationContext3D *context, Vec input, Vec output);

PetscLogDouble fast_diagonalization_apply_average_seconds(
    const FastDiagonalizationContext3D &context) noexcept;

} // namespace lor

#endif
