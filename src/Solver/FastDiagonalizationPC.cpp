#include "Solver/FastDiagonalizationPC.hpp"

#include "Assembly/BandedMassCholesky1D.hpp"
#include "Assembly/DerivativeGrevilleStiffness.hpp"

#include <petscblaslapack.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace lor
{
namespace
{

PetscReal frobenius_norm(const std::vector<PetscScalar> &matrix)
{
    long double sum = 0.0;
    for (const PetscScalar value : matrix)
        sum += static_cast<long double>(PetscAbsScalar(value)) *
            PetscAbsScalar(value);
    return static_cast<PetscReal>(std::sqrt(sum));
}

PetscReal relative_symmetry_error(
    const std::vector<PetscScalar> &matrix, const PetscInt n)
{
    long double difference = 0.0;
    for (PetscInt column = 0; column < n; ++column)
        for (PetscInt row = 0; row < n; ++row)
        {
            const PetscScalar value = matrix[row + n * column] -
                matrix[column + n * row];
            difference += static_cast<long double>(PetscAbsScalar(value)) *
                PetscAbsScalar(value);
        }
    return static_cast<PetscReal>(std::sqrt(difference)) /
        std::max<PetscReal>(frobenius_norm(matrix), PETSC_MACHINE_EPSILON);
}

PetscErrorCode matrix_to_column_major(
    Mat matrix, std::vector<PetscScalar> *dense)
{
    PetscFunctionBeginUser;
    PetscCheck(dense != nullptr, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "Dense output must not be null");
    PetscInt rows = 0;
    PetscInt columns = 0;
    PetscCall(MatGetSize(matrix, &rows, &columns));
    PetscCheck(rows == columns, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
        "FD 1D operator must be square");
    // PETSc dense storage is column-major, so one conversion and contiguous
    // copy avoids O(n^2) individual MatGetValues calls during FD setup.
    Mat dense_matrix = nullptr;
    PetscCall(MatConvert(
        matrix, MATSEQDENSE, MAT_INITIAL_MATRIX, &dense_matrix));
    const PetscScalar *values = nullptr;
    PetscCall(MatDenseGetArrayRead(dense_matrix, &values));
    dense->assign(values,
        values + static_cast<std::size_t>(rows) * columns);
    PetscCall(MatDenseRestoreArrayRead(dense_matrix, &values));
    PetscCall(MatDestroy(&dense_matrix));
    PetscFunctionReturn(PETSC_SUCCESS);
}

std::vector<PetscScalar> sparse_to_column_major(
    const SparseMatrix1D &matrix)
{
    const PetscInt size = matrix.size();
    std::vector<PetscScalar> dense(
        static_cast<std::size_t>(size) * size, 0.0);
    for (PetscInt row = 0; row < size; ++row)
        for (const auto &[column, value] : matrix.rows[row])
            dense[row + size * column] = value;
    return dense;
}

PetscErrorCode gemm(const char transpose_first,
    const char transpose_second, const PetscInt rows,
    const PetscInt columns, const PetscInt inner,
    const PetscScalar *first, const PetscInt leading_first,
    const PetscScalar *second, const PetscInt leading_second,
    PetscScalar *output, const PetscInt leading_output)
{
    PetscFunctionBeginUser;
    PetscBLASInt m = 0;
    PetscBLASInt n = 0;
    PetscBLASInt k = 0;
    PetscBLASInt lda = 0;
    PetscBLASInt ldb = 0;
    PetscBLASInt ldc = 0;
    PetscCall(PetscBLASIntCast(rows, &m));
    PetscCall(PetscBLASIntCast(columns, &n));
    PetscCall(PetscBLASIntCast(inner, &k));
    PetscCall(PetscBLASIntCast(leading_first, &lda));
    PetscCall(PetscBLASIntCast(leading_second, &ldb));
    PetscCall(PetscBLASIntCast(leading_output, &ldc));
    const PetscScalar one = 1.0;
    const PetscScalar zero = 0.0;
    PetscCallBLAS("BLASgemm", BLASgemm_(&transpose_first,
        &transpose_second, &m, &n, &k, &one, first, &lda,
        second, &ldb, &zero, output, &ldc));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode validate_eigensystem(
    const std::vector<PetscScalar> &derivative,
    const std::vector<PetscScalar> &mass,
    FastDiagonalizationEigensystem1D *system,
    const PetscReal tolerance)
{
    PetscFunctionBeginUser;
    const PetscInt n = system->size;
    const std::size_t entries = static_cast<std::size_t>(n) * n;
    std::vector<PetscScalar> derivative_times_u(entries, 0.0);
    std::vector<PetscScalar> mass_times_u(entries, 0.0);
    std::vector<PetscScalar> orthogonality(entries, 0.0);
    PetscCall(gemm('N', 'N', n, n, n, derivative.data(), n,
        system->eigenvectors.data(), n, derivative_times_u.data(), n));
    PetscCall(gemm('N', 'N', n, n, n, mass.data(), n,
        system->eigenvectors.data(), n, mass_times_u.data(), n));

    long double residual_squared = 0.0;
    long double scaled_u_squared = 0.0;
    for (PetscInt column = 0; column < n; ++column)
        for (PetscInt row = 0; row < n; ++row)
        {
            const PetscScalar scaled = mass_times_u[row + n * column] *
                system->eigenvalues[column];
            const PetscScalar residual =
                derivative_times_u[row + n * column] - scaled;
            residual_squared +=
                static_cast<long double>(PetscAbsScalar(residual)) *
                PetscAbsScalar(residual);
            const PetscScalar u_lambda =
                system->eigenvectors[row + n * column] *
                system->eigenvalues[column];
            scaled_u_squared +=
                static_cast<long double>(PetscAbsScalar(u_lambda)) *
                PetscAbsScalar(u_lambda);
        }
    const PetscReal denominator =
        frobenius_norm(derivative) *
            frobenius_norm(system->eigenvectors) +
        frobenius_norm(mass) *
            static_cast<PetscReal>(std::sqrt(scaled_u_squared));
    system->eigen_residual =
        static_cast<PetscReal>(std::sqrt(residual_squared)) /
        std::max<PetscReal>(denominator, PETSC_MACHINE_EPSILON);

    PetscCall(gemm('T', 'N', n, n, n, system->eigenvectors.data(), n,
        mass_times_u.data(), n, orthogonality.data(), n));
    long double orthogonality_squared = 0.0;
    for (PetscInt column = 0; column < n; ++column)
        for (PetscInt row = 0; row < n; ++row)
        {
            const PetscScalar target = row == column ? 1.0 : 0.0;
            const PetscScalar error =
                orthogonality[row + n * column] - target;
            orthogonality_squared +=
                static_cast<long double>(PetscAbsScalar(error)) *
                PetscAbsScalar(error);
        }
    system->mass_orthogonality_error =
        static_cast<PetscReal>(std::sqrt(orthogonality_squared / n));
    PetscCheck(system->eigen_residual <= tolerance, PETSC_COMM_SELF,
        PETSC_ERR_FP,
        "FD generalized eigen residual %.6e exceeds tolerance %.6e",
        static_cast<double>(system->eigen_residual),
        static_cast<double>(tolerance));
    PetscCheck(system->mass_orthogonality_error <= tolerance,
        PETSC_COMM_SELF, PETSC_ERR_FP,
        "FD B-orthogonality error %.6e exceeds tolerance %.6e",
        static_cast<double>(system->mass_orthogonality_error),
        static_cast<double>(tolerance));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode solve_generalized_eigenproblem(
    const std::vector<PetscScalar> &derivative,
    const std::vector<PetscScalar> &mass,
    FastDiagonalizationEigensystem1D *system,
    const PetscReal tolerance)
{
    PetscFunctionBeginUser;
#if defined(PETSC_USE_COMPLEX) || !defined(PETSC_USE_REAL_DOUBLE)
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP,
        "Fast diagonalization requires real double-precision PETSc");
#else
    const PetscInt n_petsc = system->size;
    PetscBLASInt n = 0;
    PetscCall(PetscBLASIntCast(n_petsc, &n));
    const PetscBLASInt itype = 1;
    const char vectors = 'V';
    const char lower = 'L';
    PetscBLASInt info = 0;
    PetscBLASInt lwork = -1;
    PetscScalar work_query = 0.0;
    system->eigenvectors = derivative;
    std::vector<PetscScalar> mass_work = mass;
    system->eigenvalues.assign(n_petsc, 0.0);
    PetscCallBLAS("LAPACKsygv workspace query", LAPACKsygv_(&itype,
        &vectors, &lower, &n, system->eigenvectors.data(), &n,
        mass_work.data(), &n, system->eigenvalues.data(), &work_query,
        &lwork, &info));
    PetscCheck(info == 0, PETSC_COMM_SELF, PETSC_ERR_LIB,
        "LAPACKsygv workspace query failed with info=%d",
        static_cast<int>(info));
    const PetscReal requested = PetscRealPart(work_query);
    PetscCheck(std::isfinite(requested) && requested >= 1.0,
        PETSC_COMM_SELF, PETSC_ERR_LIB,
        "LAPACKsygv returned an invalid workspace size");
    PetscCall(PetscBLASIntCast(
        static_cast<PetscInt>(std::ceil(requested)), &lwork));
    std::vector<PetscScalar> work(lwork, 0.0);
    system->eigenvectors = derivative;
    mass_work = mass;
    PetscCallBLAS("LAPACKsygv", LAPACKsygv_(&itype, &vectors, &lower,
        &n, system->eigenvectors.data(), &n, mass_work.data(), &n,
        system->eigenvalues.data(), work.data(), &lwork, &info));
    PetscCheck(info == 0, PETSC_COMM_SELF, PETSC_ERR_LIB,
        "LAPACKsygv failed with info=%d; B may not be positive definite",
        static_cast<int>(info));
    for (PetscInt index = 0; index < n_petsc; ++index)
        PetscCheck(std::isfinite(system->eigenvalues[index]) &&
            system->eigenvalues[index] > 0.0, PETSC_COMM_SELF,
            PETSC_ERR_FP,
            "FD generalized eigenvalue %" PetscInt_FMT
            " is not finite and strictly positive", index);
    PetscCall(validate_eigensystem(
        derivative, mass, system, tolerance));
#endif
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode build_eigensystem(const int degree,
    const std::vector<double> &knots,
    const FastDiagonalizationOperatorSource operator_source,
    const PetscReal tolerance,
    const bool retain_operators,
    FastDiagonalizationEigensystem1D *system,
    PetscLogDouble *assembly_seconds,
    PetscLogDouble *eigendecomposition_seconds)
{
    PetscFunctionBeginUser;
    PetscLogDouble build_begin = 0.0;
    PetscLogDouble build_end = 0.0;
    PetscCall(PetscTime(&build_begin));
    std::vector<PetscScalar> derivative;
    std::vector<PetscScalar> mass;
    if (operator_source ==
        FastDiagonalizationOperatorSource::derivative_greville_mass)
    {
        DerivativeGrevilleFDFactors1D factors;
        PetscCall(assemble_derivative_greville_fd_factors_1d(
            PETSC_COMM_SELF, degree, knots, &factors));
        system->size = factors.num_free_dofs;
        PetscCall(matrix_to_column_major(factors.derivative, &derivative));
        PetscCall(matrix_to_column_major(factors.mass, &mass));
        PetscCall(destroy_derivative_greville_fd_factors(&factors));
    }
    else
    {
        try
        {
            const SparseMatrix1D stiffness =
                assemble_bspline_stiffness_1d(degree, knots);
            const SparseMatrix1D value_mass =
                assemble_bspline_mass_1d(degree, knots, true);
            if (stiffness.size() != value_mass.size() ||
                stiffness.size() <= 0)
                throw std::runtime_error(
                    "High-order FD 1D factors have incompatible sizes");
            system->size = stiffness.size();
            derivative = sparse_to_column_major(stiffness);
            mass = sparse_to_column_major(value_mass);
        }
        catch (const std::exception &error)
        {
            SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
                "High-order FD factor assembly failed: %s", error.what());
        }
    }
    system->derivative_symmetry_error =
        relative_symmetry_error(derivative, system->size);
    system->mass_symmetry_error =
        relative_symmetry_error(mass, system->size);
    PetscCheck(system->derivative_symmetry_error <= tolerance &&
        system->mass_symmetry_error <= tolerance, PETSC_COMM_SELF,
        PETSC_ERR_FP,
        "FD 1D factors are not symmetric within tolerance: A=%.6e B=%.6e",
        static_cast<double>(system->derivative_symmetry_error),
        static_cast<double>(system->mass_symmetry_error));
    PetscCall(PetscTime(&build_end));
    *assembly_seconds += build_end - build_begin;
    PetscLogDouble begin = 0.0;
    PetscLogDouble end = 0.0;
    PetscCall(PetscTime(&begin));
    PetscCall(solve_generalized_eigenproblem(
        derivative, mass, system, tolerance));
    PetscCall(PetscTime(&end));
    *eigendecomposition_seconds += end - begin;
    if (retain_operators)
    {
        system->derivative_operator = std::move(derivative);
        system->mass_operator = std::move(mass);
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode check_reference_interval(const int degree,
    const std::vector<double> &knots, const char *direction)
{
    PetscFunctionBeginUser;
    const PetscInt basis_count =
        static_cast<PetscInt>(knots.size()) - degree - 1;
    PetscCheck(degree >= 2 && basis_count > 2, PETSC_COMM_SELF,
        PETSC_ERR_ARG_SIZ, "FD %s direction has no interior coefficient",
        direction);
    const double lower = knots[degree];
    const double upper = knots[basis_count];
    const double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
    PetscCheck(std::abs(lower) <= tolerance &&
        std::abs(upper - 1.0) <= tolerance, PETSC_COMM_SELF, PETSC_ERR_SUP,
        "FD currently requires [0,1] parameter intervals to match the "
        "existing assembled P_DMG geometry convention (%s is [%.16e,%.16e])",
        direction, lower, upper);
    PetscFunctionReturn(PETSC_SUCCESS);
}

std::vector<PetscInt> balanced_offsets(
    const PetscInt extent, const PetscMPIInt ranks)
{
    std::vector<PetscInt> offsets(static_cast<std::size_t>(ranks) + 1, 0);
    for (PetscMPIInt rank = 0; rank <= ranks; ++rank)
        offsets[rank] = (extent * rank) / ranks;
    return offsets;
}

PetscMPIInt owner_of(const PetscInt index,
    const std::vector<PetscInt> &offsets)
{
    return static_cast<PetscMPIInt>(
        std::upper_bound(offsets.begin(), offsets.end(), index) -
        offsets.begin() - 1);
}

PetscErrorCode prefix_displacements(
    const std::vector<PetscMPIInt> &counts,
    std::vector<PetscMPIInt> *displacements, PetscInt *total)
{
    PetscFunctionBeginUser;
    displacements->assign(counts.size(), 0);
    PetscInt running = 0;
    for (std::size_t rank = 0; rank < counts.size(); ++rank)
    {
        PetscCall(PetscMPIIntCast(running, &(*displacements)[rank]));
        running += counts[rank];
    }
    *total = running;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode finalize_plan(MPI_Comm comm,
    FastDiagonalizationExchangePlan *plan)
{
    PetscFunctionBeginUser;
    PetscInt send_total = 0;
    PetscInt receive_total = 0;
    PetscCall(prefix_displacements(plan->send_counts,
        &plan->send_displacements, &send_total));
    PetscCall(prefix_displacements(plan->receive_counts,
        &plan->receive_displacements, &receive_total));
    PetscMPIInt local_valid =
        send_total == static_cast<PetscInt>(plan->send_indices.size()) &&
        receive_total == static_cast<PetscInt>(plan->receive_indices.size());
    PetscMPIInt globally_valid = 0;
    PetscCallMPI(MPI_Allreduce(&local_valid, &globally_valid, 1,
        MPI_INT, MPI_MIN, comm));
    PetscCheck(globally_valid, comm, PETSC_ERR_PLIB,
        "FD exchange plan has inconsistent send/receive indices");
    plan->send_buffer.assign(send_total, 0.0);
    plan->receive_buffer.assign(receive_total, 0.0);
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode validate_receive_counts(MPI_Comm comm,
    FastDiagonalizationExchangePlan *plan)
{
    PetscFunctionBeginUser;
    std::vector<PetscMPIInt> actual(plan->send_counts.size(), 0);
    PetscCallMPI(MPI_Alltoall(plan->send_counts.data(), 1, MPI_INT,
        actual.data(), 1, MPI_INT, comm));
    PetscMPIInt local_valid = actual == plan->receive_counts;
    PetscMPIInt globally_valid = 0;
    PetscCallMPI(MPI_Allreduce(&local_valid, &globally_valid, 1,
        MPI_INT, MPI_MIN, comm));
    PetscCheck(globally_valid, comm, PETSC_ERR_PLIB,
        "FD redistribution send/receive ownership maps disagree");
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode reverse_plan(MPI_Comm comm,
    const FastDiagonalizationExchangePlan &forward,
    FastDiagonalizationExchangePlan *reverse)
{
    PetscFunctionBeginUser;
    reverse->send_counts = forward.receive_counts;
    reverse->receive_counts = forward.send_counts;
    reverse->send_indices = forward.receive_indices;
    reverse->receive_indices = forward.send_indices;
    PetscCall(finalize_plan(comm, reverse));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode execute_exchange(MPI_Comm comm,
    FastDiagonalizationExchangePlan *plan, const PetscScalar *source,
    PetscScalar *target)
{
    PetscFunctionBeginUser;
    for (std::size_t entry = 0; entry < plan->send_indices.size(); ++entry)
        plan->send_buffer[entry] = source[plan->send_indices[entry]];
    PetscCallMPI(MPI_Alltoallv(plan->send_buffer.data(),
        plan->send_counts.data(), plan->send_displacements.data(),
        MPIU_SCALAR, plan->receive_buffer.data(),
        plan->receive_counts.data(), plan->receive_displacements.data(),
        MPIU_SCALAR, comm));
    for (std::size_t entry = 0; entry < plan->receive_indices.size(); ++entry)
        target[plan->receive_indices[entry]] = plan->receive_buffer[entry];
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode build_vector_y_plan(FastDiagonalizationContext2D *context)
{
    PetscFunctionBeginUser;
    const PetscInt mx = context->x.size;
    auto &plan = context->petsc_to_y;
    plan.send_counts.assign(context->ranks, 0);
    plan.receive_counts.assign(context->ranks, 0);
    for (PetscInt global = context->vector_begin;
         global < context->vector_end; ++global)
        ++plan.send_counts[owner_of(global / mx, context->y_offsets)];
    for (PetscMPIInt destination = 0; destination < context->ranks;
         ++destination)
        for (PetscInt global = context->vector_begin;
             global < context->vector_end; ++global)
            if (owner_of(global / mx, context->y_offsets) == destination)
                plan.send_indices.push_back(global - context->vector_begin);
    for (PetscMPIInt source = 0; source < context->ranks; ++source)
        for (PetscInt global = context->vector_offsets[source];
             global < context->vector_offsets[source + 1]; ++global)
        {
            const PetscInt j = global / mx;
            if (owner_of(j, context->y_offsets) == context->rank)
            {
                ++plan.receive_counts[source];
                plan.receive_indices.push_back(
                    global % mx + mx * (j - context->y_begin));
            }
        }
    PetscCall(validate_receive_counts(context->communicator, &plan));
    PetscCall(finalize_plan(context->communicator, &plan));
    PetscCall(reverse_plan(context->communicator, plan,
        &context->y_to_petsc));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode build_y_x_plan(FastDiagonalizationContext2D *context)
{
    PetscFunctionBeginUser;
    const PetscInt mx = context->x.size;
    auto &plan = context->y_to_x;
    plan.send_counts.assign(context->ranks, 0);
    plan.receive_counts.assign(context->ranks, 0);
    for (PetscMPIInt destination = 0; destination < context->ranks;
         ++destination)
        for (PetscInt j = context->y_begin; j < context->y_end; ++j)
            for (PetscInt i = context->x_offsets[destination];
                 i < context->x_offsets[destination + 1]; ++i)
            {
                ++plan.send_counts[destination];
                plan.send_indices.push_back(i + mx * (j-context->y_begin));
            }
    const PetscInt local_mx = context->x_end - context->x_begin;
    for (PetscMPIInt source = 0; source < context->ranks; ++source)
        for (PetscInt j = context->y_offsets[source];
             j < context->y_offsets[source + 1]; ++j)
            for (PetscInt i = context->x_begin; i < context->x_end; ++i)
            {
                ++plan.receive_counts[source];
                plan.receive_indices.push_back(
                    i - context->x_begin + local_mx * j);
            }
    PetscCall(validate_receive_counts(context->communicator, &plan));
    PetscCall(finalize_plan(context->communicator, &plan));
    PetscCall(reverse_plan(context->communicator, plan, &context->x_to_y));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscInt detected_blas_threads()
{
    for (const char *name : {"MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "BLIS_NUM_THREADS", "OMP_NUM_THREADS"})
        if (const char *value = std::getenv(name))
        {
            const long parsed = std::strtol(value, nullptr, 10);
            if (parsed > 0 && parsed <= std::numeric_limits<PetscInt>::max())
                return static_cast<PetscInt>(parsed);
        }
    return -1;
}

PetscErrorCode broadcast_eigensystem(MPI_Comm comm, const PetscMPIInt rank,
    FastDiagonalizationEigensystem1D *system)
{
    PetscFunctionBeginUser;
    PetscCallMPI(MPI_Bcast(&system->size, 1, MPIU_INT, 0, comm));
    PetscCheck(system->size > 0, comm, PETSC_ERR_ARG_SIZ,
        "FD received an invalid 1D eigensystem size");
    PetscInt square_petsc = 0;
    PetscCall(PetscIntMultError(
        system->size, system->size, &square_petsc));
    const std::size_t square = static_cast<std::size_t>(square_petsc);
    if (rank != 0)
    {
        system->eigenvectors.resize(square);
        system->eigenvalues.resize(system->size);
    }
    PetscMPIInt square_count = 0;
    PetscMPIInt linear_count = 0;
    PetscCall(PetscMPIIntCast(square_petsc, &square_count));
    PetscCall(PetscMPIIntCast(system->size, &linear_count));
    PetscCallMPI(MPI_Bcast(system->eigenvectors.data(), square_count,
        MPIU_SCALAR, 0, comm));
    PetscCallMPI(MPI_Bcast(system->eigenvalues.data(), linear_count,
        MPIU_REAL, 0, comm));
    PetscReal diagnostics[4] = {system->derivative_symmetry_error,
        system->mass_symmetry_error, system->eigen_residual,
        system->mass_orthogonality_error};
    PetscCallMPI(MPI_Bcast(diagnostics, 4, MPIU_REAL, 0, comm));
    system->derivative_symmetry_error = diagnostics[0];
    system->mass_symmetry_error = diagnostics[1];
    system->eigen_residual = diagnostics[2];
    system->mass_orthogonality_error = diagnostics[3];
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

namespace
{
PetscErrorCode setup_impl(const MPI_Comm comm,
    const FastDiagonalizationOptions2D &options, Vec layout_template,
    FastDiagonalizationContext2D *context)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr, comm, PETSC_ERR_ARG_NULL,
        "FD context must not be null");
    PetscCheck(!context->setup_complete, comm, PETSC_ERR_ARG_WRONGSTATE,
        "FD context setup may be performed only once");
    PetscCallMPI(MPI_Comm_rank(comm, &context->rank));
    PetscCallMPI(MPI_Comm_size(comm, &context->ranks));
    PetscCheck(layout_template != nullptr || context->ranks == 1, comm,
        PETSC_ERR_ARG_NULL,
        "Distributed FD setup requires a PETSc Vec layout template");
    PetscCheck(!options.retain_1d_operators || context->ranks == 1, comm,
        PETSC_ERR_SUP,
        "Retained 1D operators are a serial validation-only FD option");
    PetscCheck(options.degree >= 2, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "FD requires polynomial degree p>=2");
    PetscCheck(options.length_x > 0.0 && options.length_y > 0.0 &&
        std::isfinite(options.length_x) && std::isfinite(options.length_y),
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "FD physical rectangle lengths must be finite and positive");
    PetscCheck(options.validation_tolerance > 0.0 &&
        std::isfinite(options.validation_tolerance), comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "FD validation tolerance must be finite and positive");
    PetscCall(check_reference_interval(
        options.degree, options.knots[0], "x"));
    PetscCall(check_reference_interval(
        options.degree, options.knots[1], "y"));

    PetscLogDouble setup_begin = 0.0;
    PetscLogDouble phase_begin = 0.0;
    PetscLogDouble phase_end = 0.0;
    PetscCall(PetscTime(&setup_begin));
    context->communicator = comm;
    context->options = options;
    context->alpha = options.length_y / options.length_x;
    context->beta = options.length_x / options.length_y;
    PetscMPIInt root_error = PETSC_SUCCESS;
    if (context->rank == 0)
    {
        root_error = build_eigensystem(options.degree, options.knots[0],
            options.operator_source,
            options.validation_tolerance, options.retain_1d_operators,
            &context->x, &context->statistics.assembly_1d_seconds,
            &context->statistics.eigendecomposition_seconds);
        if (root_error == PETSC_SUCCESS)
        {
            context->statistics.eigensolve_calls = 1;
            root_error = build_eigensystem(options.degree, options.knots[1],
                options.operator_source,
                options.validation_tolerance, options.retain_1d_operators,
                &context->y, &context->statistics.assembly_1d_seconds,
                &context->statistics.eigendecomposition_seconds);
        }
        if (root_error == PETSC_SUCCESS)
            context->statistics.eigensolve_calls = 2;
    }
    PetscCallMPI(MPI_Bcast(&root_error, 1, MPI_INT, 0, comm));
    PetscCheck(root_error == PETSC_SUCCESS, comm, root_error,
        "FD rank-0 one-dimensional eigensystem setup failed");
    // Keep root-only construction/eigensolve disjoint from the collective
    // broadcast category; otherwise non-root waiting would be double-counted.
    PetscCallMPI(MPI_Barrier(comm));
    PetscCall(PetscTime(&phase_begin));
    PetscCall(broadcast_eigensystem(comm, context->rank, &context->x));
    PetscCall(broadcast_eigensystem(comm, context->rank, &context->y));
    PetscReal weights[2] = {context->alpha, context->beta};
    PetscCallMPI(MPI_Bcast(weights, 2, MPIU_REAL, 0, comm));
    context->alpha = weights[0];
    context->beta = weights[1];
    PetscCall(PetscTime(&phase_end));
    context->statistics.broadcast_seconds = phase_end - phase_begin;

    PetscCheck(context->ranks <= context->x.size &&
        context->ranks <= context->y.size, comm, PETSC_ERR_SUP,
        "FD two-slab backend requires MPI ranks <= min(mx,my); got %d "
        "ranks for mx=%" PetscInt_FMT ", my=%" PetscInt_FMT,
        static_cast<int>(context->ranks), context->x.size, context->y.size);
    for (PetscInt j = 0; j < context->y.size; ++j)
        for (PetscInt i = 0; i < context->x.size; ++i)
        {
            const PetscReal denominator =
                context->alpha * context->x.eigenvalues[i] +
                context->beta * context->y.eigenvalues[j];
            PetscCheck(std::isfinite(denominator) && denominator > 0.0,
                comm, PETSC_ERR_FP,
                "FD diagonal denominator is not finite and positive");
        }

    PetscCall(PetscTime(&phase_begin));
    context->x_offsets = balanced_offsets(context->x.size, context->ranks);
    context->y_offsets = balanced_offsets(context->y.size, context->ranks);
    context->x_begin = context->x_offsets[context->rank];
    context->x_end = context->x_offsets[context->rank + 1];
    context->y_begin = context->y_offsets[context->rank];
    context->y_end = context->y_offsets[context->rank + 1];
    PetscInt global_size = 0;
    PetscCall(PetscIntMultError(
        context->x.size, context->y.size, &global_size));
    if (layout_template != nullptr)
    {
        PetscMPIInt communicator_relation = MPI_UNEQUAL;
        PetscCallMPI(MPI_Comm_compare(comm,
            PetscObjectComm(reinterpret_cast<PetscObject>(layout_template)),
            &communicator_relation));
        PetscCheck(communicator_relation == MPI_IDENT ||
            communicator_relation == MPI_CONGRUENT, comm,
            PETSC_ERR_ARG_INCOMP,
            "FD Vec template does not use the PC/KSP communicator");
        PetscInt vector_size = 0;
        PetscInt local_size = 0;
        PetscCall(VecGetSize(layout_template, &vector_size));
        PetscCall(VecGetLocalSize(layout_template, &local_size));
        PetscCall(VecGetOwnershipRange(layout_template,
            &context->vector_begin, &context->vector_end));
        PetscCheck(vector_size == global_size, comm, PETSC_ERR_ARG_SIZ,
            "FD Vec global size does not equal mx*my");
        std::vector<PetscInt> local_sizes(context->ranks, 0);
        PetscCallMPI(MPI_Allgather(&local_size, 1, MPIU_INT,
            local_sizes.data(), 1, MPIU_INT, comm));
        context->vector_offsets.assign(
            static_cast<std::size_t>(context->ranks) + 1, 0);
        for (PetscMPIInt rank = 0; rank < context->ranks; ++rank)
            context->vector_offsets[rank + 1] =
                context->vector_offsets[rank] + local_sizes[rank];
        const PetscMPIInt local_layout_valid =
            context->vector_offsets.back() == global_size &&
            context->vector_begin == context->vector_offsets[context->rank] &&
            context->vector_end == context->vector_offsets[context->rank + 1];
        PetscMPIInt layout_valid = 0;
        PetscCallMPI(MPI_Allreduce(&local_layout_valid, &layout_valid, 1,
            MPI_INT, MPI_MIN, comm));
        PetscCheck(layout_valid, comm, PETSC_ERR_ARG_INCOMP,
            "FD requires a standard contiguous PETSc Vec ownership layout");
    }
    else
    {
        context->vector_begin = 0;
        context->vector_end = global_size;
        context->vector_offsets = {0, global_size};
    }
    const PetscInt local_y_entries =
        context->x.size * (context->y_end - context->y_begin);
    const PetscInt local_x_entries =
        (context->x_end - context->x_begin) * context->y.size;
    const PetscInt local_exchange_entries = std::max({local_y_entries,
        local_x_entries, context->vector_end - context->vector_begin});
    PetscInt maximum_exchange_entries = 0;
    PetscCallMPI(MPI_Allreduce(&local_exchange_entries,
        &maximum_exchange_entries, 1, MPIU_INT, MPI_MAX, comm));
    PetscMPIInt checked_mpi_count = 0;
    PetscCall(PetscMPIIntCast(
        maximum_exchange_entries, &checked_mpi_count));
    (void)checked_mpi_count;
    context->work_first.assign(local_y_entries, 0.0);
    context->work_second.assign(local_y_entries, 0.0);
    context->x_work_first.assign(local_x_entries, 0.0);
    context->x_work_second.assign(local_x_entries, 0.0);
    context->diagonal_inverse.resize(local_x_entries);
    const PetscInt local_mx = context->x_end - context->x_begin;
    for (PetscInt j = 0; j < context->y.size; ++j)
        for (PetscInt local_i = 0; local_i < local_mx; ++local_i)
        {
            const PetscInt i = context->x_begin + local_i;
            context->diagonal_inverse[local_i + local_mx * j] = 1.0 /
                (context->alpha * context->x.eigenvalues[i] +
                 context->beta * context->y.eigenvalues[j]);
        }
    PetscCall(build_vector_y_plan(context));
    PetscCall(build_y_x_plan(context));
    PetscCall(PetscTime(&phase_end));
    context->statistics.communication_plan_seconds = phase_end - phase_begin;

    context->statistics.setup_calls = 1;
    context->statistics.blas_threads = detected_blas_threads();
    const std::size_t scalar_entries = context->x.eigenvectors.size() +
        context->y.eigenvectors.size() + context->work_first.size() +
        context->work_second.size() + context->x_work_first.size() +
        context->x_work_second.size() +
        context->petsc_to_y.send_buffer.size() +
        context->petsc_to_y.receive_buffer.size() +
        context->y_to_petsc.send_buffer.size() +
        context->y_to_petsc.receive_buffer.size() +
        context->y_to_x.send_buffer.size() +
        context->y_to_x.receive_buffer.size() +
        context->x_to_y.send_buffer.size() +
        context->x_to_y.receive_buffer.size() +
        context->x.derivative_operator.size() +
        context->x.mass_operator.size() +
        context->y.derivative_operator.size() +
        context->y.mass_operator.size();
    const std::size_t real_entries = context->x.eigenvalues.size() +
        context->y.eigenvalues.size() + context->diagonal_inverse.size();
    const std::size_t knot_entries = context->options.knots[0].size() +
        context->options.knots[1].size();
    const std::size_t index_entries = context->x_offsets.size() +
        context->y_offsets.size() + context->vector_offsets.size() +
        context->petsc_to_y.send_indices.size() +
        context->petsc_to_y.receive_indices.size() +
        context->y_to_petsc.send_indices.size() +
        context->y_to_petsc.receive_indices.size() +
        context->y_to_x.send_indices.size() +
        context->y_to_x.receive_indices.size() +
        context->x_to_y.send_indices.size() +
        context->x_to_y.receive_indices.size();
    context->statistics.estimated_memory_bytes =
        static_cast<PetscLogDouble>(sizeof(*context) +
            scalar_entries * sizeof(PetscScalar) +
            real_entries * sizeof(PetscReal) +
            knot_entries * sizeof(double) +
            index_entries * sizeof(PetscInt));
    PetscLogDouble setup_end = 0.0;
    PetscCall(PetscTime(&setup_end));
    context->statistics.setup_seconds = setup_end - setup_begin;
    context->setup_complete = true;
    PetscFunctionReturn(PETSC_SUCCESS);
}
} // namespace

PetscErrorCode setup_fast_diagonalization_2d(const MPI_Comm comm,
    const FastDiagonalizationOptions2D &options,
    FastDiagonalizationContext2D *context)
{
    return setup_impl(comm, options, nullptr, context);
}

PetscErrorCode setup_fast_diagonalization_2d(const MPI_Comm comm,
    const FastDiagonalizationOptions2D &options, Vec layout_template,
    FastDiagonalizationContext2D *context)
{
    return setup_impl(comm, options, layout_template, context);
}

PetscErrorCode apply_fast_diagonalization_2d(
    FastDiagonalizationContext2D *context,
    const PetscScalar *input, PetscScalar *output)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && input != nullptr && output != nullptr,
        PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "FD context and vector arrays must not be null");
    PetscCheck(context->setup_complete, PETSC_COMM_SELF,
        PETSC_ERR_ARG_WRONGSTATE, "FD context has not been set up");
    PetscCheck(context->ranks == 1, PETSC_COMM_SELF, PETSC_ERR_SUP,
        "Raw-array FD apply is the independent serial oracle only");
    PetscCheck(input != output, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
        "FD input and output arrays must not alias");
    const PetscInt mx = context->x.size;
    const PetscInt my = context->y.size;
    PetscLogDouble begin = 0.0;
    PetscLogDouble end = 0.0;
    PetscCall(PetscTime(&begin));
    PetscCall(gemm('T', 'N', mx, my, mx,
        context->x.eigenvectors.data(), mx, input, mx,
        context->work_first.data(), mx));
    PetscCall(gemm('N', 'N', mx, my, my,
        context->work_first.data(), mx,
        context->y.eigenvectors.data(), my,
        context->work_second.data(), mx));
    for (PetscInt j = 0; j < my; ++j)
        for (PetscInt i = 0; i < mx; ++i)
        {
            const PetscReal denominator =
                context->alpha * context->x.eigenvalues[i] +
                context->beta * context->y.eigenvalues[j];
            context->work_second[i + mx * j] /= denominator;
        }
    PetscCall(gemm('N', 'N', mx, my, mx,
        context->x.eigenvectors.data(), mx,
        context->work_second.data(), mx,
        context->work_first.data(), mx));
    PetscCall(gemm('N', 'T', mx, my, my,
        context->work_first.data(), mx,
        context->y.eigenvectors.data(), my, output, mx));
    PetscCall(PetscTime(&end));
    ++context->statistics.apply_calls;
    context->statistics.apply_total_seconds += end - begin;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode apply_fast_diagonalization_2d(
    FastDiagonalizationContext2D *context, Vec input, Vec output)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && input != nullptr && output != nullptr,
        PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "FD context and PETSc vectors must not be null");
    PetscCheck(input != output, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
        "FD input and output PETSc vectors must not alias");
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(input));
    PetscCheck(context->setup_complete, comm, PETSC_ERR_ARG_WRONGSTATE,
        "FD context has not been set up");
    PetscMPIInt communicator_relation = MPI_UNEQUAL;
    PetscCallMPI(MPI_Comm_compare(
        comm, context->communicator, &communicator_relation));
    PetscCheck(communicator_relation == MPI_IDENT ||
        communicator_relation == MPI_CONGRUENT, comm, PETSC_ERR_ARG_INCOMP,
        "FD apply Vec does not use the cached PC/KSP communicator");
    PetscInt input_size = 0;
    PetscInt output_size = 0;
    PetscCall(VecGetSize(input, &input_size));
    PetscCall(VecGetSize(output, &output_size));
    PetscInt expected = 0;
    PetscCall(PetscIntMultError(
        context->x.size, context->y.size, &expected));
    PetscCheck(input_size == expected && output_size == expected, comm,
        PETSC_ERR_ARG_SIZ,
        "FD vectors do not match the x-fast mx*my free space");
    PetscInt input_begin = 0, input_end = 0, output_begin = 0, output_end = 0;
    PetscCall(VecGetOwnershipRange(input, &input_begin, &input_end));
    PetscCall(VecGetOwnershipRange(output, &output_begin, &output_end));
    const PetscMPIInt local_layout_valid =
        input_begin == context->vector_begin &&
        input_end == context->vector_end && output_begin == input_begin &&
        output_end == input_end;
    PetscMPIInt layout_valid = 0;
    PetscCallMPI(MPI_Allreduce(&local_layout_valid, &layout_valid, 1,
        MPI_INT, MPI_MIN, comm));
    PetscCheck(layout_valid, comm, PETSC_ERR_ARG_INCOMP,
        "FD input/output ownership differs from the cached setup layout");
    const PetscInt mx = context->x.size;
    const PetscInt my = context->y.size;
    const PetscInt local_my = context->y_end - context->y_begin;
    const PetscInt local_mx = context->x_end - context->x_begin;
    const PetscScalar *input_array = nullptr;
    PetscScalar *output_array = nullptr;
    PetscLogDouble total_begin = 0.0, begin = 0.0, end = 0.0;
    PetscCall(PetscTime(&total_begin));
    PetscCall(VecGetArrayRead(input, &input_array));
    PetscCall(VecGetArray(output, &output_array));

    PetscCall(PetscTime(&begin));
    PetscCall(execute_exchange(comm, &context->petsc_to_y, input_array,
        context->work_first.data()));
    PetscCall(PetscTime(&end));
    context->statistics.petsc_to_slab_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(gemm('T', 'N', mx, local_my, mx,
        context->x.eigenvectors.data(), mx, context->work_first.data(), mx,
        context->work_second.data(), mx));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(execute_exchange(comm, &context->y_to_x,
        context->work_second.data(), context->x_work_first.data()));
    PetscCall(PetscTime(&end));
    context->statistics.slab_transpose_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(gemm('N', 'N', local_mx, my, my,
        context->x_work_first.data(), local_mx,
        context->y.eigenvectors.data(), my,
        context->x_work_second.data(), local_mx));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    for (PetscInt j = 0; j < my; ++j)
        for (PetscInt local_i = 0; local_i < local_mx; ++local_i)
        {
            const PetscInt entry = local_i + local_mx * j;
            context->x_work_second[entry] *=
                context->diagonal_inverse[entry];
        }
    PetscCall(PetscTime(&end));
    context->statistics.diagonal_scale_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(gemm('N', 'T', local_mx, my, my,
        context->x_work_second.data(), local_mx,
        context->y.eigenvectors.data(), my,
        context->x_work_first.data(), local_mx));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(execute_exchange(comm, &context->x_to_y,
        context->x_work_first.data(), context->work_second.data()));
    PetscCall(PetscTime(&end));
    context->statistics.slab_transpose_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(gemm('N', 'N', mx, local_my, mx,
        context->x.eigenvectors.data(), mx, context->work_second.data(), mx,
        context->work_first.data(), mx));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    PetscCall(execute_exchange(comm, &context->y_to_petsc,
        context->work_first.data(), output_array));
    PetscCall(PetscTime(&end));
    context->statistics.slab_to_petsc_seconds += end - begin;

    PetscCall(VecRestoreArray(output, &output_array));
    PetscCall(VecRestoreArrayRead(input, &input_array));
    ++context->statistics.apply_calls;
    context->statistics.apply_total_seconds += end - total_begin;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode fast_diagonalization_layout_round_trip(
    FastDiagonalizationContext2D *context, Vec input, Vec output)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && context->setup_complete,
        PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
        "FD context has not been set up");
    PetscCheck(input != output, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
        "FD layout round-trip vectors must not alias");
    const MPI_Comm comm = context->communicator;
    const PetscScalar *input_array = nullptr;
    PetscScalar *output_array = nullptr;
    PetscCall(VecGetArrayRead(input, &input_array));
    PetscCall(VecGetArray(output, &output_array));
    PetscCall(execute_exchange(comm, &context->petsc_to_y, input_array,
        context->work_first.data()));
    PetscCall(execute_exchange(comm, &context->y_to_x,
        context->work_first.data(), context->x_work_first.data()));
    PetscCall(execute_exchange(comm, &context->x_to_y,
        context->x_work_first.data(), context->work_second.data()));
    PetscCall(execute_exchange(comm, &context->y_to_petsc,
        context->work_second.data(), output_array));
    PetscCall(VecRestoreArray(output, &output_array));
    PetscCall(VecRestoreArrayRead(input, &input_array));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscLogDouble fast_diagonalization_apply_average_seconds(
    const FastDiagonalizationContext2D &context) noexcept
{
    return context.statistics.apply_calls > 0 ?
        context.statistics.apply_total_seconds /
            static_cast<PetscLogDouble>(context.statistics.apply_calls) :
        0.0;
}

PetscErrorCode setup_fast_diagonalization_3d(const MPI_Comm comm,
    const FastDiagonalizationOptions3D &options, Vec layout_template,
    FastDiagonalizationContext3D *context)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && layout_template != nullptr, comm,
        PETSC_ERR_ARG_NULL, "3D FD context and Vec template must not be null");
    PetscCheck(!context->setup_complete, comm, PETSC_ERR_ARG_WRONGSTATE,
        "3D FD context setup may be performed only once");
    PetscCheck(options.degree >= 2, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "3D FD requires polynomial degree p>=2");
    PetscCheck(!options.retain_1d_operators, comm, PETSC_ERR_SUP,
        "Retained 1D operators are not supported by distributed 3D FD");
    for (int direction = 0; direction < 3; ++direction)
    {
        PetscCheck(options.lengths[direction] > 0.0 &&
            std::isfinite(options.lengths[direction]), comm,
            PETSC_ERR_ARG_OUTOFRANGE,
            "3D FD box lengths must be finite and positive");
        PetscCall(check_reference_interval(options.degree,
            options.knots[direction], direction == 0 ? "x" :
                (direction == 1 ? "y" : "z")));
    }
    PetscCheck(options.validation_tolerance > 0.0 &&
        std::isfinite(options.validation_tolerance), comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "3D FD validation tolerance must be finite and positive");

    PetscLogDouble setup_begin = 0.0, phase_begin = 0.0, phase_end = 0.0;
    PetscCall(PetscTime(&setup_begin));
    PetscCallMPI(MPI_Comm_rank(comm, &context->rank));
    PetscCallMPI(MPI_Comm_size(comm, &context->ranks));
    context->communicator = comm;
    context->options = options;
    const double lx = options.lengths[0];
    const double ly = options.lengths[1];
    const double lz = options.lengths[2];
    context->weights = {ly * lz / lx, lx * lz / ly, lx * ly / lz};

    PetscMPIInt root_error = PETSC_SUCCESS;
    if (context->rank == 0)
    {
        FastDiagonalizationEigensystem1D *systems[3] = {
            &context->x, &context->y, &context->z};
        for (int direction = 0;
             direction < 3 && root_error == PETSC_SUCCESS; ++direction)
        {
            root_error = build_eigensystem(options.degree,
                options.knots[direction], options.operator_source,
                options.validation_tolerance, false, systems[direction],
                &context->statistics.assembly_1d_seconds,
                &context->statistics.eigendecomposition_seconds);
            if (root_error == PETSC_SUCCESS)
                ++context->statistics.eigensolve_calls;
        }
    }
    PetscCallMPI(MPI_Bcast(&root_error, 1, MPI_INT, 0, comm));
    PetscCheck(root_error == PETSC_SUCCESS, comm, root_error,
        "3D FD rank-0 one-dimensional eigensystem setup failed");
    PetscCallMPI(MPI_Barrier(comm));
    PetscCall(PetscTime(&phase_begin));
    PetscCall(broadcast_eigensystem(comm, context->rank, &context->x));
    PetscCall(broadcast_eigensystem(comm, context->rank, &context->y));
    PetscCall(broadcast_eigensystem(comm, context->rank, &context->z));
    PetscCallMPI(MPI_Bcast(
        context->weights.data(), 3, MPIU_REAL, 0, comm));
    PetscCall(PetscTime(&phase_end));
    context->statistics.broadcast_seconds = phase_end - phase_begin;

    PetscInt xy = 0, global_size = 0;
    PetscCall(PetscIntMultError(context->x.size, context->y.size, &xy));
    PetscCall(PetscIntMultError(xy, context->z.size, &global_size));
    PetscInt vector_size = 0, local_size = 0;
    PetscCall(VecGetSize(layout_template, &vector_size));
    PetscCall(VecGetLocalSize(layout_template, &local_size));
    PetscCall(VecGetOwnershipRange(layout_template,
        &context->vector_begin, &context->vector_end));
    PetscCheck(vector_size == global_size, comm, PETSC_ERR_ARG_SIZ,
        "3D FD Vec global size does not equal mx*my*mz");

    PetscCall(PetscTime(&phase_begin));
    std::vector<PetscInt> local_sizes(context->ranks, 0);
    PetscCallMPI(MPI_Allgather(&local_size, 1, MPIU_INT,
        local_sizes.data(), 1, MPIU_INT, comm));
    context->vector_counts.resize(context->ranks);
    context->vector_displacements.resize(context->ranks);
    PetscInt running = 0;
    for (PetscMPIInt rank = 0; rank < context->ranks; ++rank)
    {
        PetscCall(PetscMPIIntCast(
            local_sizes[rank], &context->vector_counts[rank]));
        PetscCall(PetscMPIIntCast(
            running, &context->vector_displacements[rank]));
        running += local_sizes[rank];
    }
    PetscCheck(running == global_size &&
        context->vector_begin ==
            context->vector_displacements[context->rank] &&
        context->vector_end - context->vector_begin == local_size,
        comm, PETSC_ERR_ARG_INCOMP,
        "3D FD requires a standard contiguous PETSc Vec ownership layout");
    PetscMPIInt global_mpi_count = 0;
    PetscCall(PetscMPIIntCast(global_size, &global_mpi_count));
    (void)global_mpi_count;
    context->gathered.assign(global_size, 0.0);
    context->work_first.assign(global_size, 0.0);
    context->work_second.assign(global_size, 0.0);
    context->diagonal_inverse.resize(global_size);
    for (PetscInt k = 0; k < context->z.size; ++k)
        for (PetscInt j = 0; j < context->y.size; ++j)
            for (PetscInt i = 0; i < context->x.size; ++i)
            {
                const PetscInt entry = i + context->x.size *
                    (j + context->y.size * k);
                const PetscReal denominator =
                    context->weights[0] * context->x.eigenvalues[i] +
                    context->weights[1] * context->y.eigenvalues[j] +
                    context->weights[2] * context->z.eigenvalues[k];
                PetscCheck(std::isfinite(denominator) && denominator > 0.0,
                    comm, PETSC_ERR_FP,
                    "3D FD diagonal denominator is not finite and positive");
                context->diagonal_inverse[entry] = 1.0 / denominator;
            }
    PetscCall(PetscTime(&phase_end));
    context->statistics.communication_plan_seconds = phase_end - phase_begin;

    context->statistics.setup_calls = 1;
    context->statistics.blas_threads = detected_blas_threads();
    const std::size_t scalar_entries = context->x.eigenvectors.size() +
        context->y.eigenvectors.size() + context->z.eigenvectors.size() +
        context->gathered.size() + context->work_first.size() +
        context->work_second.size();
    const std::size_t real_entries = context->x.eigenvalues.size() +
        context->y.eigenvalues.size() + context->z.eigenvalues.size() +
        context->diagonal_inverse.size();
    const std::size_t knot_entries = options.knots[0].size() +
        options.knots[1].size() + options.knots[2].size();
    context->statistics.estimated_memory_bytes =
        static_cast<PetscLogDouble>(sizeof(*context) +
            scalar_entries * sizeof(PetscScalar) +
            real_entries * sizeof(PetscReal) +
            knot_entries * sizeof(double) +
            (context->vector_counts.size() +
             context->vector_displacements.size()) * sizeof(PetscMPIInt));
    PetscLogDouble setup_end = 0.0;
    PetscCall(PetscTime(&setup_end));
    context->statistics.setup_seconds = setup_end - setup_begin;
    context->setup_complete = true;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode apply_fast_diagonalization_3d(
    FastDiagonalizationContext3D *context, Vec input, Vec output)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && input != nullptr && output != nullptr,
        PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "3D FD context and vectors must not be null");
    PetscCheck(context->setup_complete,
        PetscObjectComm(reinterpret_cast<PetscObject>(input)),
        PETSC_ERR_ARG_WRONGSTATE, "3D FD context has not been set up");
    PetscCheck(input != output, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
        "3D FD input and output vectors must not alias");
    const MPI_Comm comm = context->communicator;
    PetscInt input_begin = 0, input_end = 0, output_begin = 0, output_end = 0;
    PetscCall(VecGetOwnershipRange(input, &input_begin, &input_end));
    PetscCall(VecGetOwnershipRange(output, &output_begin, &output_end));
    PetscCheck(input_begin == context->vector_begin &&
        input_end == context->vector_end && output_begin == input_begin &&
        output_end == input_end, comm, PETSC_ERR_ARG_INCOMP,
        "3D FD input/output ownership differs from setup layout");

    const PetscInt mx = context->x.size;
    const PetscInt my = context->y.size;
    const PetscInt mz = context->z.size;
    const PetscInt xy = mx * my;
    const PetscScalar *input_array = nullptr;
    PetscScalar *output_array = nullptr;
    PetscLogDouble total_begin = 0.0, begin = 0.0, end = 0.0;
    PetscCall(PetscTime(&total_begin));
    PetscCall(VecGetArrayRead(input, &input_array));
    PetscCall(VecGetArray(output, &output_array));

    PetscCall(PetscTime(&begin));
    PetscCallMPI(MPI_Allgatherv(input_array,
        context->vector_counts[context->rank], MPIU_SCALAR,
        context->gathered.data(), context->vector_counts.data(),
        context->vector_displacements.data(), MPIU_SCALAR, comm));
    PetscCall(PetscTime(&end));
    context->statistics.petsc_to_slab_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    // Forward tensor transform: Ux^T, then Uy^T, then Uz^T. With x-fast
    // column-major storage, the latter two are right multiplications by U.
    PetscCall(gemm('T', 'N', mx, my * mz, mx,
        context->x.eigenvectors.data(), mx, context->gathered.data(), mx,
        context->work_first.data(), mx));
    for (PetscInt k = 0; k < mz; ++k)
        PetscCall(gemm('N', 'N', mx, my, my,
            context->work_first.data() + static_cast<std::size_t>(xy) * k,
            mx, context->y.eigenvectors.data(), my,
            context->work_second.data() + static_cast<std::size_t>(xy) * k,
            mx));
    PetscCall(gemm('N', 'N', xy, mz, mz, context->work_second.data(), xy,
        context->z.eigenvectors.data(), mz, context->work_first.data(), xy));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    for (std::size_t entry = 0; entry < context->work_first.size(); ++entry)
        context->work_first[entry] *= context->diagonal_inverse[entry];
    PetscCall(PetscTime(&end));
    context->statistics.diagonal_scale_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    // Backward tensor transform: Uz, Uy, Ux in the original coefficient
    // ordering (right multiplication by transposes for z and y).
    PetscCall(gemm('N', 'T', xy, mz, mz, context->work_first.data(), xy,
        context->z.eigenvectors.data(), mz, context->work_second.data(), xy));
    for (PetscInt k = 0; k < mz; ++k)
        PetscCall(gemm('N', 'T', mx, my, my,
            context->work_second.data() + static_cast<std::size_t>(xy) * k,
            mx, context->y.eigenvectors.data(), my,
            context->work_first.data() + static_cast<std::size_t>(xy) * k,
            mx));
    PetscCall(gemm('N', 'N', mx, my * mz, mx,
        context->x.eigenvectors.data(), mx, context->work_first.data(), mx,
        context->work_second.data(), mx));
    PetscCall(PetscTime(&end));
    context->statistics.gemm_seconds += end - begin;

    PetscCall(PetscTime(&begin));
    std::copy(context->work_second.begin() + context->vector_begin,
        context->work_second.begin() + context->vector_end, output_array);
    PetscCall(PetscTime(&end));
    context->statistics.slab_to_petsc_seconds += end - begin;
    PetscCall(VecRestoreArray(output, &output_array));
    PetscCall(VecRestoreArrayRead(input, &input_array));
    ++context->statistics.apply_calls;
    context->statistics.apply_total_seconds += end - total_begin;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscLogDouble fast_diagonalization_apply_average_seconds(
    const FastDiagonalizationContext3D &context) noexcept
{
    return context.statistics.apply_calls > 0 ?
        context.statistics.apply_total_seconds /
            static_cast<PetscLogDouble>(context.statistics.apply_calls) :
        0.0;
}

} // namespace lor
