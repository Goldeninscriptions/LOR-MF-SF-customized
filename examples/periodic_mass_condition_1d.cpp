#include "Assembly/PeriodicGrevilleMassPreconditioner.hpp"
#include "Element/PeriodicBSplineBasis1D.hpp"
#include "Solver/GeneralizedConditionNumber.hpp"

#include <slepceps.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

PetscErrorCode sparse_to_sequential_mat(
    const lor::SparseMatrix1D &source, Mat *matrix)
{
    PetscFunctionBeginUser;
    PetscInt maximum_row = 1;
    for (const auto &row : source.rows)
        maximum_row = std::max<PetscInt>(maximum_row, row.size());
    PetscCall(MatCreateSeqAIJ(PETSC_COMM_WORLD, source.size(), source.size(),
        maximum_row, nullptr, matrix));
    for (PetscInt row = 0; row < source.size(); ++row)
        for (const auto &entry : source.rows[row])
            PetscCall(MatSetValue(*matrix, row, entry.first,
                entry.second, INSERT_VALUES));
    PetscCall(MatAssemblyBegin(*matrix, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(*matrix, MAT_FINAL_ASSEMBLY));
    PetscCall(MatSetOption(*matrix, MAT_SYMMETRIC, PETSC_TRUE));
    PetscCall(MatSetOption(*matrix, MAT_SPD, PETSC_TRUE));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode configure_direct_lu(KSP ksp, void *)
{
    PetscFunctionBeginUser;
    PetscCall(KSPSetType(ksp, KSPPREONLY));
    PC pc = nullptr;
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCSetType(pc, PCLU));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PETSC_COMM_WORLD;
    int ranks = 1;
    int rank = 0;
    PetscCallMPI(MPI_Comm_size(comm, &ranks));
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    PetscCheck(ranks == 1, comm, PETSC_ERR_SUP,
        "periodic_mass_condition_1d requires exactly one MPI rank");

    PetscInt degree = 0;
    PetscInt elements = 0;
    PetscBool degree_set = PETSC_FALSE;
    PetscBool elements_set = PETSC_FALSE;
    PetscReal length = 1.0;
    PetscReal eps_tolerance = 1.0e-10;
    PetscInt eps_max_iterations = 10000;
    PetscInt eps_subspace_dimension = 40;
    char output_buffer[PETSC_MAX_PATH_LEN] =
        "periodic_mass_condition_1d.log";
    char eps_type_buffer[32] = "lapack";

    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-p",
        &degree, &degree_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-n",
        &elements, &elements_set));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-length",
        &length, nullptr));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-eps_tol",
        &eps_tolerance, nullptr));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-eps_max_it",
        &eps_max_iterations, nullptr));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-eps_ncv",
        &eps_subspace_dimension, nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-eps_type",
        eps_type_buffer, sizeof(eps_type_buffer), nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-output",
        output_buffer, sizeof(output_buffer), nullptr));

    PetscCheck(degree_set && degree >= 1, comm, PETSC_ERR_ARG_WRONG,
        "-p must specify a positive spline degree");
    PetscCheck(elements_set && elements > degree, comm,
        PETSC_ERR_ARG_WRONG,
        "-n must be greater than -p for the periodic basis");
    PetscCheck(length > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "-length must be positive");
    const std::string eps_type(eps_type_buffer);
    PetscCheck(eps_type == "lapack" || eps_type == "krylovschur", comm,
        PETSC_ERR_ARG_WRONG,
        "-eps_type must be lapack or krylovschur");

    // The shared condition-number helper reads independently prefixed EPS
    // options for the two extremes.  Keep both solves on the requested EPS
    // implementation so the result file has one unambiguous backend.
    PetscCall(PetscOptionsSetValue(nullptr, "-eigmin_eps_type",
        eps_type.c_str()));
    PetscCall(PetscOptionsSetValue(nullptr, "-eigmax_eps_type",
        eps_type.c_str()));

    std::vector<double> breakpoints(elements + 1, 0.0);
    for (PetscInt index = 0; index <= elements; ++index)
        breakpoints[index] = length * index / elements;

    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble construction_start = 0.0;
    PetscLogDouble construction_end = 0.0;
    PetscCall(PetscTime(&construction_start));
    lor::PeriodicGrevilleMassPreconditioner1D factors;
    try
    {
        factors = lor::build_periodic_greville_mass_preconditioner_1d(
            degree, lor::periodic_extended_knots_1d(degree, breakpoints));
    }
    catch (const std::exception &error)
    {
        SETERRQ(comm, PETSC_ERR_ARG_WRONG, "%s", error.what());
    }

    Mat spline_mass = nullptr;
    Mat transformed_mass = nullptr;
    PetscCall(sparse_to_sequential_mat(factors.spline_mass, &spline_mass));
    PetscCall(sparse_to_sequential_mat(
        factors.transformed_mass, &transformed_mass));
    PetscCall(PetscTime(&construction_end));
    const PetscLogDouble construction_time =
        construction_end - construction_start;

    lor::GeneralizedConditionResult result;
    PetscCall(lor::compute_generalized_condition_number(
        spline_mass, transformed_mass, eps_tolerance,
        eps_max_iterations, eps_subspace_dimension, &result,
        configure_direct_lu, nullptr));

    if (rank == 0)
    {
        std::ofstream output(output_buffer);
        PetscCheck(output.good(), comm, PETSC_ERR_FILE_OPEN,
            "Cannot open result file %s", output_buffer);
        output << std::setprecision(17)
               << "dimension = 1\n"
               << "operator_type = periodic_scalar_mass\n"
               << "knot_profile = uniform\n"
               << "knot_extension = "
                  "copy_last_p_spans_left_first_p_spans_right\n"
               << "boundary_rule = "
                  "periodic_identification_no_endpoint_removal\n"
               << "solution_space = periodic_p\n"
               << "greville_space = periodic_p\n"
               << "spectral_target = preconditioned\n"
               << "spectral_problem = generalized_hermitian_definite\n"
               << "generalized_equation = M v = lambda P_m v\n"
               << "spectral_backend = slepc_eps_full_1d\n"
               << "eps_type = " << eps_type << '\n'
               << "eps_min_spectral_transform = "
                  "shift_exact_metric_lu\n"
               << "eps_max_spectral_transform = "
                  "shift_exact_metric_lu\n"
               << "operator_representation = sequential_aij\n"
               << "p = " << degree << '\n'
               << "n = " << elements << '\n'
               << "elements = " << elements << '\n'
               << "h_parametric = " << 1.0 / elements << '\n'
               << "h = " << length / elements << '\n'
               << "period_length = " << length << '\n'
               << "dofs = " << elements << '\n'
               << "mpi_ranks = " << ranks << '\n'
               << "nnz_M = " << factors.spline_mass.nonzeros() << '\n'
               << "nnz_Mg = " << factors.greville_mass.nonzeros() << '\n'
               << "nnz_T = " << factors.collocation.nonzeros() << '\n'
               << "nnz_Pm = " << factors.transformed_mass.nonzeros() << '\n'
               << "lambda_min = " << result.lambda_min << '\n'
               << "lambda_max = " << result.lambda_max << '\n'
               << "condition_number = " << result.condition_number << '\n'
               << "eps_iterations_min = " << result.min_eps_iterations << '\n'
               << "eps_iterations_max = " << result.max_eps_iterations << '\n'
               << "eps_reason_min = " << result.min_convergence_reason << '\n'
               << "eps_reason_max = " << result.max_convergence_reason << '\n'
               << "eps_relative_error_min = "
               << result.min_eigenpair_error << '\n'
               << "eps_relative_error_max = "
               << result.max_eigenpair_error << '\n'
               << "eps_min_convergence_criterion = "
               << (result.min_converged_by_stability ?
                   "ritz_stability" : "residual") << '\n'
               << "time_construction_s = " << construction_time << '\n'
               << "time_eps_lambda_min_s = " << result.min_solve_time << '\n'
               << "time_eps_lambda_max_s = " << result.max_solve_time << '\n'
               << "time_eps_s = " << result.total_time << '\n'
               << "eigensolver_status = "
               << (result.converged ? "converged" : "not_converged")
               << '\n';
    }

    PetscCall(MatDestroy(&transformed_mass));
    PetscCall(MatDestroy(&spline_mass));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

int main(int argc, char **argv)
{
    SlepcInitialize(&argc, &argv, nullptr, nullptr);
    const PetscErrorCode error = run();
    SlepcFinalize();
    return error == PETSC_SUCCESS ? 0 : 1;
}
