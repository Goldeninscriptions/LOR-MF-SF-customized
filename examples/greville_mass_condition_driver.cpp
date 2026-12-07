#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Solver/DistributedGrevilleMassPC.hpp"
#include "Solver/GeneralizedConditionNumber.hpp"

#include <slepceps.h>

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace
{

long long nonzeros(const lor::SparseMatrix1D &matrix)
{
    long long result = 0;
    for (const auto &row : matrix.rows)
        result += static_cast<long long>(row.size());
    return result;
}

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PETSC_COMM_WORLD;
    PetscInt degree = 0;
    PetscInt ex = 0;
    PetscInt ey = 0;
    PetscInt square_elements = 0;
    PetscBool degree_set = PETSC_FALSE;
    PetscBool ex_set = PETSC_FALSE;
    PetscBool ey_set = PETSC_FALSE;
    PetscBool square_set = PETSC_FALSE;
    PetscBool restrict_dirichlet = PETSC_FALSE;
    char target_buffer[32] = "preconditioned";
    char output_buffer[PETSC_MAX_PATH_LEN] = "greville_mass_condition.log";
    PetscReal lx = 2.0;
    PetscReal ly = 1.0;
    PetscReal eps_tolerance = 1.0e-8;
    PetscInt eps_max_iterations = 10000;
    PetscInt eps_subspace_dimension = 40;

    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-p",
        &degree, &degree_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-n",
        &square_elements, &square_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ex", &ex, &ex_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ey", &ey, &ey_set));
    if (square_set)
    {
        if (!ex_set)
            ex = square_elements;
        if (!ey_set)
            ey = square_elements;
    }
    PetscCall(PetscOptionsGetBool(nullptr, nullptr, "-restrict_dirichlet",
        &restrict_dirichlet, nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-spectral_target",
        target_buffer, sizeof(target_buffer), nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-output",
        output_buffer, sizeof(output_buffer), nullptr));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-lx", &lx, nullptr));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-ly", &ly, nullptr));
    PetscCall(PetscOptionsGetReal(nullptr, nullptr, "-eps_tol",
        &eps_tolerance, nullptr));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-eps_max_it",
        &eps_max_iterations, nullptr));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-eps_ncv",
        &eps_subspace_dimension, nullptr));

    PetscCheck(degree_set && degree >= 1, comm, PETSC_ERR_ARG_WRONG,
        "-p must specify a positive spline degree");
    PetscCheck((square_set || ex_set) && ex >= 1, comm,
        PETSC_ERR_ARG_WRONG, "-ex (or -n) must be positive");
    PetscCheck((square_set || ey_set) && ey >= 1, comm,
        PETSC_ERR_ARG_WRONG, "-ey (or -n) must be positive");
    PetscCheck(lx > 0.0 && ly > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "-lx and -ly must be positive");
    const std::string spectral_target(target_buffer);
    PetscCheck(spectral_target == "mass" ||
        spectral_target == "preconditioner" ||
        spectral_target == "preconditioned", comm, PETSC_ERR_ARG_WRONG,
        "-spectral_target must be mass, preconditioner, or preconditioned");

    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble construction_start = 0.0;
    PetscLogDouble construction_end = 0.0;
    PetscCall(PetscTime(&construction_start));
    lor::GrevilleMassPreconditioner1D x_direction;
    lor::GrevilleMassPreconditioner1D y_direction;
    try
    {
        x_direction = lor::build_greville_mass_preconditioner_1d(
            degree, lor::open_uniform_knots_1d(degree, ex));
        y_direction = lor::build_greville_mass_preconditioner_1d(
            degree, lor::open_uniform_knots_1d(degree, ey));
        if (restrict_dirichlet)
        {
            x_direction =
                lor::restrict_greville_mass_preconditioner_endpoints(
                    x_direction);
            y_direction =
                lor::restrict_greville_mass_preconditioner_endpoints(
                    y_direction);
        }
    }
    catch (const std::exception &error)
    {
        SETERRQ(comm, PETSC_ERR_ARG_WRONG, "%s", error.what());
    }

    Mat high_operator = nullptr;
    Mat transformed_preconditioner = nullptr;
    if (spectral_target != "preconditioner")
        PetscCall(lor::create_distributed_tensor_mass_2d(
            comm, x_direction, y_direction, &high_operator));
    if (spectral_target != "mass")
        PetscCall(lor::create_distributed_tensor_greville_preconditioner_2d(
            comm, x_direction, y_direction, &transformed_preconditioner));
    PetscCall(PetscTime(&construction_end));
    const PetscLogDouble local_construction =
        construction_end - construction_start;
    PetscLogDouble construction_time = 0.0;
    PetscCallMPI(MPI_Allreduce(&local_construction, &construction_time, 1,
        MPI_DOUBLE, MPI_MAX, comm));

    Mat measured_matrix = spectral_target == "preconditioner" ?
        transformed_preconditioner : high_operator;
    PetscInt global_dofs = 0;
    PetscCall(MatGetSize(measured_matrix, &global_dofs, nullptr));

    lor::GeneralizedConditionResult result;
    if (spectral_target == "mass")
        PetscCall(lor::compute_standard_condition_number(high_operator,
            eps_tolerance, eps_max_iterations, eps_subspace_dimension,
            &result));
    else if (spectral_target == "preconditioner")
        // Direct full-2D EPS: do not infer this value from products of 1D
        // extreme eigenvalues.
        PetscCall(lor::compute_standard_condition_number(
            transformed_preconditioner, eps_tolerance,
            eps_max_iterations, eps_subspace_dimension, &result));
    else
    {
        lor::DistributedGrevillePCConfiguration2D configuration;
        configuration.x_direction = &x_direction;
        configuration.y_direction = &y_direction;
        configuration.mode = lor::DistributedGrevillePCMode::tensor_transpose;
        PetscCall(lor::compute_generalized_condition_number(high_operator,
            transformed_preconditioner, eps_tolerance,
            eps_max_iterations, eps_subspace_dimension, &result,
            lor::configure_distributed_greville_pc_2d, &configuration));
    }

    // Both physical M and P_m acquire the same positive det(J)=Lx*Ly
    // factor. It scales standard eigenvalues and cancels from M v=lambda P v.
    const PetscReal volume_weight = lx * ly;
    const bool standard_problem = spectral_target != "preconditioned";
    const PetscReal lambda_min = result.lambda_min *
        (standard_problem ? volume_weight : 1.0);
    const PetscReal lambda_max = result.lambda_max *
        (standard_problem ? volume_weight : 1.0);

    const long long nnz_m = nonzeros(x_direction.spline_mass) *
        nonzeros(y_direction.spline_mass);
    const long long nnz_mg = nonzeros(x_direction.greville_mass) *
        nonzeros(y_direction.greville_mass);
    const long long nnz_t = nonzeros(x_direction.collocation) *
        nonzeros(y_direction.collocation);
    const long long nnz_pm = nonzeros(x_direction.transformed_mass) *
        nonzeros(y_direction.transformed_mass);

    int rank = 0;
    int ranks = 1;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    PetscCallMPI(MPI_Comm_size(comm, &ranks));
    if (rank == 0)
    {
        std::ofstream output(output_buffer);
        PetscCheck(output.good(), comm, PETSC_ERR_FILE_OPEN,
            "Cannot open result file %s", output_buffer);
        output << std::setprecision(17)
               << "dimension = 2\n"
               << "operator_type = original_scalar_mass\n"
               << "solution_space = (p,p)\n"
               << "greville_space = (p,p)\n"
               << "spectral_target = " << spectral_target << '\n'
               << "spectral_problem = "
               << (standard_problem ? "standard_hermitian" :
                   "generalized_hermitian_definite") << '\n'
               << "generalized_equation = "
               << (standard_problem ? "not_applicable" : "M v = lambda P_m v")
               << '\n'
               << "operator_representation = distributed_tensor_matshell\n"
               << "p = " << degree << '\n'
               << "n = " << ex << ',' << ey << '\n'
               << "restrict_dirichlet = "
               << (restrict_dirichlet ? "true" : "false") << '\n'
               << "boundary_rule = "
               << (restrict_dirichlet ?
                   "remove_original_solution_boundary_coefficients" :
                   "retain_all_original_solution_coefficients") << '\n'
               << "dofs_x = " << x_direction.spline_mass.size() << '\n'
               << "dofs_y = " << y_direction.spline_mass.size() << '\n'
               << "total_dofs = " << global_dofs << '\n'
               << "mpi_ranks = " << ranks << '\n'
               << "physical_lx = " << lx << '\n'
               << "physical_ly = " << ly << '\n'
               << "volume_weight = " << volume_weight << '\n'
               << "nnz_M = " << nnz_m << '\n'
               << "nnz_Mg = " << nnz_mg << '\n'
               << "nnz_T = " << nnz_t << '\n'
               << "nnz_Pm = " << nnz_pm << '\n'
               << "lambda_min = " << lambda_min << '\n'
               << "lambda_max = " << lambda_max << '\n'
               << "condition_number = " << result.condition_number << '\n'
               << "eps_condition_number = " << result.condition_number << '\n'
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
               << "eps_min_stability_window = "
               << result.min_stability_window << '\n'
               << "eps_min_stability_relative_span = "
               << result.min_stability_relative_span << '\n'
               << "eps_min_stability_residual_limit = "
               << result.min_stability_residual_limit << '\n'
               << "time_construction_s = " << construction_time << '\n'
               << "time_eps_lambda_min_s = " << result.min_solve_time << '\n'
               << "time_eps_lambda_max_s = " << result.max_solve_time << '\n'
               << "time_eps_s = " << result.total_time << '\n'
               << "eigensolver_status = "
               << (result.converged ? "converged" : "not_converged")
               << '\n';
    }

    PetscCall(MatDestroy(&transformed_preconditioner));
    PetscCall(MatDestroy(&high_operator));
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
