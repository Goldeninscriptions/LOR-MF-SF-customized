#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Solver/DistributedGrevilleMassPC.hpp"
#include "Solver/GeneralizedConditionNumber.hpp"

#include <slepceps.h>

#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>

namespace
{

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PETSC_COMM_WORLD;
    PetscInt degree = 0;
    PetscInt ex = 0;
    PetscInt ey = 0;
    PetscBool degree_set = PETSC_FALSE;
    PetscBool ex_set = PETSC_FALSE;
    PetscBool ey_set = PETSC_FALSE;
    char target_buffer[64] = "exact_dx";
    char output_buffer[PETSC_MAX_PATH_LEN] = "derivative_mass_condition_2d.log";
    PetscReal lx = 2.0;
    PetscReal ly = 1.0;
    PetscReal eps_tolerance = 1.0e-8;
    PetscInt eps_max_iterations = 10000;
    PetscInt eps_subspace_dimension = 40;

    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-p", &degree,
        &degree_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ex", &ex, &ex_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-ey", &ey, &ey_set));
    PetscInt square_elements = 0;
    PetscBool square_set = PETSC_FALSE;
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-n", &square_elements,
        &square_set));
    if (square_set)
    {
        if (!ex_set)
            ex = square_elements;
        if (!ey_set)
            ey = square_elements;
    }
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

    PetscCheck(degree_set && degree >= 2, comm, PETSC_ERR_ARG_WRONG,
        "-p must specify a spline degree of at least two");
    PetscCheck((ex_set || square_set) && ex >= 1, comm,
        PETSC_ERR_ARG_WRONG, "-ex (or -n) must be positive");
    PetscCheck((ey_set || square_set) && ey >= 1, comm,
        PETSC_ERR_ARG_WRONG, "-ey (or -n) must be positive");
    PetscCheck(lx > 0.0 && ly > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "-lx and -ly must be positive");

    const std::string target(target_buffer);
    const bool derivative_x = target == "exact_dx" ||
        target == "greville_dx";
    const bool exact = target == "exact_dx" || target == "exact_dy";
    PetscCheck(derivative_x || target == "exact_dy" ||
        target == "greville_dy", comm, PETSC_ERR_ARG_WRONG,
        "-spectral_target must be exact_dx, greville_dx, exact_dy, or greville_dy");

    // These are full two-dimensional mixed-degree spaces.  The dx space has
    // degrees (p-1,p), and the dy space has degrees (p,p-1).  No endpoint
    // rows are removed from either derivative space.
    const PetscInt degree_x = derivative_x ? degree - 1 : degree;
    const PetscInt degree_y = derivative_x ? degree : degree - 1;
    lor::GrevilleMassPreconditioner1D x_direction;
    lor::GrevilleMassPreconditioner1D y_direction;
    try
    {
        x_direction = lor::build_greville_mass_preconditioner_1d(
            degree_x, lor::open_uniform_knots_1d(degree_x, ex));
        y_direction = lor::build_greville_mass_preconditioner_1d(
            degree_y, lor::open_uniform_knots_1d(degree_y, ey));
    }
    catch (const std::exception &error)
    {
        SETERRQ(comm, PETSC_ERR_ARG_WRONG, "%s", error.what());
    }

    Mat operator_matrix = nullptr;
    if (exact)
        PetscCall(lor::create_distributed_tensor_mass_2d(
            comm, x_direction, y_direction, &operator_matrix));
    else
        PetscCall(lor::create_distributed_tensor_greville_preconditioner_2d(
            comm, x_direction, y_direction, &operator_matrix));

    PetscInt total_dofs = 0;
    PetscCall(MatGetSize(operator_matrix, &total_dofs, nullptr));
    lor::GeneralizedConditionResult result;
    // The explicit standard-problem API selects EPS_HEP: A x = lambda x.
    PetscCall(lor::compute_standard_condition_number(operator_matrix,
        eps_tolerance, eps_max_iterations, eps_subspace_dimension, &result));

    // Mapping the reference square to (0,lx)x(0,ly) multiplies the dx and dy
    // derivative-space masses by ly/lx and lx/ly, respectively.  Applying
    // that positive scalar after EPS is exact and leaves kappa unchanged.
    const PetscReal geometry_weight = derivative_x ? ly / lx : lx / ly;
    const PetscReal physical_lambda_min = geometry_weight * result.lambda_min;
    const PetscReal physical_lambda_max = geometry_weight * result.lambda_max;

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
               << "spectral_problem = standard_hermitian\n"
               << "operator_representation = distributed_tensor_matshell\n"
               << "spectral_target = " << target << '\n'
               << "operator_family = "
               << (exact ? "exact_derivative_space_mass"
                         : "greville_transformed_derivative_space_mass")
               << '\n'
               << "derivative_direction = "
               << (derivative_x ? "x" : "y") << '\n'
               << "p = " << degree << '\n'
               << "n = " << ex << ',' << ey << '\n'
               << "degree_x = " << degree_x << '\n'
               << "degree_y = " << degree_y << '\n'
               << "dofs_x = " << x_direction.spline_mass.size() << '\n'
               << "dofs_y = " << y_direction.spline_mass.size() << '\n'
               << "total_dofs = " << total_dofs << '\n'
               << "mpi_ranks = " << ranks << '\n'
               << "physical_lx = " << lx << '\n'
               << "physical_ly = " << ly << '\n'
               << "geometry_weight = " << geometry_weight << '\n'
               << "lambda_min = " << physical_lambda_min << '\n'
               << "lambda_max = " << physical_lambda_max << '\n'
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
               << "time_eps_lambda_min_s = " << result.min_solve_time << '\n'
               << "time_eps_lambda_max_s = " << result.max_solve_time << '\n'
               << "time_eps_s = " << result.total_time << '\n'
               << "eigensolver_status = "
               << (result.converged ? "converged" : "not_converged")
               << '\n';
    }

    PetscCall(MatDestroy(&operator_matrix));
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
