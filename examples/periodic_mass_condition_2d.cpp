#include "Assembly/PeriodicGrevilleMassPreconditioner.hpp"
#include "Element/PeriodicBSplineBasis1D.hpp"
#include "Solver/DistributedGrevilleMassPC.hpp"
#include "Solver/GeneralizedConditionNumber.hpp"

#include <slepceps.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

long long nonzeros(const lor::SparseMatrix1D &matrix)
{
    return static_cast<long long>(matrix.nonzeros());
}

struct SpanStatistics
{
    double minimum = 0.0;
    double maximum = 0.0;
    double ratio = 0.0;
};

std::vector<double> sinusoidally_warped_breakpoints(const int elements,
    const double length, const double amplitude, const int frequency,
    const double phase)
{
    const double pi = std::acos(-1.0);
    std::vector<double> breakpoints(elements + 1, 0.0);
    for (int index = 0; index <= elements; ++index)
    {
        const double s = static_cast<double>(index) / elements;
        const double warped = s + amplitude / (2.0 * pi * frequency) *
            (std::sin(2.0 * pi * frequency * s + phase) -
                std::sin(phase));
        breakpoints[index] = length * warped;
    }
    // Make the physical period exact rather than retaining roundoff from sin.
    breakpoints.front() = 0.0;
    breakpoints.back() = length;
    return breakpoints;
}

SpanStatistics span_statistics(const std::vector<double> &breakpoints)
{
    SpanStatistics result;
    result.minimum = std::numeric_limits<double>::max();
    for (std::size_t index = 0; index + 1 < breakpoints.size(); ++index)
    {
        const double span = breakpoints[index + 1] - breakpoints[index];
        result.minimum = std::min(result.minimum, span);
        result.maximum = std::max(result.maximum, span);
    }
    result.ratio = result.maximum / result.minimum;
    return result;
}

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PETSC_COMM_WORLD;
    PetscInt degree = 0;
    PetscInt elements = 0;
    PetscBool degree_set = PETSC_FALSE;
    PetscBool elements_set = PETSC_FALSE;
    char target_buffer[32] = "preconditioned";
    char output_buffer[PETSC_MAX_PATH_LEN] =
        "periodic_mass_condition_2d.log";
    char knot_profile_buffer[64] = "uniform";
    PetscReal lx = 2.0;
    PetscReal ly = 1.0;
    PetscReal eps_tolerance = 1.0e-8;
    PetscInt eps_max_iterations = 10000;
    PetscInt eps_subspace_dimension = 40;

    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-p",
        &degree, &degree_set));
    PetscCall(PetscOptionsGetInt(nullptr, nullptr, "-n",
        &elements, &elements_set));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-spectral_target",
        target_buffer, sizeof(target_buffer), nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-output",
        output_buffer, sizeof(output_buffer), nullptr));
    PetscCall(PetscOptionsGetString(nullptr, nullptr, "-knot_profile",
        knot_profile_buffer, sizeof(knot_profile_buffer), nullptr));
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
    PetscCheck(elements_set && elements > degree, comm,
        PETSC_ERR_ARG_WRONG,
        "-n must be greater than -p for the periodic basis");
    PetscCheck(lx > 0.0 && ly > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "-lx and -ly must be positive");
    const std::string spectral_target(target_buffer);
    const std::string knot_profile(knot_profile_buffer);
    PetscCheck(spectral_target == "mass" ||
        spectral_target == "preconditioner" ||
        spectral_target == "preconditioned", comm, PETSC_ERR_ARG_WRONG,
        "-spectral_target must be mass, preconditioner, or preconditioned");
    PetscCheck(knot_profile == "uniform" ||
        knot_profile == "nonuniform_xy_sine", comm, PETSC_ERR_ARG_WRONG,
        "-knot_profile must be uniform or nonuniform_xy_sine");

    std::vector<double> x_breakpoints;
    std::vector<double> y_breakpoints;
    if (knot_profile == "uniform")
    {
        x_breakpoints.resize(elements + 1);
        y_breakpoints.resize(elements + 1);
        for (PetscInt index = 0; index <= elements; ++index)
        {
            x_breakpoints[index] = lx * index / elements;
            y_breakpoints[index] = ly * index / elements;
        }
    }
    else
    {
        // The two normalized knot patterns are deliberately different.  Since
        // |amplitude| < 1, F'(s)=1+a*cos(...) stays positive, while the mesh
        // ratio remains bounded independently of refinement.
        x_breakpoints = sinusoidally_warped_breakpoints(
            elements, lx, 0.35, 1, 0.0);
        y_breakpoints = sinusoidally_warped_breakpoints(
            elements, ly, 0.25, 2, std::acos(-1.0) / 3.0);
    }
    const SpanStatistics x_spans = span_statistics(x_breakpoints);
    const SpanStatistics y_spans = span_statistics(y_breakpoints);

    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble construction_start = 0.0;
    PetscLogDouble construction_end = 0.0;
    PetscCall(PetscTime(&construction_start));
    lor::PeriodicGrevilleMassPreconditioner1D x_direction;
    lor::PeriodicGrevilleMassPreconditioner1D y_direction;
    try
    {
        x_direction = lor::build_periodic_greville_mass_preconditioner_1d(
            degree, lor::periodic_extended_knots_1d(
                degree, x_breakpoints));
        y_direction = lor::build_periodic_greville_mass_preconditioner_1d(
            degree, lor::periodic_extended_knots_1d(
                degree, y_breakpoints));
    }
    catch (const std::exception &error)
    {
        SETERRQ(comm, PETSC_ERR_ARG_WRONG, "%s", error.what());
    }

    Mat high_operator = nullptr;
    Mat transformed_preconditioner = nullptr;
    if (spectral_target != "preconditioner")
        PetscCall(lor::create_distributed_periodic_tensor_mass_2d(
            comm, x_direction, y_direction, &high_operator));
    if (spectral_target != "mass")
        PetscCall(
            lor::create_distributed_periodic_tensor_greville_preconditioner_2d(
                comm, x_direction, y_direction,
                &transformed_preconditioner));
    PetscCall(PetscTime(&construction_end));
    const PetscLogDouble local_construction =
        construction_end - construction_start;
    PetscLogDouble construction_time = 0.0;
    PetscCallMPI(MPI_Allreduce(&local_construction, &construction_time, 1,
        MPI_DOUBLE, MPI_MAX, comm));

    lor::GeneralizedConditionResult result;
    lor::DistributedPeriodicGrevillePCConfiguration2D configuration;
    configuration.x_direction = &x_direction;
    configuration.y_direction = &y_direction;
    if (spectral_target == "mass")
    {
        configuration.factor =
            lor::DistributedPeriodicTensorFactor::spline_mass;
        PetscCall(lor::compute_standard_condition_number(high_operator,
            eps_tolerance, eps_max_iterations, eps_subspace_dimension,
            &result, lor::configure_distributed_periodic_greville_pc_2d,
            &configuration));
    }
    else if (spectral_target == "preconditioner")
    {
        configuration.factor =
            lor::DistributedPeriodicTensorFactor::transformed_mass;
        PetscCall(lor::compute_standard_condition_number(
            transformed_preconditioner, eps_tolerance,
            eps_max_iterations, eps_subspace_dimension, &result,
            lor::configure_distributed_periodic_greville_pc_2d,
            &configuration));
    }
    else
    {
        configuration.factor =
            lor::DistributedPeriodicTensorFactor::transformed_mass;
        PetscCall(lor::compute_generalized_condition_number(high_operator,
            transformed_preconditioner, eps_tolerance,
            eps_max_iterations, eps_subspace_dimension, &result,
            lor::configure_distributed_periodic_greville_pc_2d,
            &configuration));
    }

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
    const bool standard_problem = spectral_target != "preconditioned";
    if (rank == 0)
    {
        std::ofstream output(output_buffer);
        PetscCheck(output.good(), comm, PETSC_ERR_FILE_OPEN,
            "Cannot open result file %s", output_buffer);
        output << std::setprecision(17)
               << "dimension = 2\n"
               << "operator_type = periodic_scalar_mass\n"
               << "knot_profile = " << knot_profile << '\n'
               << "knot_extension = "
                  "copy_last_p_spans_left_first_p_spans_right\n"
               << "knot_x_normalized_map = "
               << (knot_profile == "uniform" ? "s" :
                   "s+0.35/(2*pi)*sin(2*pi*s)") << '\n'
               << "knot_y_normalized_map = "
               << (knot_profile == "uniform" ? "s" :
                   "s+0.25/(4*pi)*(sin(4*pi*s+pi/3)-sin(pi/3))") << '\n'
               << "directional_knot_patterns = "
               << (knot_profile == "uniform" ?
                   "same_normalized_uniform" :
                   "distinct_normalized_nonuniform") << '\n'
               << "solution_space = periodic_(p,p)\n"
               << "greville_space = periodic_(p,p)\n"
               << "spectral_target = " << spectral_target << '\n'
               << "spectral_problem = "
               << (standard_problem ? "standard_hermitian" :
                   "generalized_hermitian_definite") << '\n'
               << "generalized_equation = "
               << (standard_problem ? "not_applicable" :
                   "M v = lambda P_m v") << '\n'
               << "spectral_backend = slepc_eps_full_2d\n"
               << "eps_min_spectral_transform = "
               << (standard_problem ? "zero_shift_invert_exact_tensor" :
                   "shift_exact_metric_inverse") << '\n'
               << "eps_max_spectral_transform = shift\n"
               << "operator_representation = distributed_tensor_matshell\n"
               << "p = " << degree << '\n'
               << "n = " << elements << ',' << elements << '\n'
               << "elements_x = " << elements << '\n'
               << "elements_y = " << elements << '\n'
               << "h_parametric = " << 1.0 / elements << '\n'
               << "h_x = " << lx / elements << '\n'
               << "h_y = " << ly / elements << '\n'
               << "h_max = " << PetscMax(lx, ly) / elements << '\n'
               << "h_reported_rule = nominal_period_over_elements\n"
               << "h_x_min = " << x_spans.minimum << '\n'
               << "h_x_max = " << x_spans.maximum << '\n'
               << "h_y_min = " << y_spans.minimum << '\n'
               << "h_y_max = " << y_spans.maximum << '\n'
               << "mesh_ratio_x = " << x_spans.ratio << '\n'
               << "mesh_ratio_y = " << y_spans.ratio << '\n'
               << "boundary_rule = "
                  "periodic_identification_no_endpoint_removal\n"
               << "dofs_x = " << elements << '\n'
               << "dofs_y = " << elements << '\n'
               << "total_dofs = "
               << static_cast<long long>(elements) * elements << '\n'
               << "mpi_ranks = " << ranks << '\n'
               << "physical_lx = " << lx << '\n'
               << "physical_ly = " << ly << '\n'
               << "volume_weight = " << lx * ly << '\n'
               << "nnz_M = " << nnz_m << '\n'
               << "nnz_Mg = " << nnz_mg << '\n'
               << "nnz_T = " << nnz_t << '\n'
               << "nnz_Pm = " << nnz_pm << '\n'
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
