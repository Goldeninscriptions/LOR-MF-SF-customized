#ifndef LOR_IO_EXPERIMENT_IO_HPP
#define LOR_IO_EXPERIMENT_IO_HPP

#include "Solver/LinearSolver.hpp"
#include "Mesh/Refinement.hpp"

#include <petscsys.h>

#include <string>
#include <vector>

namespace lor
{

enum class PreconditionerMatrixSource
{
    lor_q1,
    truncated_cholesky_tensor,
    greville_mass_tensor,
    derivative_greville_mass,
    high_order_stiffness_tensor
};

enum class SpectralConditionTarget
{
    stiffness,
    preconditioner,
    preconditioned
};

SpectralConditionTarget parse_spectral_condition_target(
    const std::string &name);
const char *spectral_condition_target_name(
    SpectralConditionTarget target) noexcept;

PreconditionerMatrixSource parse_preconditioner_matrix_source(
    const std::string &name);
const char *preconditioner_matrix_source_name(
    PreconditionerMatrixSource source) noexcept;

struct ExperimentOptions
{
    // Geometry description read by GeometryInput and result-file target.
    std::string geometry_file;
    std::string output_file;

    // Refinement policy selected from p_refine, h_refine, or k_refine.
    std::string refinement_mode = "k_refine";

    // Requested common final degree and final element counts. The active
    // refinement policy validates which entries are allowed to change.
    int degree = 0;
    std::vector<int> elements;

    // LOR point strategy, inverse-application hierarchy, algebraic side, and
    // complete preconditioned solver configuration and optional nested PC.
    // inner_pc is meaningful only for the three modes ending in _cg; the
    // default mode instead uses a fixed weighted-Jacobi polynomial inverse.
    std::string lor_points = "greville";
    PreconditionerMatrixSource preconditioner_matrix_source =
        PreconditionerMatrixSource::lor_q1;
    int trunc_chol_k = -1; // -1 means auto = ceil(p/2).
    bool trunc_chol_k_was_auto = true;
    bool compute_truncation_certificate = true;
    bool trunc_chol_boundary_protection = true;
    bool verify_tensor_identity = false;
    PetscLogDouble trunc_chol_max_memory_bytes =
        64.0 * 1024.0 * 1024.0 * 1024.0;
    LORPCMode lor_pc = LORPCMode::left_gmres_fixed_jacobi;
    PreconditionerSide preconditioner_side = PreconditionerSide::left;
    InnerPCMode inner_pc = InnerPCMode::jacobi;

    // Independent experiment features. Error analysis consumes solution
    // vectors and therefore requires compute_solution; condition numbers use
    // only the two assembled stiffness matrices.
    bool compute_solution = true;
    bool compute_unpreconditioned_solution = true;
    bool compute_l2_error = true;
    bool compute_condition_number = false;
    bool compute_spectral_condition_number = false;
    // k and p are standard symmetric EPS problems. pinv_k is the
    // generalized problem Kx=lambda Px and never forms P^{-1}K explicitly.
    SpectralConditionTarget spectral_condition_target =
        SpectralConditionTarget::preconditioned;

    // KSP stopping controls and independent SLEPc singular-value controls.
    // Inner tolerances apply only to *_cg, and fixed_jacobi applies only to
    // left_gmres_fixed_jacobi.
    SolverTolerances tolerances;
    FixedJacobiParameters fixed_jacobi;
    FixedAMGCycleParameters fixed_amg_cycles;
    PetscReal svd_tolerance = 1.0e-8;
    PetscInt svd_max_iterations = 100000;
    PetscInt svd_subspace_dimension = 100;
    PetscReal eps_tolerance = 1.0e-8;
    PetscInt eps_max_iterations = 100000;
    PetscInt eps_subspace_dimension = 100;
};

// Self-describing experiment record used by both direct and batch workflows.
// The two errors compare solutions of the same K u=F system; they may differ
// only because the solver modes terminate at different tolerances.
struct ExperimentResults
{
    // Actual launch and case metadata queried at runtime, never copied blindly
    // from requested command-line targets.
    std::string refinement_mode;
    int mpi_ranks = 1;
    int actual_degree = 0;
    std::vector<int> actual_elements;
    PetscInt total_free_dofs = 0;

    // Record which optional computations actually ran. Disabled quantities
    // are omitted from the result file rather than written as artificial zero.
    bool computed_solution = false;
    bool computed_unpreconditioned_solution = false;
    bool computed_l2_error = false;
    bool computed_condition_number = false;
    bool computed_spectral_condition_number = false;
    SpectralConditionTarget spectral_condition_target =
        SpectralConditionTarget::preconditioned;

    // Preconditioner application and side used consistently by the solve and
    // labels. inner_pc is emitted as metadata only for a *_cg configuration.
    LORPCMode lor_pc = LORPCMode::left_gmres_fixed_jacobi;
    PreconditionerSide preconditioner_side = PreconditionerSide::left;
    InnerPCMode inner_pc = InnerPCMode::jacobi;
    std::string lor_points = "greville";
    PreconditionerMatrixSource preconditioner_matrix_source =
        PreconditionerMatrixSource::lor_q1;

    bool trunc_chol_k_was_auto = true;
    int trunc_chol_k_effective = -1;
    int trunc_chol_original_degree_p = 0;
    int trunc_chol_mass_degree_q = 0;
    bool trunc_chol_boundary_protection = true;
    std::vector<int> trunc_chol_value_original_half_bandwidth;
    std::vector<int> trunc_chol_value_complete_factor_half_bandwidth;
    std::vector<int> trunc_chol_value_truncated_factor_half_bandwidth;
    std::vector<int> trunc_chol_derivative_original_half_bandwidth;
    std::vector<int> trunc_chol_derivative_complete_factor_half_bandwidth;
    std::vector<int> trunc_chol_derivative_truncated_factor_half_bandwidth;
    std::vector<std::size_t> trunc_chol_value_complete_factor_nonzeros;
    std::vector<std::size_t> trunc_chol_value_truncated_factor_nonzeros;
    std::vector<std::size_t> trunc_chol_value_dropped_factor_entries;
    std::vector<std::size_t> trunc_chol_derivative_complete_factor_nonzeros;
    std::vector<std::size_t> trunc_chol_derivative_truncated_factor_nonzeros;
    std::vector<std::size_t> trunc_chol_derivative_dropped_factor_entries;
    std::vector<double> trunc_chol_beta_value_mass;
    std::vector<double> trunc_chol_beta_derivative_mass;
    std::vector<double> trunc_chol_certificate_value_maximum_row_sum;
    std::vector<double> trunc_chol_certificate_value_maximum_column_sum;
    std::vector<double> trunc_chol_certificate_derivative_maximum_row_sum;
    std::vector<double> trunc_chol_certificate_derivative_maximum_column_sum;
    std::vector<bool> trunc_chol_beta_below_one;
    std::size_t trunc_chol_dropped_entries = 0;
    std::size_t trunc_chol_complete_factor_nonzeros = 0;
    std::size_t trunc_chol_truncated_factor_nonzeros = 0;
    bool trunc_chol_certificate_computed = false;
    bool trunc_chol_certificate_bound_available = false;
    PetscReal trunc_chol_theoretical_kappa_lambda_bound = 0.0;
    PetscReal tensor_identity_relative_error = 0.0;
    bool tensor_identity_verification_computed = false;
    bool tensor_identity_verification_passed = false;
    PetscLogDouble trunc_chol_conservative_memory_estimate_bytes = 0.0;
    PetscLogDouble trunc_chol_memory_limit_bytes = 0.0;
    PetscReal derivative_identity_max_relative_error = 0.0;
    bool preconditioner_symmetric = false;
    PetscReal preconditioner_minimum_diagonal = 0.0;

    // Actual outer and inner KSP stopping controls used by this run. Keeping
    // them in the result record makes tolerance-sweep files self-describing.
    SolverTolerances tolerances;
    FixedJacobiParameters fixed_jacobi;
    FixedAMGCycleParameters fixed_amg_cycles;

    // Global PETSc storage diagnostics for the assembled high-order and
    // optional LOR stiffness matrices. K-only reference modes skip K_LOR.
    bool assembled_high_matrix = false;
    bool assembled_lor_matrix = false;
    PetscInt predicted_nonzeros_K = 0;
    PetscLogDouble allocated_nonzeros_K = 0.0;
    PetscLogDouble used_nonzeros_K = 0.0;
    PetscLogDouble allocation_calls_K = 0.0;
    PetscLogDouble memory_bytes_K = 0.0;
    PetscLogDouble estimated_minimum_bytes_K = 0.0;
    PetscInt predicted_nonzeros_lor = 0;
    PetscLogDouble allocated_nonzeros_lor = 0.0;
    PetscLogDouble used_nonzeros_lor = 0.0;
    PetscLogDouble allocation_calls_lor = 0.0;
    PetscLogDouble memory_bytes_lor = 0.0;
    PetscLogDouble estimated_minimum_bytes_lor = 0.0;

    // Unpreconditioned high-order stiffness diagnostics, including physical
    // absolute and right-hand-side-scaled residual norms.
    PetscReal condition_K = 0.0;
    PetscInt iterations_K = 0;
    PetscReal residual_K = 0.0;
    PetscReal relative_residual_K = 0.0;
    PetscReal l2_error_K = 0.0;
    PetscLogDouble setup_time_K = 0.0;
    PetscLogDouble outer_solve_time_K = 0.0;

    // Selected-side preconditioned diagnostics for the same high-order
    // equation. The preconditioner may use K_LOR or be formed directly on K.
    PetscReal condition_lor_K = 0.0;
    PetscInt iterations_lor_K = 0;
    PetscReal residual_lor_K = 0.0;
    PetscReal relative_residual_lor_K = 0.0;
    PetscReal l2_error_lor_K = 0.0;
    PetscLogDouble setup_time_lor_K = 0.0;
    PetscLogDouble outer_solve_time_lor_K = 0.0;

    // Nested preconditioner work. The work counter means CG iterations for
    // *_cg schemes and deterministic Jacobi steps for the fixed-linear scheme;
    // counts and time are maximum-cost-rank totals.
    PetscInt pc_applications_lor_K = 0;
    PetscInt inner_iterations_lor_K = 0;
    PetscInt maximum_inner_iterations_lor_K = 0;
    PetscInt failed_inner_applications_lor_K = 0;
    KSPConvergedReason last_inner_reason_lor_K = KSP_CONVERGED_ITERATING;
    PetscLogDouble inner_solve_time_lor_K = 0.0;
    PetscLogDouble preconditioner_setup_time_lor_K = 0.0;
    PetscInt amg_cycles_total_lor_K = 0;
    PetscLogDouble amg_cycle_time_lor_K = 0.0;
    PetscLogDouble amg_cycle_time_average_lor_K = 0.0;
    bool amg_diagnostics_collected_lor_K = false;
    PetscInt amg_levels_lor_K = 0;
    std::vector<PetscInt> amg_level_dofs_lor_K;
    std::vector<PetscLogDouble> amg_level_nonzeros_lor_K;
    PetscReal amg_grid_complexity_lor_K = 0.0;
    PetscReal amg_operator_complexity_lor_K = 0.0;
    PetscReal amg_single_cycle_residual_ratio_lor_K = 0.0;
    PetscLogDouble diagnostic_probe_cycle_time_lor_K = 0.0;
    PetscLogDouble fd_1d_assembly_seconds = 0.0;
    PetscLogDouble fd_eigendecomposition_seconds = 0.0;
    PetscLogDouble fd_broadcast_seconds = 0.0;
    PetscLogDouble fd_communication_plan_seconds = 0.0;
    PetscLogDouble fd_setup_seconds = 0.0;
    PetscInt fd_setup_calls = 0;
    PetscInt fd_eigensolve_calls = 0;
    PetscInt fd_apply_calls = 0;
    PetscLogDouble fd_apply_total_seconds = 0.0;
    PetscLogDouble fd_petsc_to_slab_seconds = 0.0;
    PetscLogDouble fd_slab_transpose_seconds = 0.0;
    PetscLogDouble fd_gemm_seconds = 0.0;
    PetscLogDouble fd_diagonal_scale_seconds = 0.0;
    PetscLogDouble fd_slab_to_petsc_seconds = 0.0;
    PetscLogDouble fd_estimated_memory_bytes = 0.0;
    // OS high-water RSS.  The rank sum is a conservative job-level upper
    // bound because individual ranks need not reach their peaks concurrently.
    PetscLogDouble peak_rss_bytes_per_rank_max = 0.0;
    PetscLogDouble peak_rss_bytes_rank_sum_upper_bound = 0.0;
    PetscInt fd_blas_threads_min = -1;
    PetscInt fd_blas_threads_max = -1;
    PetscReal fd_x_eigen_residual = 0.0;
    PetscReal fd_y_eigen_residual = 0.0;
    PetscReal fd_z_eigen_residual = 0.0;
    PetscReal fd_x_mass_orthogonality_error = 0.0;
    PetscReal fd_y_mass_orthogonality_error = 0.0;
    PetscReal fd_z_mass_orthogonality_error = 0.0;
    KSPConvergedReason reason_K = KSP_CONVERGED_ITERATING;
    KSPConvergedReason reason_lor_K = KSP_CONVERGED_ITERATING;

    // New source-independent and truncated-source phase timings. MPI phases
    // are rank-maximum wall times. The generic P timer covers Q1-LOR matrix
    // assembly or the complete truncated-tensor construction.
    PetscLogDouble time_original_matrix_assembly_s = 0.0;
    PetscLogDouble time_preconditioner_matrix_construction_s = 0.0;
    PetscLogDouble time_1d_mass_assembly_s = 0.0;
    PetscLogDouble time_1d_full_cholesky_s = 0.0;
    PetscLogDouble time_1d_factor_truncation_s = 0.0;
    PetscLogDouble time_truncation_certificate_s = 0.0;
    PetscLogDouble time_1d_reduced_operators_s = 0.0;
    PetscLogDouble time_tensor_pc_assembly_s = 0.0;
    PetscLogDouble time_tensor_memory_preflight_s = 0.0;
    PetscLogDouble time_tensor_identity_verification_s = 0.0;
    PetscLogDouble time_eps_lambda_min_s = 0.0;
    PetscLogDouble time_eps_lambda_max_s = 0.0;
    PetscLogDouble time_spectral_eps_s = 0.0;
    PetscLogDouble time_singular_svd_s = 0.0;
    PetscLogDouble time_l2_error_s = 0.0;
    PetscLogDouble time_case_total_s = 0.0;

    bool spectral_condition_converged = false;
    PetscReal kappa_lambda = 0.0;
    PetscReal lambda_min = 0.0;
    PetscReal lambda_max = 0.0;
    PetscReal lambda_relative_error_min = 0.0;
    PetscReal lambda_relative_error_max = 0.0;
    bool lambda_min_converged_by_stability = false;
    PetscReal lambda_min_stability_relative_span = 0.0;
    PetscReal lambda_min_stability_residual_limit = 0.0;
    PetscInt lambda_min_stability_window = 0;
    PetscInt eps_iterations_min = 0;
    PetscInt eps_iterations_max = 0;
    int eps_reason_min = 0;
    int eps_reason_max = 0;

    bool singular_condition_converged = false;
    bool original_singular_condition_converged = false;
    PetscReal sigma_min = 0.0;
    PetscReal sigma_max = 0.0;
    PetscInt svd_iterations_min = 0;
    PetscInt svd_iterations_max = 0;
    int svd_reason_min = 0;
    int svd_reason_max = 0;
};

// Read the experiment command line after PETSc/SLEPc initialization.
std::string read_geometry_filename();
ExperimentOptions read_experiment_options(int dimension);

// Convert dynamic command-line p/n/mode fields into the fixed-dimensional,
// IO-independent Mesh request consumed by apply_refinement.
template <int Dim>
RefinementRequest<Dim> make_refinement_request(
    const ExperimentOptions &options);

extern template RefinementRequest<2> make_refinement_request<2>(
    const ExperimentOptions &);
extern template RefinementRequest<3> make_refinement_request<3>(
    const ExperimentOptions &);

// Write actual refined-space metadata and only the enabled numerical results,
// with one key-value item on every line.
void write_experiment_results(const std::string &filename,
    const ExperimentResults &results);

} // namespace lor

#endif
