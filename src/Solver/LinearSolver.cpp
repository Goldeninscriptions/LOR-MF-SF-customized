#include "Solver/LinearSolver.hpp"

#include <algorithm>
#include <stdexcept>

namespace lor
{
namespace
{

enum class ShellApplyKind
{
    exact_lu,
    inner_cg,
    amg_only,
    jacobi_only,
    fixed_jacobi,
    fast_diagonalization
};

// State owned by the outer PCSHELL. It applies either a variable inner-CG
// solve or scheme B's fixed linear weighted-Jacobi polynomial.
struct LORShellContext
{
    ShellApplyKind kind = ShellApplyKind::inner_cg;
    Mat lor_stiffness = nullptr; // Non-owning; outlives the outer KSP.
    KSP inner_ksp = nullptr;
    Vec diagonal_inverse = nullptr;
    Vec work = nullptr;
    Vec cycle_correction = nullptr;
    PetscInt fixed_jacobi_steps = 0;
    PetscReal fixed_jacobi_omega = 0.0;
    PetscInt amg_cycles_per_application = 1;
    bool collect_amg_diagnostics = false;
    PetscInt applications = 0;
    PetscInt total_inner_iterations = 0;
    PetscInt maximum_inner_iterations = 0;
    PetscInt failed_inner_applications = 0;
    KSPConvergedReason last_inner_reason = KSP_CONVERGED_ITERATING;
    PetscLogDouble total_inner_solve_time_seconds = 0.0;
    PetscLogDouble total_amg_cycle_time_seconds = 0.0;
    PetscInt amg_levels = 0;
    std::vector<PetscInt> amg_level_dofs;
    std::vector<PetscLogDouble> amg_level_nonzeros;
    PetscReal amg_grid_complexity = 0.0;
    PetscReal amg_operator_complexity = 0.0;
    PetscReal amg_single_cycle_residual_ratio = 0.0;
    PetscLogDouble diagnostic_probe_cycle_time_seconds = 0.0;
    FastDiagonalizationContext2D *fd_context_2d = nullptr;
    FastDiagonalizationContext3D *fd_context_3d = nullptr;
    const FastDiagonalizationOptions2D *fd_options_2d = nullptr; // Non-owning.
    const FastDiagonalizationOptions3D *fd_options_3d = nullptr; // Non-owning.
    Vec fd_layout_template = nullptr; // Non-owning; outlives outer KSP.
};

PetscErrorCode setup_lor_shell(PC pc)
{
    PetscFunctionBeginUser;
    LORShellContext *context = nullptr;
    PetscCall(PCShellGetContext(pc, &context));
    PetscCheck(context != nullptr, PetscObjectComm((PetscObject)pc),
        PETSC_ERR_ARG_NULL, "LOR shell context must not be null");
    if (context->kind == ShellApplyKind::fast_diagonalization &&
        context->fd_context_2d != nullptr &&
        !context->fd_context_2d->setup_complete)
        PetscCall(setup_fast_diagonalization_2d(
            PetscObjectComm((PetscObject)pc), *context->fd_options_2d,
            context->fd_layout_template, context->fd_context_2d));
    if (context->kind == ShellApplyKind::fast_diagonalization &&
        context->fd_context_3d != nullptr &&
        !context->fd_context_3d->setup_complete)
        PetscCall(setup_fast_diagonalization_3d(
            PetscObjectComm((PetscObject)pc), *context->fd_options_3d,
            context->fd_layout_template, context->fd_context_3d));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode collect_amg_hierarchy_diagnostics(
    LORShellContext *context, Vec probe)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr && context->inner_ksp != nullptr,
        PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "AMG diagnostic context and inner KSP must not be null");
    const MPI_Comm comm = PetscObjectComm(
        reinterpret_cast<PetscObject>(context->lor_stiffness));
    PC amg = nullptr;
    PetscCall(KSPGetPC(context->inner_ksp, &amg));
    PetscCall(PCMGGetLevels(amg, &context->amg_levels));
    PetscCheck(context->amg_levels > 0, comm, PETSC_ERR_PLIB,
        "GAMG setup produced no multigrid levels");
    context->amg_level_dofs.assign(context->amg_levels, 0);
    context->amg_level_nonzeros.assign(context->amg_levels, 0.0);
    PetscLogDouble total_dofs = 0.0;
    PetscLogDouble total_nonzeros = 0.0;
    for (PetscInt level = 0; level < context->amg_levels; ++level)
    {
        KSP level_ksp = nullptr;
        if (level == 0)
            PetscCall(PCMGGetCoarseSolve(amg, &level_ksp));
        else
            PetscCall(PCMGGetSmoother(amg, level, &level_ksp));
        Mat level_operator = nullptr;
        PetscCall(KSPGetOperators(level_ksp, &level_operator, nullptr));
        PetscCheck(level_operator != nullptr, comm, PETSC_ERR_PLIB,
            "GAMG level %" PetscInt_FMT " has no operator", level);
        PetscInt rows = 0;
        PetscCall(MatGetSize(level_operator, &rows, nullptr));
        MatInfo info{};
        PetscCall(MatGetInfo(level_operator, MAT_GLOBAL_SUM, &info));
        context->amg_level_dofs[level] = rows;
        context->amg_level_nonzeros[level] = info.nz_used;
        total_dofs += static_cast<PetscLogDouble>(rows);
        total_nonzeros += info.nz_used;
    }
    const PetscInt fine = context->amg_levels - 1;
    PetscCheck(context->amg_level_dofs[fine] > 0 &&
        context->amg_level_nonzeros[fine] > 0.0, comm, PETSC_ERR_PLIB,
        "GAMG finest operator is empty");
    context->amg_grid_complexity = static_cast<PetscReal>(total_dofs /
        context->amg_level_dofs[fine]);
    context->amg_operator_complexity = static_cast<PetscReal>(
        total_nonzeros / context->amg_level_nonzeros[fine]);

    // Measure the contraction of one V-cycle on a representative physical
    // right-hand side without charging it to the outer solve counters.
    Vec correction = nullptr;
    Vec residual_after = nullptr;
    PetscCall(VecDuplicate(probe, &correction));
    PetscCall(VecDuplicate(probe, &residual_after));
    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble start = 0.0;
    PetscLogDouble end = 0.0;
    PetscCall(PetscTime(&start));
    PetscCall(PCApply(amg, probe, correction));
    PetscCall(PetscTime(&end));
    const PetscLogDouble local_time = end - start;
    PetscCallMPI(MPI_Allreduce(&local_time,
        &context->diagnostic_probe_cycle_time_seconds, 1,
        MPI_DOUBLE, MPI_MAX, comm));
    PetscCall(MatMult(context->lor_stiffness, correction, residual_after));
    PetscCall(VecAYPX(residual_after, -1.0, probe));
    PetscReal initial_norm = 0.0;
    PetscReal residual_norm = 0.0;
    PetscCall(VecNorm(probe, NORM_2, &initial_norm));
    PetscCall(VecNorm(residual_after, NORM_2, &residual_norm));
    context->amg_single_cycle_residual_ratio = initial_norm > 0.0 ?
        residual_norm / initial_norm : residual_norm;
    PetscCall(VecDestroy(&residual_after));
    PetscCall(VecDestroy(&correction));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode initialize_fixed_jacobi(LORShellContext *context)
{
    PetscFunctionBeginUser;
    PetscCheck(context != nullptr, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "LOR shell context must not be null");

    // Cache D^{-1} once. Positivity follows from the assembled SPD LOR
    // stiffness matrix and prevents an undefined pointwise reciprocal.
    PetscCall(MatCreateVecs(context->lor_stiffness,
        &context->diagonal_inverse, nullptr));
    PetscCall(MatGetDiagonal(context->lor_stiffness,
        context->diagonal_inverse));
    PetscReal minimum_diagonal = 0.0;
    PetscCall(VecMin(context->diagonal_inverse, nullptr,
        &minimum_diagonal));
    PetscCheck(minimum_diagonal > 0.0,
        PetscObjectComm(reinterpret_cast<PetscObject>(context->lor_stiffness)),
        PETSC_ERR_ARG_WRONG, "LOR diagonal must be strictly positive");
    PetscCall(VecReciprocal(context->diagonal_inverse));
    PetscCall(VecDuplicate(context->diagonal_inverse, &context->work));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode apply_lor_shell(PC pc, Vec residual, Vec correction)
{
    PetscFunctionBeginUser;
    LORShellContext *context = nullptr;
    PetscCall(PCShellGetContext(pc, &context));

    // Time only the repeated approximate-inverse application; inner KSP or
    // diagonal setup has already been charged to the setup phase.
    PetscLogDouble start = 0.0;
    PetscLogDouble end = 0.0;
    PetscCall(PetscTime(&start));
    PetscInt iterations = 0;
    if (context->kind == ShellApplyKind::fast_diagonalization)
    {
        if (context->fd_context_2d != nullptr)
            PetscCall(apply_fast_diagonalization_2d(
                context->fd_context_2d, residual, correction));
        else
            PetscCall(apply_fast_diagonalization_3d(
                context->fd_context_3d, residual, correction));
    }
    else if (context->kind == ShellApplyKind::amg_only)
    {
        // Apply a fixed residual-correction polynomial. The first cycle uses
        // r directly; every later cycle applies GAMG to r-Pz. This is not the
        // incorrect operation of repeatedly applying B_AMG to the same r.
        PC amg = nullptr;
        PetscCall(KSPGetPC(context->inner_ksp, &amg));
        PetscLogDouble cycle_start = 0.0;
        PetscLogDouble cycle_end = 0.0;
        PetscCall(PetscTime(&cycle_start));
        PetscCall(PCApply(amg, residual, correction));
        PetscCall(PetscTime(&cycle_end));
        context->total_amg_cycle_time_seconds += cycle_end - cycle_start;
        for (PetscInt cycle = 1;
             cycle < context->amg_cycles_per_application; ++cycle)
        {
            PetscCall(MatMult(context->lor_stiffness, correction,
                context->work));
            PetscCall(VecAYPX(context->work, -1.0, residual));
            PetscCall(PetscTime(&cycle_start));
            PetscCall(PCApply(amg, context->work,
                context->cycle_correction));
            PetscCall(PetscTime(&cycle_end));
            context->total_amg_cycle_time_seconds +=
                cycle_end - cycle_start;
            PetscCall(VecAXPY(correction, 1.0,
                context->cycle_correction));
        }
        iterations = context->amg_cycles_per_application;
        context->maximum_inner_iterations = std::max(
            context->maximum_inner_iterations, iterations);
    }
    else if (context->kind != ShellApplyKind::fixed_jacobi)
    {
        PetscCall(KSPSolve(context->inner_ksp, residual, correction));
        PetscCall(KSPGetConvergedReason(context->inner_ksp,
            &context->last_inner_reason));
        if (context->kind == ShellApplyKind::inner_cg)
        {
            PetscCall(KSPGetIterationNumber(context->inner_ksp, &iterations));
            context->maximum_inner_iterations = std::max(
                context->maximum_inner_iterations, iterations);
            if (context->last_inner_reason < 0)
                ++context->failed_inner_applications;
        }
    }
    else
    {
        // Apply the same degree-(m-1) linear polynomial B_m to every input:
        // z <- z + omega D^{-1}(r-Pz), starting from z=0 for exactly m steps.
        PetscCall(VecSet(correction, 0.0));
        for (PetscInt step = 0;
             step < context->fixed_jacobi_steps; ++step)
        {
            PetscCall(MatMult(context->lor_stiffness, correction,
                context->work));
            PetscCall(VecAYPX(context->work, -1.0, residual));
            PetscCall(VecPointwiseMult(context->work,
                context->diagonal_inverse, context->work));
            PetscCall(VecAXPY(correction, context->fixed_jacobi_omega,
                context->work));
        }
        iterations = context->fixed_jacobi_steps;
    }
    PetscCall(PetscTime(&end));

    // Accumulate comparable application, work-step, and nested-time totals.
    ++context->applications;
    context->total_inner_iterations += iterations;
    context->total_inner_solve_time_seconds += end - start;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode destroy_lor_shell(PC pc)
{
    PetscFunctionBeginUser;
    LORShellContext *context = nullptr;
    PetscCall(PCShellGetContext(pc, &context));
    if (context != nullptr)
    {
        PetscCall(KSPDestroy(&context->inner_ksp));
        PetscCall(VecDestroy(&context->diagonal_inverse));
        PetscCall(VecDestroy(&context->work));
        PetscCall(VecDestroy(&context->cycle_correction));
        delete context->fd_context_2d;
        delete context->fd_context_3d;
        delete context;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode solve(Mat stiffness, Mat lor_stiffness, Vec load,
    const LORPCMode mode,
    const bool apply_preconditioner,
    const InnerPCMode inner_pc_mode,
    const SolverTolerances &tolerances,
    const FixedJacobiParameters &fixed_jacobi,
    const FixedAMGCycleParameters &fixed_amg_cycles,
    const FastDiagonalizationOptions2D *fd_options_2d,
    const FastDiagonalizationOptions3D *fd_options_3d,
    LinearSolveResult *result)
{
    PetscFunctionBeginUser;
    const MPI_Comm comm = PetscObjectComm(
        reinterpret_cast<PetscObject>(stiffness));
    PetscCheck(result != nullptr, comm, PETSC_ERR_ARG_NULL,
        "LinearSolveResult must not be null");
    PetscCheck(result->solution == nullptr, comm,
        PETSC_ERR_ARG_WRONGSTATE, "LinearSolveResult already owns a solution");

    const bool has_lor = lor_stiffness != nullptr;
    const bool use_exact_lu = mode == LORPCMode::left_cg_lu ||
        mode == LORPCMode::right_gmres_lu;
    const bool use_inner_cg = mode == LORPCMode::left_gmres_cg ||
        mode == LORPCMode::right_gmres_cg ||
        mode == LORPCMode::right_fgmres_cg;
    const bool use_amg_only = mode == LORPCMode::right_fgmres_amg ||
        mode == LORPCMode::left_gmres_amg;
    const bool use_jacobi_only = mode == LORPCMode::right_fgmres_jacobi ||
        mode == LORPCMode::left_gmres_jacobi;
    // The unpreconditioned comparison reuses the mode's outer tolerances but
    // must not attempt FD setup or require FD options.
    const bool use_fd = apply_preconditioner &&
        (mode == LORPCMode::right_fgmres_fd ||
         mode == LORPCMode::left_gmres_fd ||
         mode == LORPCMode::left_gmres_k_fd ||
         mode == LORPCMode::right_fgmres_k_fd);
    const bool use_fixed_jacobi =
        mode == LORPCMode::left_gmres_fixed_jacobi;
    const bool use_k_jacobi =
        mode == LORPCMode::left_gmres_k_jacobi;
    const bool use_k_gamg =
        mode == LORPCMode::left_gmres_k_gamg ||
        mode == LORPCMode::right_gmres_k_gamg;
    const bool use_shell = use_exact_lu || use_inner_cg || use_amg_only ||
        use_jacobi_only || use_fixed_jacobi || use_fd;
    const bool use_fgmres = apply_preconditioner &&
        (mode == LORPCMode::right_fgmres_cg ||
         mode == LORPCMode::right_fgmres_amg ||
         mode == LORPCMode::right_fgmres_jacobi ||
         mode == LORPCMode::right_fgmres_fd ||
         mode == LORPCMode::right_fgmres_k_fd);
    const bool use_gmres = mode != LORPCMode::left_cg_lu;
    const PreconditionerSide side = lor_pc_mode_side(mode);
    PetscCheck(fixed_jacobi.steps > 0, comm, PETSC_ERR_ARG_OUTOFRANGE,
        "fixed_jacobi_steps must be positive");
    PetscCheck(fixed_jacobi.omega > 0.0 && fixed_jacobi.omega < 1.0,
        comm, PETSC_ERR_ARG_OUTOFRANGE,
        "fixed_jacobi_omega must lie strictly between zero and one");
    PetscCheck(fixed_amg_cycles.cycles_per_application > 0, comm,
        PETSC_ERR_ARG_OUTOFRANGE,
        "amg_cycles_per_application must be positive");
    PetscCheck(!apply_preconditioner || !lor_pc_mode_uses_lor_matrix(mode) ||
        has_lor, comm, PETSC_ERR_ARG_NULL,
        "Selected LOR preconditioner requires an assembled K_LOR matrix");
    PetscCheck(!use_fd || (fd_options_2d != nullptr) !=
        (fd_options_3d != nullptr), comm, PETSC_ERR_ARG_NULL,
        "FD modes require fast-diagonalization setup options");

    // Use FGMRES for the selected right-preconditioned comparison modes. The
    // legacy fixed-map modes and unpreconditioned baseline retain GMRES.
    KSP ksp = nullptr;
    PetscCall(KSPCreate(comm, &ksp));
    PetscCall(KSPSetOperators(ksp, stiffness, stiffness));
    PetscCall(KSPSetType(ksp, use_fgmres ? KSPFGMRES :
        (use_gmres ? KSPGMRES : KSPCG)));
    if (use_gmres)
        PetscCall(KSPGMRESSetRestart(ksp, 200));

    // Match the paper and Parallel-Computing default with explicit PC_LEFT;
    // retain PC_RIGHT as an independently selectable research path. PETSc
    // GMRES monitors the compatible preconditioned or physical residual norm.
    if (apply_preconditioner)
        PetscCall(KSPSetPCSide(ksp,
            side == PreconditionerSide::left ? PC_LEFT : PC_RIGHT));
    PetscCall(KSPSetNormType(ksp,
        apply_preconditioner && side == PreconditionerSide::left ?
            KSP_NORM_PRECONDITIONED : KSP_NORM_UNPRECONDITIONED));
    PetscCall(KSPSetTolerances(ksp, tolerances.outer_rtol,
        tolerances.outer_atol, tolerances.outer_dtol,
        tolerances.outer_max_it));
    PetscCall(KSPSetErrorIfNotConverged(ksp, PETSC_TRUE));

    // Attach no PC, a direct algebraic PC on K, exact LOR LU, or a LOR shell.
    PC pc = nullptr;
    PetscCall(KSPGetPC(ksp, &pc));
    LORShellContext *shell_context = nullptr;
    if (!apply_preconditioner)
        PetscCall(PCSetType(pc, PCNONE));
    else if (use_k_jacobi)
        PetscCall(PCSetType(pc, PCJACOBI));
    else if (use_k_gamg)
    {
        PetscCall(PCSetType(pc, PCGAMG));
        // Direct-K baselines use ordinary unprefixed PETSc PC options, e.g.
        // -pc_gamg_threshold and -mg_levels_ksp_max_it.
        PetscCall(PCSetFromOptions(pc));
    }
    else if (!use_shell)
        PetscCall(PCSetType(pc, PCLU));
    else
    {
        PetscCall(PCSetType(pc, PCSHELL));
        // This context owns std::vector members, so construct it with C++ new
        // rather than zero-allocating raw storage through PetscNew.
        shell_context = new LORShellContext;
        shell_context->lor_stiffness = lor_stiffness;
        if (use_fd)
        {
            shell_context->kind = ShellApplyKind::fast_diagonalization;
            if (fd_options_2d != nullptr)
            {
                shell_context->fd_context_2d =
                    new FastDiagonalizationContext2D;
                shell_context->fd_options_2d = fd_options_2d;
            }
            else
            {
                shell_context->fd_context_3d =
                    new FastDiagonalizationContext3D;
                shell_context->fd_options_3d = fd_options_3d;
            }
            shell_context->fd_layout_template = load;
        }
        else if (use_exact_lu)
        {
            // Wrap the exact factor application so its call count and nested
            // wall time are available just like the iterative shell modes.
            shell_context->kind = ShellApplyKind::exact_lu;
            PetscCall(KSPCreate(comm, &shell_context->inner_ksp));
            PetscCall(KSPSetOperators(shell_context->inner_ksp,
                lor_stiffness, lor_stiffness));
            PetscCall(KSPSetType(shell_context->inner_ksp, KSPPREONLY));
            PC exact_pc = nullptr;
            PetscCall(KSPGetPC(shell_context->inner_ksp, &exact_pc));
            PetscCall(PCSetType(exact_pc, PCLU));
            PetscCall(KSPSetErrorIfNotConverged(
                shell_context->inner_ksp, PETSC_TRUE));
        }
        else if (use_inner_cg)
        {
            // Configure A1/legacy variable inner CG and its reusable algebraic
            // Jacobi or GAMG preconditioner.
            shell_context->kind = ShellApplyKind::inner_cg;
            PetscCall(KSPCreate(comm, &shell_context->inner_ksp));
            PetscCall(KSPSetOperators(shell_context->inner_ksp,
                lor_stiffness, lor_stiffness));
            PetscCall(KSPSetType(shell_context->inner_ksp, KSPCG));
            PetscCall(KSPSetInitialGuessNonzero(
                shell_context->inner_ksp, PETSC_FALSE));
            PetscCall(KSPSetTolerances(shell_context->inner_ksp,
                tolerances.inner_rtol, tolerances.inner_atol,
                tolerances.inner_dtol, tolerances.inner_max_it));
            PC inner_pc = nullptr;
            PetscCall(KSPGetPC(shell_context->inner_ksp, &inner_pc));
            PetscCall(PCSetType(inner_pc,
                inner_pc_mode == InnerPCMode::jacobi ? PCJACOBI : PCGAMG));
            // Keep nested tuning isolated from the outer GMRES.  In
            // particular, GAMG experiments may use options such as
            // -inner_pc_gamg_threshold and
            // -inner_mg_levels_ksp_max_it without changing the outer KSP.
            PetscCall(KSPSetOptionsPrefix(shell_context->inner_ksp,
                "inner_"));
            PetscCall(KSPSetFromOptions(shell_context->inner_ksp));
        }
        else if (use_amg_only)
        {
            // Reuse one GAMG hierarchy for a fixed number of residual-
            // correction cycles; no nested Krylov iteration is started.
            shell_context->kind = ShellApplyKind::amg_only;
            shell_context->amg_cycles_per_application =
                fixed_amg_cycles.cycles_per_application;
            shell_context->collect_amg_diagnostics =
                fixed_amg_cycles.collect_diagnostics;
            PetscCall(KSPCreate(comm, &shell_context->inner_ksp));
            PetscCall(KSPSetOperators(shell_context->inner_ksp,
                lor_stiffness, lor_stiffness));
            PetscCall(KSPSetType(shell_context->inner_ksp, KSPPREONLY));
            PC amg_pc = nullptr;
            PetscCall(KSPGetPC(shell_context->inner_ksp, &amg_pc));
            PetscCall(PCSetType(amg_pc, PCGAMG));
            // Reuse the same inner_-prefixed GAMG controls as CG+GAMG while
            // keeping KSPPREONLY fixed, so this remains a direct AMG apply.
            PetscCall(PCSetOptionsPrefix(amg_pc, "inner_"));
            PetscCall(PCSetFromOptions(amg_pc));
            PetscCall(KSPSetErrorIfNotConverged(
                shell_context->inner_ksp, PETSC_TRUE));
        }
        else if (use_jacobi_only)
        {
            // Apply diag(P)^{-1} directly.  The nested PREONLY operator is P,
            // never the original high-order stiffness K.
            shell_context->kind = ShellApplyKind::jacobi_only;
            PetscCall(KSPCreate(comm, &shell_context->inner_ksp));
            PetscCall(KSPSetOperators(shell_context->inner_ksp,
                lor_stiffness, lor_stiffness));
            PetscCall(KSPSetType(shell_context->inner_ksp, KSPPREONLY));
            PC jacobi_pc = nullptr;
            PetscCall(KSPGetPC(shell_context->inner_ksp, &jacobi_pc));
            PetscCall(PCSetType(jacobi_pc, PCJACOBI));
            PetscCall(KSPSetErrorIfNotConverged(
                shell_context->inner_ksp, PETSC_TRUE));
        }
        else
        {
            // Store fixed scheme-B coefficients; D^{-1} is created inside the
            // explicitly timed setup phase below.
            shell_context->kind = ShellApplyKind::fixed_jacobi;
            shell_context->fixed_jacobi_steps = fixed_jacobi.steps;
            shell_context->fixed_jacobi_omega = fixed_jacobi.omega;
        }
        PetscCall(PCShellSetContext(pc, shell_context));
        PetscCall(PCShellSetSetUp(pc, setup_lor_shell));
        PetscCall(PCShellSetApply(pc, apply_lor_shell));
        PetscCall(PCShellSetDestroy(pc, destroy_lor_shell));
    }

    // Set up all nested solvers explicitly and record the maximum-rank setup
    // wall time separately from the iterative solve phase.
    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble setup_start = 0.0;
    PetscLogDouble setup_end = 0.0;
    PetscCall(PetscTime(&setup_start));
    PetscLogDouble preconditioner_setup_start = 0.0;
    PetscLogDouble preconditioner_setup_end = 0.0;
    PetscCall(PetscTime(&preconditioner_setup_start));
    if (shell_context != nullptr &&
        shell_context->kind == ShellApplyKind::fast_diagonalization)
        PetscCall(PCSetUp(pc));
    else if (shell_context != nullptr && shell_context->inner_ksp != nullptr)
        PetscCall(KSPSetUp(shell_context->inner_ksp));
    else if (shell_context != nullptr)
        PetscCall(initialize_fixed_jacobi(shell_context));
    PetscCall(PetscTime(&preconditioner_setup_end));
    PetscCall(KSPSetUp(ksp));
    PetscCall(PetscTime(&setup_end));
    const PetscLogDouble local_setup_time = setup_end - setup_start;
    PetscCallMPI(MPI_Allreduce(&local_setup_time,
        &result->setup_time_seconds, 1, MPI_DOUBLE, MPI_MAX, comm));
    const PetscLogDouble local_preconditioner_setup_time =
        preconditioner_setup_end - preconditioner_setup_start;
    PetscCallMPI(MPI_Allreduce(&local_preconditioner_setup_time,
        &result->preconditioner_setup_time_seconds, 1,
        MPI_DOUBLE, MPI_MAX, comm));

    if (shell_context != nullptr &&
        shell_context->kind == ShellApplyKind::amg_only)
    {
        // Residual-correction work vectors are allocated after GAMG setup and
        // reused for every outer preconditioner application.
        if (shell_context->amg_cycles_per_application > 1)
        {
            PetscCall(MatCreateVecs(shell_context->lor_stiffness,
                &shell_context->work, nullptr));
            PetscCall(VecDuplicate(shell_context->work,
                &shell_context->cycle_correction));
        }
        if (shell_context->collect_amg_diagnostics)
            PetscCall(collect_amg_hierarchy_diagnostics(
                shell_context, load));
    }

    // Solve from zero and retain the solution for subsequent error analysis.
    // A preconditioned outer time includes every nested inner CG application.
    PetscCall(VecDuplicate(load, &result->solution));
    PetscCall(VecSet(result->solution, 0.0));
    PetscCallMPI(MPI_Barrier(comm));
    PetscLogDouble solve_start = 0.0;
    PetscLogDouble solve_end = 0.0;
    PetscCall(PetscTime(&solve_start));
    PetscCall(KSPSolve(ksp, load, result->solution));
    PetscCall(PetscTime(&solve_end));
    const PetscLogDouble local_outer_time = solve_end - solve_start;
    PetscCallMPI(MPI_Allreduce(&local_outer_time,
        &result->outer_solve_time_seconds, 1, MPI_DOUBLE, MPI_MAX, comm));

    // Collect rank-consistent iteration counts and maximum-rank nested cost.
    PetscCall(KSPGetIterationNumber(ksp, &result->iterations));
    PetscCall(KSPGetConvergedReason(ksp, &result->reason));
    if (shell_context != nullptr)
    {
        PetscInt application_min = 0;
        PetscInt application_max = 0;
        PetscCallMPI(MPI_Allreduce(&shell_context->applications,
            &application_min, 1, MPIU_INT, MPI_MIN, comm));
        PetscCallMPI(MPI_Allreduce(&shell_context->applications,
            &application_max, 1, MPIU_INT, MPI_MAX, comm));
        PetscCheck(application_min == application_max, comm, PETSC_ERR_PLIB,
            "Preconditioner application counts differ across MPI ranks");
        result->pc_applications = application_max;
        PetscInt iteration_min = 0;
        PetscInt iteration_max = 0;
        PetscCallMPI(MPI_Allreduce(&shell_context->total_inner_iterations,
            &iteration_min, 1, MPIU_INT, MPI_MIN, comm));
        PetscCallMPI(MPI_Allreduce(&shell_context->total_inner_iterations,
            &iteration_max, 1, MPIU_INT, MPI_MAX, comm));
        PetscCheck(iteration_min == iteration_max, comm, PETSC_ERR_PLIB,
            "Nested work counts differ across MPI ranks");
        result->inner_iterations = iteration_max;
        PetscInt maximum_iteration_min = 0;
        PetscInt maximum_iteration_max = 0;
        PetscCallMPI(MPI_Allreduce(&shell_context->maximum_inner_iterations,
            &maximum_iteration_min, 1, MPIU_INT, MPI_MIN, comm));
        PetscCallMPI(MPI_Allreduce(&shell_context->maximum_inner_iterations,
            &maximum_iteration_max, 1, MPIU_INT, MPI_MAX, comm));
        PetscCheck(maximum_iteration_min == maximum_iteration_max, comm,
            PETSC_ERR_PLIB,
            "Maximum nested iteration counts differ across MPI ranks");
        result->maximum_inner_iterations = maximum_iteration_max;
        PetscInt failed_application_min = 0;
        PetscInt failed_application_max = 0;
        PetscCallMPI(MPI_Allreduce(&shell_context->failed_inner_applications,
            &failed_application_min, 1, MPIU_INT, MPI_MIN, comm));
        PetscCallMPI(MPI_Allreduce(&shell_context->failed_inner_applications,
            &failed_application_max, 1, MPIU_INT, MPI_MAX, comm));
        PetscCheck(failed_application_min == failed_application_max, comm,
            PETSC_ERR_PLIB,
            "Nested failure counts differ across MPI ranks");
        result->failed_inner_applications = failed_application_max;
        const PetscInt local_last_reason =
            static_cast<PetscInt>(shell_context->last_inner_reason);
        PetscInt last_reason_min = 0;
        PetscInt last_reason_max = 0;
        PetscCallMPI(MPI_Allreduce(&local_last_reason, &last_reason_min, 1,
            MPIU_INT, MPI_MIN, comm));
        PetscCallMPI(MPI_Allreduce(&local_last_reason, &last_reason_max, 1,
            MPIU_INT, MPI_MAX, comm));
        PetscCheck(last_reason_min == last_reason_max, comm, PETSC_ERR_PLIB,
            "Nested KSP stopping reasons differ across MPI ranks");
        result->last_inner_reason =
            static_cast<KSPConvergedReason>(last_reason_max);
        PetscCallMPI(MPI_Allreduce(
            &shell_context->total_inner_solve_time_seconds,
            &result->inner_solve_time_seconds, 1,
            MPI_DOUBLE, MPI_MAX, comm));
        if (shell_context->kind == ShellApplyKind::fast_diagonalization)
        {
            const bool is_3d = shell_context->fd_context_3d != nullptr;
            const FastDiagonalizationStatistics &fd_statistics = is_3d ?
                shell_context->fd_context_3d->statistics :
                shell_context->fd_context_2d->statistics;
            const FastDiagonalizationEigensystem1D &fd_x = is_3d ?
                shell_context->fd_context_3d->x :
                shell_context->fd_context_2d->x;
            const FastDiagonalizationEigensystem1D &fd_y = is_3d ?
                shell_context->fd_context_3d->y :
                shell_context->fd_context_2d->y;
            const PetscLogDouble local_times[] = {
                fd_statistics.assembly_1d_seconds,
                fd_statistics.eigendecomposition_seconds,
                fd_statistics.broadcast_seconds,
                fd_statistics.communication_plan_seconds,
                fd_statistics.setup_seconds,
                fd_statistics.apply_total_seconds,
                fd_statistics.petsc_to_slab_seconds,
                fd_statistics.slab_transpose_seconds,
                fd_statistics.gemm_seconds,
                fd_statistics.diagonal_scale_seconds,
                fd_statistics.slab_to_petsc_seconds,
                fd_statistics.estimated_memory_bytes};
            PetscLogDouble maximum_times[12]{};
            PetscCallMPI(MPI_Allreduce(local_times, maximum_times, 12,
                MPI_DOUBLE, MPI_MAX, comm));
            result->fd_1d_assembly_seconds = maximum_times[0];
            result->fd_eigendecomposition_seconds = maximum_times[1];
            result->fd_broadcast_seconds = maximum_times[2];
            result->fd_communication_plan_seconds = maximum_times[3];
            result->fd_setup_seconds = maximum_times[4];
            result->fd_apply_total_seconds = maximum_times[5];
            result->fd_petsc_to_slab_seconds = maximum_times[6];
            result->fd_slab_transpose_seconds = maximum_times[7];
            result->fd_gemm_seconds = maximum_times[8];
            result->fd_diagonal_scale_seconds = maximum_times[9];
            result->fd_slab_to_petsc_seconds = maximum_times[10];
            result->fd_estimated_memory_bytes = maximum_times[11];
            PetscInt setup_min = 0, setup_max = 0;
            PetscInt apply_min = 0, apply_max = 0;
            PetscInt eigen_total = 0;
            PetscCallMPI(MPI_Allreduce(&fd_statistics.setup_calls,
                &setup_min, 1, MPIU_INT, MPI_MIN, comm));
            PetscCallMPI(MPI_Allreduce(&fd_statistics.setup_calls,
                &setup_max, 1, MPIU_INT, MPI_MAX, comm));
            PetscCallMPI(MPI_Allreduce(&fd_statistics.apply_calls,
                &apply_min, 1, MPIU_INT, MPI_MIN, comm));
            PetscCallMPI(MPI_Allreduce(&fd_statistics.apply_calls,
                &apply_max, 1, MPIU_INT, MPI_MAX, comm));
            PetscCallMPI(MPI_Allreduce(&fd_statistics.eigensolve_calls,
                &eigen_total, 1, MPIU_INT, MPI_SUM, comm));
            PetscCheck(setup_min == setup_max && apply_min == apply_max,
                comm, PETSC_ERR_PLIB,
                "FD lifecycle counters differ across MPI ranks");
            result->fd_setup_calls = setup_max;
            result->fd_apply_calls = apply_max;
            result->fd_eigensolve_calls = eigen_total;
            PetscCallMPI(MPI_Allreduce(&fd_statistics.blas_threads,
                &result->fd_blas_threads_min, 1, MPIU_INT, MPI_MIN, comm));
            PetscCallMPI(MPI_Allreduce(&fd_statistics.blas_threads,
                &result->fd_blas_threads_max, 1, MPIU_INT, MPI_MAX, comm));
            result->fd_x_eigen_residual = fd_x.eigen_residual;
            result->fd_y_eigen_residual = fd_y.eigen_residual;
            result->fd_x_mass_orthogonality_error =
                fd_x.mass_orthogonality_error;
            result->fd_y_mass_orthogonality_error =
                fd_y.mass_orthogonality_error;
            if (is_3d)
            {
                result->fd_z_eigen_residual =
                    shell_context->fd_context_3d->z.eigen_residual;
                result->fd_z_mass_orthogonality_error =
                    shell_context->fd_context_3d->z.mass_orthogonality_error;
            }
            PetscCheck(result->fd_setup_calls == 1 &&
                result->fd_eigensolve_calls == (is_3d ? 3 : 2) &&
                result->fd_apply_calls == result->pc_applications,
                comm, PETSC_ERR_PLIB,
                "FD lifecycle counters are inconsistent with PCSHELL calls");
        }
        if (shell_context->kind == ShellApplyKind::amg_only)
        {
            result->amg_cycles_per_application =
                shell_context->amg_cycles_per_application;
            result->amg_cycles_total = result->inner_iterations;
            PetscCallMPI(MPI_Allreduce(
                &shell_context->total_amg_cycle_time_seconds,
                &result->amg_cycle_time_seconds, 1,
                MPI_DOUBLE, MPI_MAX, comm));
            result->amg_cycle_time_average_seconds =
                result->amg_cycles_total > 0 ?
                result->amg_cycle_time_seconds /
                    static_cast<PetscLogDouble>(result->amg_cycles_total) :
                0.0;
            result->amg_diagnostics_collected =
                shell_context->collect_amg_diagnostics;
            if (result->amg_diagnostics_collected)
            {
                result->amg_levels = shell_context->amg_levels;
                result->amg_level_dofs = shell_context->amg_level_dofs;
                result->amg_level_nonzeros =
                    shell_context->amg_level_nonzeros;
                result->amg_grid_complexity =
                    shell_context->amg_grid_complexity;
                result->amg_operator_complexity =
                    shell_context->amg_operator_complexity;
                result->amg_single_cycle_residual_ratio =
                    shell_context->amg_single_cycle_residual_ratio;
                result->diagnostic_probe_cycle_time_seconds =
                    shell_context->diagnostic_probe_cycle_time_seconds;
            }
        }
    }

    // Recompute the same absolute and right-hand-side-scaled physical
    // residuals for every mode rather than trusting a projected KSP estimate.
    Vec residual = nullptr;
    PetscCall(VecDuplicate(load, &residual));
    PetscCall(MatMult(stiffness, result->solution, residual));
    PetscCall(VecAYPX(residual, -1.0, load));
    PetscCall(VecNorm(residual, NORM_2, &result->residual_norm));
    PetscReal load_norm = 0.0;
    PetscCall(VecNorm(load, NORM_2, &load_norm));
    result->relative_residual_norm = load_norm > 0.0 ?
        result->residual_norm / load_norm : result->residual_norm;
    PetscCall(VecDestroy(&residual));
    PetscCall(KSPDestroy(&ksp));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace

// Translate one complete user-facing solver configuration into a typed mode.
LORPCMode parse_lor_pc_mode(const std::string &name)
{
    if (name == "left_cg_lu")
        return LORPCMode::left_cg_lu;
    if (name == "right_gmres_lu")
        return LORPCMode::right_gmres_lu;
    if (name == "left_gmres_cg")
        return LORPCMode::left_gmres_cg;
    if (name == "right_gmres_cg")
        return LORPCMode::right_gmres_cg;
    if (name == "right_fgmres_cg")
        return LORPCMode::right_fgmres_cg;
    if (name == "right_fgmres_amg")
        return LORPCMode::right_fgmres_amg;
    if (name == "right_fgmres_jacobi")
        return LORPCMode::right_fgmres_jacobi;
    if (name == "right_fgmres_fd")
        return LORPCMode::right_fgmres_fd;
    if (name == "left_gmres_fd")
        return LORPCMode::left_gmres_fd;
    if (name == "left_gmres_k_fd")
        return LORPCMode::left_gmres_k_fd;
    if (name == "right_fgmres_k_fd")
        return LORPCMode::right_fgmres_k_fd;
    if (name == "left_gmres_amg")
        return LORPCMode::left_gmres_amg;
    if (name == "left_gmres_jacobi")
        return LORPCMode::left_gmres_jacobi;
    if (name == "left_gmres_k_jacobi")
        return LORPCMode::left_gmres_k_jacobi;
    if (name == "left_gmres_k_gamg")
        return LORPCMode::left_gmres_k_gamg;
    if (name == "right_gmres_k_gamg")
        return LORPCMode::right_gmres_k_gamg;
    if (name == "left_gmres_fixed_jacobi")
        return LORPCMode::left_gmres_fixed_jacobi;
    throw std::invalid_argument(
        "lor_pc must be left_cg_lu, right_gmres_lu, left_gmres_cg, "
        "right_gmres_cg, right_fgmres_cg, right_fgmres_amg, "
        "right_fgmres_jacobi, right_fgmres_fd, left_gmres_fd, "
        "left_gmres_k_fd, right_fgmres_k_fd, "
        "left_gmres_amg, "
        "left_gmres_jacobi, "
        "left_gmres_k_jacobi, "
        "left_gmres_k_gamg, right_gmres_k_gamg, or "
        "left_gmres_fixed_jacobi");
}

// Preserve a stable complete configuration name in logs and result files.
const char *lor_pc_mode_name(const LORPCMode mode) noexcept
{
    switch (mode)
    {
        case LORPCMode::left_cg_lu:
            return "left_cg_lu";
        case LORPCMode::right_gmres_lu:
            return "right_gmres_lu";
        case LORPCMode::left_gmres_cg:
            return "left_gmres_cg";
        case LORPCMode::right_gmres_cg:
            return "right_gmres_cg";
        case LORPCMode::right_fgmres_cg:
            return "right_fgmres_cg";
        case LORPCMode::right_fgmres_amg:
            return "right_fgmres_amg";
        case LORPCMode::right_fgmres_jacobi:
            return "right_fgmres_jacobi";
        case LORPCMode::right_fgmres_fd:
            return "right_fgmres_fd";
        case LORPCMode::left_gmres_fd:
            return "left_gmres_fd";
        case LORPCMode::left_gmres_k_fd:
            return "left_gmres_k_fd";
        case LORPCMode::right_fgmres_k_fd:
            return "right_fgmres_k_fd";
        case LORPCMode::left_gmres_amg:
            return "left_gmres_amg";
        case LORPCMode::left_gmres_jacobi:
            return "left_gmres_jacobi";
        case LORPCMode::left_gmres_k_jacobi:
            return "left_gmres_k_jacobi";
        case LORPCMode::left_gmres_k_gamg:
            return "left_gmres_k_gamg";
        case LORPCMode::right_gmres_k_gamg:
            return "right_gmres_k_gamg";
        case LORPCMode::left_gmres_fixed_jacobi:
            return "left_gmres_fixed_jacobi";
    }
    return "unknown";
}

// Derive the algebraic side from the configuration rather than accepting a
// second option that could contradict its name.
PreconditionerSide lor_pc_mode_side(const LORPCMode mode) noexcept
{
    return mode == LORPCMode::right_gmres_lu ||
        mode == LORPCMode::right_gmres_cg ||
        mode == LORPCMode::right_fgmres_cg ||
        mode == LORPCMode::right_fgmres_amg ||
        mode == LORPCMode::right_fgmres_jacobi ||
        mode == LORPCMode::right_fgmres_fd ||
        mode == LORPCMode::right_fgmres_k_fd ||
        mode == LORPCMode::right_gmres_k_gamg ?
        PreconditionerSide::right : PreconditionerSide::left;
}

// Separate K-only reference schemes from configurations requiring K_LOR.
bool lor_pc_mode_uses_lor_matrix(const LORPCMode mode) noexcept
{
    return mode != LORPCMode::left_gmres_k_jacobi &&
        mode != LORPCMode::left_gmres_k_gamg &&
        mode != LORPCMode::right_gmres_k_gamg &&
        mode != LORPCMode::right_fgmres_fd &&
        mode != LORPCMode::left_gmres_fd &&
        mode != LORPCMode::left_gmres_k_fd &&
        mode != LORPCMode::right_fgmres_k_fd;
}

// Translate the user-facing low-order solver choice into a typed mode.
InnerPCMode parse_inner_pc_mode(const std::string &name)
{
    if (name == "jacobi")
        return InnerPCMode::jacobi;
    if (name == "gamg")
        return InnerPCMode::gamg;
    throw std::invalid_argument("inner_pc must be jacobi or gamg");
}

// Provide one stable inner-PC spelling for logs and result files.
const char *inner_pc_mode_name(const InnerPCMode mode) noexcept
{
    return mode == InnerPCMode::jacobi ? "jacobi" : "gamg";
}

// Translate the user-facing algebraic direction at the IO/Solver boundary.
PreconditionerSide parse_preconditioner_side(const std::string &name)
{
    if (name == "left")
        return PreconditionerSide::left;
    if (name == "right")
        return PreconditionerSide::right;
    throw std::invalid_argument(
        "preconditioner_side must be left or right");
}

// Provide one stable text spelling for logs, result files, and batch metadata.
const char *preconditioner_side_name(
    const PreconditionerSide side) noexcept
{
    return side == PreconditionerSide::left ? "left" : "right";
}

PetscErrorCode solve_unpreconditioned(Mat stiffness, Vec load,
    const LORPCMode mode, const SolverTolerances &tolerances,
    LinearSolveResult *result)
{
    const FixedJacobiParameters unused_fixed_jacobi;
    const FixedAMGCycleParameters unused_fixed_amg_cycles;
    return solve(stiffness, nullptr, load, mode, false,
        InnerPCMode::jacobi, tolerances,
        unused_fixed_jacobi, unused_fixed_amg_cycles,
        nullptr, nullptr, result);
}

PetscErrorCode solve_with_lor(Mat stiffness, Mat lor_stiffness, Vec load,
    const LORPCMode mode, const InnerPCMode inner_pc_mode,
    const SolverTolerances &tolerances,
    const FixedJacobiParameters &fixed_jacobi,
    const FixedAMGCycleParameters &fixed_amg_cycles,
    LinearSolveResult *result)
{
    return solve(stiffness, lor_stiffness, load, mode, true, inner_pc_mode,
        tolerances, fixed_jacobi, fixed_amg_cycles,
        nullptr, nullptr, result);
}

PetscErrorCode solve_with_fast_diagonalization(Mat stiffness, Vec load,
    const LORPCMode mode,
    const FastDiagonalizationOptions2D &fd_options,
    const SolverTolerances &tolerances, LinearSolveResult *result)
{
    const MPI_Comm comm = PetscObjectComm(
        reinterpret_cast<PetscObject>(stiffness));
    PetscCheck(mode == LORPCMode::right_fgmres_fd ||
        mode == LORPCMode::left_gmres_fd ||
        mode == LORPCMode::left_gmres_k_fd ||
        mode == LORPCMode::right_fgmres_k_fd, comm, PETSC_ERR_ARG_WRONG,
        "Fast diagonalization requires a supported FD solver mode");
    const FixedJacobiParameters unused_fixed_jacobi;
    const FixedAMGCycleParameters unused_fixed_amg_cycles;
    return solve(stiffness, nullptr, load, mode, true,
        InnerPCMode::jacobi, tolerances, unused_fixed_jacobi,
        unused_fixed_amg_cycles, &fd_options, nullptr, result);
}

PetscErrorCode solve_with_fast_diagonalization(Mat stiffness, Vec load,
    const LORPCMode mode,
    const FastDiagonalizationOptions3D &fd_options,
    const SolverTolerances &tolerances, LinearSolveResult *result)
{
    const MPI_Comm comm = PetscObjectComm(
        reinterpret_cast<PetscObject>(stiffness));
    PetscCheck(mode == LORPCMode::right_fgmres_fd ||
        mode == LORPCMode::left_gmres_fd ||
        mode == LORPCMode::left_gmres_k_fd ||
        mode == LORPCMode::right_fgmres_k_fd, comm, PETSC_ERR_ARG_WRONG,
        "Fast diagonalization requires a supported FD solver mode");
    const FixedJacobiParameters unused_fixed_jacobi;
    const FixedAMGCycleParameters unused_fixed_amg_cycles;
    return solve(stiffness, nullptr, load, mode, true,
        InnerPCMode::jacobi, tolerances, unused_fixed_jacobi,
        unused_fixed_amg_cycles, nullptr, &fd_options, result);
}

PetscErrorCode destroy_linear_solve_result(LinearSolveResult *result)
{
    PetscFunctionBeginUser;
    if (result != nullptr)
        PetscCall(VecDestroy(&result->solution));
    PetscFunctionReturn(PETSC_SUCCESS);
}

} // namespace lor
