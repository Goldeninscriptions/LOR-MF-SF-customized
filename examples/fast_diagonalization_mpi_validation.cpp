#include "Assembly/DerivativeGrevilleStiffness.hpp"
#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Solver/FastDiagonalizationPC.hpp"

#include <petscsys.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace
{

PetscErrorCode fill_rhs(Vec rhs, PetscInt mx, int sample)
{
    PetscFunctionBeginUser;
    PetscInt begin = 0, end = 0;
    PetscCall(VecGetOwnershipRange(rhs, &begin, &end));
    PetscScalar *values = nullptr;
    PetscCall(VecGetArray(rhs, &values));
    for (PetscInt global = begin; global < end; ++global)
        values[global - begin] =
            std::sin((0.07 + 0.01 * sample) * (global + 1)) +
            0.03 * (global % mx) - 0.02 * (global / mx);
    PetscCall(VecRestoreArray(rhs, &values));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    MPI_Comm comm = PETSC_COMM_WORLD;
    PetscMPIInt rank = 0, ranks = 1;
    PetscCallMPI(MPI_Comm_rank(comm, &rank));
    PetscCallMPI(MPI_Comm_size(comm, &ranks));
    PetscInt degree = 3, ex = 8, ey = 12;
    PetscReal lx = 2.0, ly = 1.0;
    PetscOptionsBegin(comm, nullptr, "Distributed FD validation", nullptr);
    PetscCall(PetscOptionsInt("-p", "B-spline degree", nullptr,
        degree, &degree, nullptr));
    PetscCall(PetscOptionsInt("-ex", "x knot spans", nullptr,
        ex, &ex, nullptr));
    PetscCall(PetscOptionsInt("-ey", "y knot spans", nullptr,
        ey, &ey, nullptr));
    PetscCall(PetscOptionsReal("-lx", "physical x length", nullptr,
        lx, &lx, nullptr));
    PetscCall(PetscOptionsReal("-ly", "physical y length", nullptr,
        ly, &ly, nullptr));
    PetscOptionsEnd();
    PetscCheck(degree >= 2 && ex > 0 && ey > 0, comm,
        PETSC_ERR_ARG_OUTOFRANGE, "p>=2 and positive Ex,Ey are required");
    const auto knots_x = lor::open_uniform_knots_1d(degree, ex);
    const auto knots_y = lor::open_uniform_knots_1d(degree, ey);
    const PetscInt mx = ex + degree - 2;
    const PetscInt my = ey + degree - 2;
    const PetscInt global_size = mx * my;
    PetscCheck(ranks <= mx && ranks <= my, comm, PETSC_ERR_SUP,
        "Validation requires ranks<=min(mx,my)");

    // Deliberately choose a legal uneven contiguous PETSc ownership. The
    // shifted boundary normally splits an x-line and catches column assumptions.
    const PetscInt begin_balanced = (global_size * rank) / ranks;
    const PetscInt end_balanced = (global_size * (rank + 1)) / ranks;
    PetscInt local_size = end_balanced - begin_balanced;
    if (ranks > 1 && rank == 0 && local_size > 1)
        --local_size;
    else if (ranks > 1 && rank == 1)
        ++local_size;

    lor::DerivativeGrevilleAssemblyOptions assembly_options;
    assembly_options.assemble_reference_stiffness = false;
    assembly_options.assemble_exact_derivative_masses = false;
    assembly_options.retain_intermediates = false;
    assembly_options.local_free_dofs = local_size;
    lor::DerivativeGreville2DResult assembled;
    PetscCall(lor::assemble_derivative_greville_stiffness_2d(comm, degree,
        knots_x, knots_y, lx, ly, assembly_options, &assembled));
    Vec rhs = nullptr, solution = nullptr, residual = nullptr, moved = nullptr;
    PetscCall(MatCreateVecs(assembled.preconditioner, &rhs, &residual));
    PetscCall(VecDuplicate(rhs, &solution));
    PetscCall(VecDuplicate(rhs, &moved));
    PetscInt actual_local = 0;
    PetscCall(VecGetLocalSize(rhs, &actual_local));
    PetscCheck(actual_local == local_size, comm, PETSC_ERR_PLIB,
        "Assembled P did not preserve the requested uneven Vec ownership");

    lor::FastDiagonalizationOptions2D options;
    options.degree = degree;
    options.knots[0] = knots_x;
    options.knots[1] = knots_y;
    options.length_x = lx;
    options.length_y = ly;
    lor::FastDiagonalizationContext2D distributed;
    PetscCall(lor::setup_fast_diagonalization_2d(
        comm, options, rhs, &distributed));

    PetscInt begin = 0, end = 0;
    PetscCall(VecGetOwnershipRange(rhs, &begin, &end));
    PetscScalar *pattern = nullptr;
    PetscCall(VecGetArray(rhs, &pattern));
    for (PetscInt global = begin; global < end; ++global)
    {
        const PetscInt i = global % mx;
        const PetscInt j = global / mx;
        pattern[global - begin] = static_cast<PetscScalar>(1+i+100000*j);
    }
    PetscCall(VecRestoreArray(rhs, &pattern));
    PetscCall(lor::fast_diagonalization_layout_round_trip(
        &distributed, rhs, moved));
    PetscBool identical = PETSC_FALSE;
    PetscCall(VecEqual(rhs, moved, &identical));
    PetscCheck(identical, comm, PETSC_ERR_PLIB,
        "PETSc->Y->X->Y->PETSc changed an exact integer pattern");

    // Independent serial FD on every rank is a validation oracle only. It is
    // never used by the production distributed apply.
    lor::FastDiagonalizationContext2D serial;
    PetscCall(lor::setup_fast_diagonalization_2d(
        PETSC_COMM_SELF, options, &serial));
    std::vector<PetscScalar> full_rhs(global_size, 0.0);
    std::vector<PetscScalar> full_solution(global_size, 0.0);
    for (int sample = 0; sample < 3; ++sample)
    {
        PetscCall(fill_rhs(rhs, mx, sample));
        for (PetscInt global = 0; global < global_size; ++global)
            full_rhs[global] =
                std::sin((0.07 + 0.01 * sample) * (global + 1)) +
                0.03 * (global % mx) - 0.02 * (global / mx);
        PetscCall(lor::apply_fast_diagonalization_2d(
            &serial, full_rhs.data(), full_solution.data()));
        PetscCall(lor::apply_fast_diagonalization_2d(
            &distributed, rhs, solution));
        const PetscScalar *local_solution = nullptr;
        PetscCall(VecGetArrayRead(solution, &local_solution));
        PetscReal local_difference = 0.0, local_scale = 0.0;
        for (PetscInt global = begin; global < end; ++global)
        {
            const PetscReal difference = PetscAbsScalar(
                local_solution[global-begin] - full_solution[global]);
            local_difference = std::max(local_difference, difference);
            local_scale = std::max(local_scale,
                PetscAbsScalar(full_solution[global]));
        }
        PetscCall(VecRestoreArrayRead(solution, &local_solution));
        PetscReal difference = 0.0, scale = 0.0;
        PetscCallMPI(MPI_Allreduce(&local_difference, &difference, 1,
            MPIU_REAL, MPI_MAX, comm));
        PetscCallMPI(MPI_Allreduce(&local_scale, &scale, 1,
            MPIU_REAL, MPI_MAX, comm));
        PetscCheck(difference <= 5.0e-12 * std::max<PetscReal>(scale, 1.0),
            comm, PETSC_ERR_PLIB,
            "Distributed FD differs from serial oracle: %.6e",
            static_cast<double>(difference/std::max<PetscReal>(scale,1.0)));
        PetscCall(MatMult(assembled.preconditioner, solution, residual));
        PetscCall(VecAXPY(residual, -1.0, rhs));
        PetscReal residual_norm = 0.0, rhs_norm = 0.0;
        PetscCall(VecNorm(residual, NORM_2, &residual_norm));
        PetscCall(VecNorm(rhs, NORM_2, &rhs_norm));
        PetscCheck(residual_norm <= 1.0e-9 * rhs_norm, comm,
            PETSC_ERR_PLIB, "Distributed FD inverse residual %.6e",
            static_cast<double>(residual_norm/rhs_norm));
    }
    PetscInt eigensolves = 0;
    PetscCallMPI(MPI_Allreduce(&distributed.statistics.eigensolve_calls,
        &eigensolves, 1, MPIU_INT, MPI_SUM, comm));
    PetscCheck(eigensolves == 2 && distributed.statistics.setup_calls == 1 &&
        distributed.statistics.apply_calls == 3, comm, PETSC_ERR_PLIB,
        "Distributed FD did not cache exactly two root eigensolves");

    PetscCall(VecDestroy(&moved));
    PetscCall(VecDestroy(&residual));
    PetscCall(VecDestroy(&solution));
    PetscCall(VecDestroy(&rhs));
    PetscCall(lor::destroy_derivative_greville_result(&assembled));
    PetscCall(PetscPrintf(comm,
        "fast_diagonalization_mpi_validation: p=%" PetscInt_FMT
        " Ex=%" PetscInt_FMT " Ey=%" PetscInt_FMT " passed\n",
        degree, ex, ey));
    PetscFunctionReturn(PETSC_SUCCESS);
}
} // namespace

int main(int argc, char **argv)
{
    PetscInitialize(&argc, &argv, nullptr, nullptr);
    const PetscErrorCode error = run();
    PetscFinalize();
    return error == PETSC_SUCCESS ? 0 : 1;
}
