#include "Assembly/DerivativeGrevilleStiffness.hpp"
#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Solver/FastDiagonalizationPC.hpp"

#include <petscsys.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace
{

PetscErrorCode relative_frobenius(Mat reference, Mat candidate,
    PetscReal *relative)
{
    PetscFunctionBeginUser;
    Mat difference = nullptr;
    PetscCall(MatDuplicate(reference, MAT_COPY_VALUES, &difference));
    PetscCall(MatAXPY(
        difference, -1.0, candidate, DIFFERENT_NONZERO_PATTERN));
    PetscReal numerator = 0.0;
    PetscReal denominator = 0.0;
    PetscCall(MatNorm(difference, NORM_FROBENIUS, &numerator));
    PetscCall(MatNorm(reference, NORM_FROBENIUS, &denominator));
    PetscCall(MatDestroy(&difference));
    PetscCheck(denominator > 0.0, PETSC_COMM_SELF, PETSC_ERR_FP,
        "FD validation reference matrix has zero Frobenius norm");
    *relative = numerator / denominator;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode assemble_kron_sum(
    const lor::FastDiagonalizationContext2D &fd, Mat *matrix)
{
    PetscFunctionBeginUser;
    PetscCheck(matrix != nullptr, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL,
        "Kronecker output matrix must not be null");
    const PetscInt mx = fd.x.size;
    const PetscInt my = fd.y.size;
    const PetscInt size = mx * my;
    PetscCheck(fd.x.derivative_operator.size() ==
            static_cast<std::size_t>(mx) * mx &&
        fd.x.mass_operator.size() == static_cast<std::size_t>(mx) * mx &&
        fd.y.derivative_operator.size() ==
            static_cast<std::size_t>(my) * my &&
        fd.y.mass_operator.size() == static_cast<std::size_t>(my) * my,
        PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
        "FD validation requires retained 1D operators");
    PetscCall(MatCreateSeqAIJ(
        PETSC_COMM_SELF, size, size, size, nullptr, matrix));
    for (PetscInt column_y = 0; column_y < my; ++column_y)
        for (PetscInt column_x = 0; column_x < mx; ++column_x)
        {
            const PetscInt column = column_x + mx * column_y;
            for (PetscInt row_y = 0; row_y < my; ++row_y)
                for (PetscInt row_x = 0; row_x < mx; ++row_x)
                {
                    const PetscInt row = row_x + mx * row_y;
                    const PetscScalar value =
                        fd.alpha *
                            fd.y.mass_operator[row_y + my * column_y] *
                            fd.x.derivative_operator[row_x + mx * column_x] +
                        fd.beta *
                            fd.y.derivative_operator[row_y + my * column_y] *
                            fd.x.mass_operator[row_x + mx * column_x];
                    if (value != PetscScalar(0.0))
                        PetscCall(MatSetValue(
                            *matrix, row, column, value, INSERT_VALUES));
                }
        }
    PetscCall(MatAssemblyBegin(*matrix, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(*matrix, MAT_FINAL_ASSEMBLY));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode fill_rhs(Vec vector, const int sample)
{
    PetscFunctionBeginUser;
    PetscInt size = 0;
    PetscCall(VecGetSize(vector, &size));
    for (PetscInt i = 0; i < size; ++i)
    {
        const PetscScalar value =
            std::sin((0.13 + 0.02 * sample) * (i + 1)) +
            0.2 * std::cos((0.31 + 0.01 * sample) * (i + 2));
        PetscCall(VecSetValue(vector, i, value, INSERT_VALUES));
    }
    PetscCall(VecAssemblyBegin(vector));
    PetscCall(VecAssemblyEnd(vector));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode check_action(Mat assembled, Mat kron, Vec input,
    const PetscReal tolerance)
{
    PetscFunctionBeginUser;
    Vec first = nullptr;
    Vec second = nullptr;
    PetscCall(VecDuplicate(input, &first));
    PetscCall(VecDuplicate(input, &second));
    PetscCall(MatMult(assembled, input, first));
    PetscCall(MatMult(kron, input, second));
    PetscCall(VecAXPY(second, -1.0, first));
    PetscReal error = 0.0;
    PetscReal scale = 0.0;
    PetscCall(VecNorm(second, NORM_2, &error));
    PetscCall(VecNorm(first, NORM_2, &scale));
    PetscCheck(error <= tolerance * std::max<PetscReal>(scale, 1.0),
        PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD Kronecker and assembled P actions differ: %.6e",
        static_cast<double>(error / std::max<PetscReal>(scale, 1.0)));
    PetscCall(VecDestroy(&second));
    PetscCall(VecDestroy(&first));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode validate_degree(const int degree)
{
    PetscFunctionBeginUser;
    constexpr int elements_x = 4;
    constexpr int elements_y = 7;
    constexpr double length_x = 2.0;
    constexpr double length_y = 1.0;
    const auto knots_x =
        lor::open_uniform_knots_1d(degree, elements_x);
    const auto knots_y =
        lor::open_uniform_knots_1d(degree, elements_y);

    lor::DerivativeGreville2DResult assembled;
    lor::DerivativeGrevilleAssemblyOptions assembly_options;
    assembly_options.assemble_reference_stiffness = false;
    assembly_options.assemble_exact_derivative_masses = false;
    assembly_options.retain_intermediates = false;
    PetscCall(lor::assemble_derivative_greville_stiffness_2d(
        PETSC_COMM_SELF, degree, knots_x, knots_y, length_x, length_y,
        assembly_options, &assembled));

    lor::FastDiagonalizationOptions2D options;
    options.degree = degree;
    options.knots[0] = knots_x;
    options.knots[1] = knots_y;
    options.length_x = length_x;
    options.length_y = length_y;
    options.validation_tolerance = 1.0e-9;
    options.retain_1d_operators = true;
    lor::FastDiagonalizationContext2D fd;
    PetscCall(lor::setup_fast_diagonalization_2d(
        PETSC_COMM_SELF, options, &fd));

    const PetscInt expected_mx = elements_x + degree - 2;
    const PetscInt expected_my = elements_y + degree - 2;
    PetscCheck(fd.x.size == expected_mx && fd.y.size == expected_my,
        PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
        "FD restricted 1D dimensions are incorrect");
    PetscCheck(assembled.num_free_dofs == expected_mx * expected_my,
        PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
        "FD and assembled free dimensions differ");
    PetscCheck(std::abs(fd.alpha - 0.5) <= 1.0e-15 &&
        std::abs(fd.beta - 2.0) <= 1.0e-15,
        PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD physical rectangle weights are incorrect");

    // The independent assembled comparison is also the effective permutation
    // test: any non-x-fast free ID map makes this matrix identity fail.
    Mat kron = nullptr;
    PetscCall(assemble_kron_sum(fd, &kron));
    PetscReal matrix_error = 0.0;
    PetscCall(relative_frobenius(
        assembled.preconditioner, kron, &matrix_error));
    PetscCheck(matrix_error <= 1.0e-10, PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "p=%d FD Kronecker identity error %.6e exceeds tolerance",
        degree, static_cast<double>(matrix_error));

    Vec rhs = nullptr;
    Vec solution = nullptr;
    Vec residual = nullptr;
    PetscCall(MatCreateVecs(assembled.preconditioner, &rhs, &residual));
    PetscCall(VecDuplicate(rhs, &solution));
    const std::vector<PetscScalar> original_x = fd.x.eigenvectors;
    const std::vector<PetscScalar> original_y = fd.y.eigenvectors;
    const PetscScalar *const first_workspace = fd.work_first.data();
    const PetscScalar *const second_workspace = fd.work_second.data();
    for (int sample = 0; sample < 3; ++sample)
    {
        PetscCall(fill_rhs(rhs, sample));
        PetscCall(check_action(
            assembled.preconditioner, kron, rhs, 1.0e-10));
        PetscCall(lor::apply_fast_diagonalization_2d(&fd, rhs, solution));
        PetscCall(MatMult(assembled.preconditioner, solution, residual));
        PetscCall(VecAXPY(residual, -1.0, rhs));
        PetscReal residual_norm = 0.0;
        PetscReal rhs_norm = 0.0;
        PetscCall(VecNorm(residual, NORM_2, &residual_norm));
        PetscCall(VecNorm(rhs, NORM_2, &rhs_norm));
        PetscCheck(residual_norm <= 1.0e-9 * rhs_norm,
            PETSC_COMM_SELF, PETSC_ERR_PLIB,
            "p=%d FD inverse relative residual %.6e exceeds tolerance",
            degree, static_cast<double>(residual_norm / rhs_norm));
    }
    PetscCheck(fd.statistics.setup_calls == 1 &&
        fd.statistics.apply_calls == 3,
        PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD setup/apply counters do not show one setup and three reuses");
    PetscCheck(fd.work_first.data() == first_workspace &&
        fd.work_second.data() == second_workspace,
        PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD apply replaced a reusable workspace");
    PetscCheck(fd.x.eigenvectors == original_x &&
        fd.y.eigenvectors == original_y,
        PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD apply modified cached generalized eigenvectors");

    PetscCall(VecDestroy(&residual));
    PetscCall(VecDestroy(&solution));
    PetscCall(VecDestroy(&rhs));
    PetscCall(MatDestroy(&kron));
    PetscCall(lor::destroy_derivative_greville_result(&assembled));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode validate_quadratic_1d_identity()
{
    PetscFunctionBeginUser;
    constexpr int degree = 2;
    const auto knots = lor::open_uniform_knots_1d(degree, 8);
    lor::DerivativeGrevilleFDFactors1D factors;
    PetscCall(lor::assemble_derivative_greville_fd_factors_1d(
        PETSC_COMM_SELF, degree, knots, &factors));
    lor::DerivativeGreville1DResult reference;
    lor::DerivativeGrevilleAssemblyOptions options;
    options.assemble_exact_derivative_masses = false;
    options.retain_intermediates = false;
    PetscCall(lor::assemble_derivative_greville_stiffness_1d(
        PETSC_COMM_SELF, degree, knots, options, &reference));
    PetscReal error = 0.0;
    PetscCall(relative_frobenius(
        reference.stiffness, factors.derivative, &error));
    PetscCheck(error <= 2.0e-12, PETSC_COMM_SELF, PETSC_ERR_PLIB,
        "FD p=2 one-dimensional A differs from exact stiffness: %.6e",
        static_cast<double>(error));
    PetscCall(lor::destroy_derivative_greville_result(&reference));
    PetscCall(lor::destroy_derivative_greville_fd_factors(&factors));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode run()
{
    PetscFunctionBeginUser;
    PetscCall(validate_quadratic_1d_identity());
    for (const int degree : {2, 3, 5})
        PetscCall(validate_degree(degree));
    PetscCall(PetscPrintf(PETSC_COMM_SELF,
        "fast_diagonalization_validation: p=2,3,5 passed\n"));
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
