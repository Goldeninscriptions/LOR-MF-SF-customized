#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Assembly/PeriodicGrevilleMassPreconditioner.hpp"
#include "Element/PeriodicBSplineBasis1D.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

void require(const bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void require_close(const double actual, const double expected,
    const double tolerance, const std::string &message)
{
    if (std::abs(actual - expected) >
        tolerance * std::max({1.0, std::abs(actual), std::abs(expected)}))
        throw std::runtime_error(message);
}

std::vector<double> dense(const lor::SparseMatrix1D &matrix)
{
    const int size = matrix.size();
    std::vector<double> result(static_cast<std::size_t>(size) * size, 0.0);
    for (int row = 0; row < size; ++row)
        for (const auto &entry : matrix.rows[row])
            result[static_cast<std::size_t>(row) * size + entry.first] =
                entry.second;
    return result;
}

void require_spd(const lor::SparseMatrix1D &matrix,
    const std::string &name)
{
    const int size = matrix.size();
    auto factor = dense(matrix);
    for (int row = 0; row < size; ++row)
        for (int column = 0; column <= row; ++column)
        {
            double value =
                factor[static_cast<std::size_t>(row) * size + column];
            for (int inner = 0; inner < column; ++inner)
                value -=
                    factor[static_cast<std::size_t>(row) * size + inner] *
                    factor[static_cast<std::size_t>(column) * size + inner];
            if (row == column)
            {
                require(value > 0.0, name + " is not positive definite");
                factor[static_cast<std::size_t>(row) * size + column] =
                    std::sqrt(value);
            }
            else
                factor[static_cast<std::size_t>(row) * size + column] =
                    value /
                    factor[static_cast<std::size_t>(column) * size + column];
        }
}

void require_symmetric_circulant(const lor::SparseMatrix1D &matrix,
    const double tolerance, const std::string &name)
{
    const int size = matrix.size();
    for (int row = 0; row < size; ++row)
        for (int column = 0; column < size; ++column)
        {
            require_close(matrix.value(row, column),
                matrix.value(column, row), tolerance,
                name + " is not symmetric");
            require_close(matrix.value(row, column),
                matrix.value((row + 1) % size, (column + 1) % size),
                tolerance, name + " is not circulant");
        }
}

void require_symmetric(const lor::SparseMatrix1D &matrix,
    const double tolerance, const std::string &name)
{
    for (int row = 0; row < matrix.size(); ++row)
        for (int column = 0; column < matrix.size(); ++column)
            require_close(matrix.value(row, column),
                matrix.value(column, row), tolerance,
                name + " is not symmetric");
}

void require_total_sum(const lor::SparseMatrix1D &matrix,
    const double expected, const double tolerance, const std::string &name)
{
    double sum = 0.0;
    for (const auto &row : matrix.rows)
        for (const auto &entry : row)
            sum += entry.second;
    require_close(sum, expected, tolerance,
        name + " has an incorrect total sum");
}

void require_row_sum(const lor::SparseMatrix1D &matrix,
    const double expected, const double tolerance, const std::string &name)
{
    for (int row = 0; row < matrix.size(); ++row)
    {
        double sum = 0.0;
        for (const auto &entry : matrix.rows[row])
            sum += entry.second;
        require_close(sum, expected, tolerance,
            name + " has an incorrect row sum");
    }
}

void validate_cubic_knots()
{
    const auto knots = lor::periodic_uniform_knots_1d(3, 5);
    const std::vector<double> expected{
        -0.6, -0.4, -0.2, 0.0, 0.2, 0.4,
        0.6, 0.8, 1.0, 1.2, 1.4, 1.6};
    require(knots.size() == expected.size(),
        "Cubic periodic knot count is incorrect");
    for (std::size_t index = 0; index < knots.size(); ++index)
        require_close(knots[index], expected[index], 2.0e-15,
            "Cubic periodic knot extension is incorrect");
}

void validate_nonuniform_knots()
{
    const std::vector<double> physical{0.0, 0.1, 0.35, 0.6, 0.82, 1.0};
    const auto knots = lor::periodic_extended_knots_1d(3, physical);
    const std::vector<double> expected{
        -0.65, -0.4, -0.18, 0.0, 0.1, 0.35,
        0.6, 0.82, 1.0, 1.1, 1.35, 1.6};
    require(knots.size() == expected.size(),
        "Nonuniform periodic knot count is incorrect");
    for (std::size_t index = 0; index < knots.size(); ++index)
        require_close(knots[index], expected[index], 2.0e-15,
            "Nonuniform periodic knot extension is incorrect");

    const lor::PeriodicBSplineBasis1D basis(3, knots);
    for (const double parameter : {0.02, 0.27, 0.73, 0.98})
    {
        const auto value = basis.evaluate_N_der1(parameter);
        const auto shifted = basis.evaluate_N_der1(parameter + 1.0);
        require(value.basis_indices == shifted.basis_indices,
            "Nonuniform periodic shift changed logical indices");
        double sum = 0.0;
        double derivative_sum = 0.0;
        for (std::size_t local = 0; local < value.N.size(); ++local)
        {
            sum += value.N[local];
            derivative_sum += value.dN[local];
            require_close(value.N[local], shifted.N[local], 2.0e-13,
                "Nonuniform periodic basis value changed after one period");
            require_close(value.dN[local], shifted.dN[local], 2.0e-12,
                "Nonuniform periodic derivative changed after one period");
        }
        require_close(sum, 1.0, 2.0e-13,
            "Nonuniform periodic basis violates partition of unity");
        require_close(derivative_sum, 0.0, 2.0e-12,
            "Nonuniform periodic derivatives do not sum to zero");
    }

    const auto factors =
        lor::build_periodic_greville_mass_preconditioner_1d(3, knots);
    require_symmetric(factors.spline_mass, 5.0e-13,
        "Nonuniform periodic spline mass");
    require_symmetric(factors.greville_mass, 5.0e-13,
        "Nonuniform periodic Greville mass");
    require_symmetric(factors.transformed_mass, 2.0e-12,
        "Nonuniform periodic transformed mass");
    require_spd(factors.spline_mass,
        "Nonuniform periodic spline mass");
    require_spd(factors.greville_mass,
        "Nonuniform periodic Greville mass");
    require_spd(factors.transformed_mass,
        "Nonuniform periodic transformed mass");
    require_total_sum(factors.spline_mass, 1.0, 5.0e-13,
        "Nonuniform periodic spline mass");
    require_total_sum(factors.greville_mass, 1.0, 5.0e-13,
        "Nonuniform periodic Greville mass");
    require_total_sum(factors.transformed_mass, 1.0, 2.0e-12,
        "Nonuniform periodic transformed mass");
    std::cout << "periodic_1d nonuniform p=3 elements=5\n";
}

void validate_basis(const int degree, const int elements)
{
    const auto knots =
        lor::periodic_uniform_knots_1d(degree, elements, -0.5, 2.0);
    const lor::PeriodicBSplineBasis1D basis(degree, knots);
    require(basis.num_basis() == elements,
        "Periodic basis count must equal the element count");
    const std::vector<double> sample_parameters{
        -0.5, -0.5 + 0.137 * basis.period(),
        -0.5 + 0.499 * basis.period(), 2.0 - 1.0e-10};
    for (const double parameter : sample_parameters)
    {
        const auto value = basis.evaluate_N_der1(parameter);
        const auto shifted =
            basis.evaluate_N_der1(parameter + basis.period());
        require(value.basis_indices == shifted.basis_indices,
            "Periodic shift changed the active logical indices");
        require(value.basis_indices.size() ==
                static_cast<std::size_t>(degree + 1),
            "Uniform periodic element must have p+1 logical basis functions");
        double partition = 0.0;
        double derivative_partition = 0.0;
        for (std::size_t local = 0; local < value.N.size(); ++local)
        {
            require(value.basis_indices[local] >= 0 &&
                    value.basis_indices[local] < elements,
                "Periodic logical basis index is out of range");
            partition += value.N[local];
            derivative_partition += value.dN[local];
            require_close(value.N[local], shifted.N[local], 2.0e-13,
                "Periodic basis value changed after one period");
            require_close(value.dN[local], shifted.dN[local], 2.0e-12,
                "Periodic basis derivative changed after one period");
        }
        require_close(partition, 1.0, 2.0e-13,
            "Periodic basis violates partition of unity");
        require_close(derivative_partition, 0.0, 2.0e-12,
            "Periodic basis derivatives do not sum to zero");
    }
}

void validate_mass_factors(const int degree, const int elements)
{
    const double length = 2.5;
    const double h = length / elements;
    const auto factors =
        lor::build_periodic_greville_mass_preconditioner_1d(
            degree,
            lor::periodic_uniform_knots_1d(
                degree, elements, -0.5, -0.5 + length));
    require(factors.spline_mass.size() == elements &&
            factors.greville_mass.size() == elements &&
            factors.collocation.size() == elements &&
            factors.transformed_mass.size() == elements,
        "Periodic mass factor shape is incorrect");
    require_row_sum(factors.spline_mass, h, 5.0e-13,
        "Periodic spline mass");
    require_row_sum(factors.greville_mass, h, 5.0e-13,
        "Periodic Greville mass");
    require_row_sum(factors.collocation, 1.0, 5.0e-13,
        "Periodic collocation");
    require_row_sum(factors.transformed_mass, h, 2.0e-12,
        "Periodic transformed mass");
    require_symmetric_circulant(factors.spline_mass, 5.0e-13,
        "Periodic spline mass");
    require_symmetric_circulant(factors.greville_mass, 5.0e-13,
        "Periodic Greville mass");
    require_symmetric_circulant(factors.transformed_mass, 2.0e-12,
        "Periodic transformed mass");
    require_spd(factors.spline_mass, "Periodic spline mass");
    require_spd(factors.greville_mass, "Periodic Greville mass");
    require_spd(factors.transformed_mass, "Periodic transformed mass");

    if (degree == 1)
    {
        for (int row = 0; row < elements; ++row)
            for (int column = 0; column < elements; ++column)
            {
                require_close(factors.collocation.value(row, column),
                    row == column ? 1.0 : 0.0, 5.0e-14,
                    "Periodic p=1 collocation is not the identity");
                require_close(factors.spline_mass.value(row, column),
                    factors.transformed_mass.value(row, column), 5.0e-14,
                    "Periodic p=1 transformed mass is not exact");
            }
    }

    std::cout << "periodic_1d p=" << degree
              << " elements=" << elements
              << " dofs=" << factors.spline_mass.size()
              << " nnz_M=" << factors.spline_mass.nonzeros()
              << " nnz_P=" << factors.transformed_mass.nonzeros() << '\n';
}

void validate_tensor_readiness()
{
    constexpr int degree = 3;
    constexpr int elements = 6;
    const auto factors =
        lor::build_periodic_greville_mass_preconditioner_1d(
            degree, lor::periodic_uniform_knots_1d(degree, elements));
    const auto mass_2d = lor::sparse_kronecker_product(
        factors.spline_mass, factors.spline_mass);
    const auto preconditioner_2d = lor::sparse_kronecker_product(
        factors.transformed_mass, factors.transformed_mass);
    require(mass_2d.size() == elements * elements &&
            preconditioner_2d.size() == elements * elements,
        "Periodic one-dimensional factors are not tensor-product ready");
    require_row_sum(mass_2d, 1.0 / (elements * elements), 2.0e-12,
        "Periodic tensor mass");
    require_row_sum(preconditioner_2d,
        1.0 / (elements * elements), 5.0e-12,
        "Periodic tensor transformed mass");
}

} // namespace

int main()
{
    try
    {
        validate_cubic_knots();
        validate_nonuniform_knots();
        for (int degree = 1; degree <= 5; ++degree)
            validate_basis(degree, degree + 5);
        validate_mass_factors(1, 8);
        validate_mass_factors(2, 8);
        validate_mass_factors(3, 8);
        validate_mass_factors(4, 10);
        validate_mass_factors(5, 12);
        validate_tensor_readiness();
    }
    catch (const std::exception &error)
    {
        std::cerr << "periodic_bspline_1d_test: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
