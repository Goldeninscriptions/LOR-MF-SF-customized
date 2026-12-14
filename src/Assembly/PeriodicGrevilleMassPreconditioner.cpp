#include "Assembly/PeriodicGrevilleMassPreconditioner.hpp"

#include "Element/GaussQuadrature.hpp"
#include "Element/PeriodicBSplineBasis1D.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

namespace lor
{
namespace
{

class CyclicMassAccumulator
{
public:
    CyclicMassAccumulator(const int size, const int half_bandwidth)
        : size_(size), half_bandwidth_(half_bandwidth),
          width_(std::min(size, 2 * half_bandwidth + 1)),
          entries_(static_cast<std::size_t>(size) * width_, 0.0)
    {
    }

    void add(const int row, const int column, const double value)
    {
        entries_[static_cast<std::size_t>(row) * width_ +
            slot(row, column)] += value;
    }

    SparseMatrix1D sparse() const
    {
        SparseMatrix1D result;
        result.rows.resize(size_);
        for (int row = 0; row < size_; ++row)
            for (int column = 0; column < size_; ++column)
            {
                const int storage = slot_if_present(row, column);
                if (storage < 0)
                    continue;
                const double value = entries_[
                    static_cast<std::size_t>(row) * width_ + storage];
                if (value != 0.0)
                    result.rows[row].emplace_back(column, value);
            }
        return result;
    }

private:
    int size_ = 0;
    int half_bandwidth_ = 0;
    int width_ = 0;
    std::vector<double> entries_;

    int slot(const int row, const int column) const
    {
        const int result = slot_if_present(row, column);
        if (result < 0)
            throw std::logic_error(
                "Periodic mass entry lies outside the cyclic bandwidth");
        return result;
    }

    int slot_if_present(const int row, const int column) const noexcept
    {
        if (width_ == size_)
            return column;
        const int forward = (column - row + size_) % size_;
        if (forward <= half_bandwidth_)
            return half_bandwidth_ + forward;
        if (forward >= size_ - half_bandwidth_)
            return half_bandwidth_ + forward - size_;
        return -1;
    }
};

SparseMatrix1D transpose(const SparseMatrix1D &matrix)
{
    SparseMatrix1D result;
    result.rows.resize(matrix.size());
    for (int row = 0; row < matrix.size(); ++row)
        for (const auto &entry : matrix.rows[row])
            result.rows[entry.first].emplace_back(row, entry.second);
    return result;
}

SparseMatrix1D multiply(const SparseMatrix1D &left,
    const SparseMatrix1D &right)
{
    if (left.size() != right.size())
        throw std::invalid_argument(
            "Periodic sparse product requires equal square shapes");
    SparseMatrix1D result;
    result.rows.resize(left.size());
    for (int row = 0; row < left.size(); ++row)
    {
        std::map<int, double> accumulated;
        for (const auto &left_entry : left.rows[row])
            for (const auto &right_entry : right.rows[left_entry.first])
                accumulated[right_entry.first] +=
                    left_entry.second * right_entry.second;
        for (const auto &entry : accumulated)
            if (entry.second != 0.0)
                result.rows[row].push_back(entry);
    }
    return result;
}

SparseMatrix1D assemble_periodic_collocation(
    const PeriodicBSplineBasis1D &basis,
    const std::vector<double> &points)
{
    if (static_cast<int>(points.size()) != basis.num_basis())
        throw std::invalid_argument(
            "Periodic collocation point and basis counts differ");
    SparseMatrix1D result;
    result.rows.resize(points.size());
    for (int row = 0; row < static_cast<int>(points.size()); ++row)
    {
        const auto values = basis.evaluate_N(points[row]);
        for (int local = 0;
             local < static_cast<int>(values.basis_indices.size()); ++local)
            if (values.N[local] != 0.0)
                result.rows[row].emplace_back(
                    values.basis_indices[local], values.N[local]);
    }
    return result;
}

SparseMatrix1D assemble_periodic_p1_mass(
    const std::vector<double> &lifted_points, const double period)
{
    const int size = static_cast<int>(lifted_points.size());
    if (size < 2)
        throw std::invalid_argument(
            "Periodic P1 mass requires at least two Greville points");
    std::vector<std::map<int, double>> rows(size);
    for (int cell = 0; cell < size; ++cell)
    {
        const int next = (cell + 1) % size;
        const double right = next == 0 ?
            lifted_points.front() + period : lifted_points[next];
        const double length = right - lifted_points[cell];
        if (!(length > 0.0))
            throw std::invalid_argument(
                "Periodic Greville grid must be cyclically increasing");
        rows[cell][cell] += length / 3.0;
        rows[cell][next] += length / 6.0;
        rows[next][cell] += length / 6.0;
        rows[next][next] += length / 3.0;
    }
    SparseMatrix1D result;
    result.rows.resize(size);
    for (int row = 0; row < size; ++row)
        result.rows[row].assign(rows[row].begin(), rows[row].end());
    return result;
}

} // namespace

SparseMatrix1D assemble_periodic_bspline_mass_1d(
    const int degree, const std::vector<double> &extended_knots)
{
    const PeriodicBSplineBasis1D periodic_basis(degree, extended_knots);
    const QuadratureRule1D quadrature = gauss_legendre_rule(degree + 1);
    const BSplineBasis1D extended_basis(
        degree, extended_knots, quadrature.points);
    const auto &values = extended_basis.N_Gauss();
    const int points = static_cast<int>(quadrature.points.size());
    CyclicMassAccumulator mass(
        periodic_basis.num_basis(), degree);

    for (int cell = 0; cell < periodic_basis.num_elements(); ++cell)
    {
        const int span = degree + cell;
        const double left = extended_knots[span];
        const double right = extended_knots[span + 1];
        const double half_length = 0.5 * (right - left);
        for (int point = 0; point < points; ++point)
        {
            const double weight =
                half_length * quadrature.weights[point];
            const std::size_t offset =
                (static_cast<std::size_t>(span) * points + point) *
                (degree + 1);
            for (int local_row = 0; local_row <= degree; ++local_row)
            {
                const int row =
                    (span - degree + local_row) % periodic_basis.num_basis();
                for (int local_column = 0;
                     local_column <= degree; ++local_column)
                {
                    const int column = (span - degree + local_column) %
                        periodic_basis.num_basis();
                    mass.add(row, column,
                        weight * values[offset + local_row] *
                            values[offset + local_column]);
                }
            }
        }
    }

    return mass.sparse();
}

PeriodicGrevilleMassPreconditioner1D
build_periodic_greville_mass_preconditioner_1d(
    const int degree, const std::vector<double> &extended_knots)
{
    const PeriodicBSplineBasis1D basis(degree, extended_knots);
    PeriodicGrevilleMassPreconditioner1D result;
    result.degree = degree;
    result.elements = basis.num_elements();
    result.lower = basis.lower();
    result.upper = basis.upper();
    result.extended_knots = extended_knots;
    result.lifted_greville_points = basis.lifted_greville_points();
    result.greville_points = basis.wrapped_greville_points();

    result.spline_mass =
        assemble_periodic_bspline_mass_1d(degree, extended_knots);
    result.greville_mass = assemble_periodic_p1_mass(
        result.lifted_greville_points, basis.period());
    result.collocation =
        assemble_periodic_collocation(basis, result.greville_points);
    result.transformed_mass = multiply(transpose(result.collocation),
        multiply(result.greville_mass, result.collocation));
    return result;
}

} // namespace lor
