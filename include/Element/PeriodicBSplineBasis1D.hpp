#ifndef LOR_ELEMENT_PERIODIC_BSPLINE_BASIS_1D_HPP
#define LOR_ELEMENT_PERIODIC_BSPLINE_BASIS_1D_HPP

#include "Element/BSplineBasis1D.hpp"

#include <vector>

namespace lor
{

// Periodically extend the physical breakpoints {a=xi_0,...,xi_E=b} by
// copying the last p knot intervals to the left and the first p intervals to
// the right.  This supports nonuniform simple knot spans as well as uniform
// grids and returns E+2p+1 knots.
std::vector<double> periodic_extended_knots_1d(
    int degree, const std::vector<double> &physical_breakpoints);

// Construct the periodically extended knot vector for a maximum-continuity
// degree-p space on [lower, upper] with the requested number of uniform
// positive knot spans.  The returned vector contains p knots to the left and
// p knots to the right of the physical interval; it is not an open/clamped
// knot vector.
std::vector<double> periodic_uniform_knots_1d(int degree, int elements,
    double lower = 0.0, double upper = 1.0);

// One-dimensional maximum-continuity periodic B-spline basis.  Cox--de Boor
// values are evaluated on an ordinary periodically extended knot vector, then
// the E+p extended basis indices are folded onto E periodic coefficients by
//     extended_index -> extended_index mod E.
//
// The class intentionally owns and reuses BSplineBasis1D rather than changing
// that open/nonperiodic evaluator's contiguous-index contract.
class PeriodicBSplineBasis1D
{
public:
    struct PointEvaluation
    {
        std::vector<int> basis_indices;
        std::vector<double> N;
    };

    struct PointDerivativeEvaluation
    {
        std::vector<int> basis_indices;
        std::vector<double> N;
        std::vector<double> dN;
    };

    PeriodicBSplineBasis1D(
        int degree, const std::vector<double> &extended_knots);

    int degree() const noexcept { return degree_; }
    int num_basis() const noexcept { return elements_; }
    int num_elements() const noexcept { return elements_; }
    double lower() const noexcept { return lower_; }
    double upper() const noexcept { return upper_; }
    double period() const noexcept { return upper_ - lower_; }
    const std::vector<double> &extended_knots() const noexcept
    {
        return extended_knots_;
    }

    PointEvaluation evaluate_N(double parameter) const;
    PointDerivativeEvaluation evaluate_N_der1(double parameter) const;

    // One representative Greville point per periodic coefficient.  Lifted
    // points are strictly increasing but may start left of lower(); wrapped
    // points are their representatives in [lower(),upper()).
    std::vector<double> lifted_greville_points() const;
    std::vector<double> wrapped_greville_points() const;

private:
    int degree_ = 0;
    int elements_ = 0;
    double lower_ = 0.0;
    double upper_ = 0.0;
    std::vector<double> extended_knots_;
    BSplineBasis1D extended_basis_;

    double wrap_parameter(double parameter) const;
};

} // namespace lor

#endif
