#include "Element/PeriodicBSplineBasis1D.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace lor
{
namespace
{

int periodic_elements(
    const int degree, const std::vector<double> &knots)
{
    if (degree <= 0)
        throw std::invalid_argument(
            "Periodic B-spline degree must be positive");
    const int elements = static_cast<int>(knots.size()) - 2 * degree - 1;
    if (elements <= degree)
        throw std::invalid_argument(
            "Periodic B-spline construction requires elements > degree");
    if (!std::is_sorted(knots.begin(), knots.end()))
        throw std::invalid_argument(
            "Periodic extended knot vector must be nondecreasing");
    return elements;
}

void validate_periodic_extension(const int degree,
    const int elements, const std::vector<double> &knots)
{
    const double lower = knots[degree];
    const double upper = knots[degree + elements];
    const double period = upper - lower;
    if (!(period > 0.0) || !std::isfinite(period))
        throw std::invalid_argument(
            "Periodic B-spline interval must have positive finite length");
    const double tolerance = 1.0e-12 * std::max(1.0, std::abs(period));
    for (int index = 0; index + elements < static_cast<int>(knots.size());
         ++index)
        if (std::abs((knots[index + elements] - knots[index]) - period) >
            tolerance)
            throw std::invalid_argument(
                "Extended knots do not repeat after one period");
    for (int span = degree; span < degree + elements; ++span)
        if (!(knots[span + 1] > knots[span]))
            throw std::invalid_argument(
                "Initial periodic basis supports only simple positive spans");
}

template <typename ValueGetter>
void fold_evaluation(const int elements, const int first_basis,
    const int local_size, ValueGetter value,
    std::vector<int> *indices, std::vector<double> *values)
{
    std::map<int, double> accumulated;
    for (int local = 0; local < local_size; ++local)
        accumulated[(first_basis + local) % elements] += value(local);
    indices->reserve(accumulated.size());
    values->reserve(accumulated.size());
    for (const auto &entry : accumulated)
    {
        indices->push_back(entry.first);
        values->push_back(entry.second);
    }
}

} // namespace

std::vector<double> periodic_extended_knots_1d(const int degree,
    const std::vector<double> &physical_breakpoints)
{
    if (degree <= 0)
        throw std::invalid_argument(
            "Periodic knot extension requires positive degree");
    const int elements =
        static_cast<int>(physical_breakpoints.size()) - 1;
    if (elements <= degree)
        throw std::invalid_argument(
            "Periodic knot extension requires elements > degree");
    for (const double knot : physical_breakpoints)
        if (!std::isfinite(knot))
            throw std::invalid_argument(
                "Periodic physical knots must be finite");
    for (int index = 0; index < elements; ++index)
        if (!(physical_breakpoints[index + 1] >
              physical_breakpoints[index]))
            throw std::invalid_argument(
                "Periodic physical knots must be strictly increasing");

    const double period =
        physical_breakpoints.back() - physical_breakpoints.front();
    std::vector<double> knots;
    knots.reserve(static_cast<std::size_t>(elements + 2 * degree + 1));
    for (int index = elements - degree; index < elements; ++index)
        knots.push_back(physical_breakpoints[index] - period);
    knots.insert(knots.end(), physical_breakpoints.begin(),
        physical_breakpoints.end());
    for (int index = 1; index <= degree; ++index)
        knots.push_back(physical_breakpoints[index] + period);
    return knots;
}

std::vector<double> periodic_uniform_knots_1d(const int degree,
    const int elements, const double lower, const double upper)
{
    if (degree <= 0 || elements <= degree)
        throw std::invalid_argument(
            "Periodic uniform knots require degree > 0 and elements > degree");
    if (!(upper > lower) || !std::isfinite(lower) || !std::isfinite(upper))
        throw std::invalid_argument(
            "Periodic uniform knot interval must be finite and increasing");
    const double h = (upper - lower) / elements;
    std::vector<double> physical_breakpoints(elements + 1, 0.0);
    for (int index = 0; index <= elements; ++index)
        physical_breakpoints[index] = lower + index * h;
    return periodic_extended_knots_1d(degree, physical_breakpoints);
}

PeriodicBSplineBasis1D::PeriodicBSplineBasis1D(const int degree,
    const std::vector<double> &extended_knots)
    : degree_(degree),
      elements_(periodic_elements(degree, extended_knots)),
      lower_(extended_knots[degree]),
      upper_(extended_knots[degree + elements_]),
      extended_knots_(extended_knots),
      extended_basis_(degree, extended_knots)
{
    validate_periodic_extension(degree_, elements_, extended_knots_);
}

double PeriodicBSplineBasis1D::wrap_parameter(
    const double parameter) const
{
    if (!std::isfinite(parameter))
        throw std::invalid_argument(
            "Periodic B-spline parameter must be finite");
    const double length = period();
    double wrapped = lower_ + std::fmod(parameter - lower_, length);
    if (wrapped < lower_)
        wrapped += length;
    if (!(wrapped < upper_))
        wrapped = lower_;
    return wrapped;
}

PeriodicBSplineBasis1D::PointEvaluation
PeriodicBSplineBasis1D::evaluate_N(const double parameter) const
{
    const auto raw = extended_basis_.evaluate_N(wrap_parameter(parameter));
    PointEvaluation result;
    fold_evaluation(elements_, raw.first_basis,
        static_cast<int>(raw.N.size()),
        [&raw](const int local) { return raw.N[local]; },
        &result.basis_indices, &result.N);
    return result;
}

PeriodicBSplineBasis1D::PointDerivativeEvaluation
PeriodicBSplineBasis1D::evaluate_N_der1(const double parameter) const
{
    const auto raw =
        extended_basis_.evaluate_N_der1(wrap_parameter(parameter));
    PointDerivativeEvaluation result;
    fold_evaluation(elements_, raw.first_basis,
        static_cast<int>(raw.N.size()),
        [&raw](const int local) { return raw.N[local]; },
        &result.basis_indices, &result.N);
    std::vector<int> derivative_indices;
    fold_evaluation(elements_, raw.first_basis,
        static_cast<int>(raw.dN.size()),
        [&raw](const int local) { return raw.dN[local]; },
        &derivative_indices, &result.dN);
    if (derivative_indices != result.basis_indices)
        throw std::runtime_error(
            "Periodic value and derivative index folding disagree");
    return result;
}

std::vector<double> PeriodicBSplineBasis1D::lifted_greville_points() const
{
    std::vector<double> points(elements_, 0.0);
    for (int basis = 0; basis < elements_; ++basis)
        for (int offset = 1; offset <= degree_; ++offset)
            points[basis] += extended_knots_[basis + offset] / degree_;
    for (int index = 0; index + 1 < elements_; ++index)
        if (!(points[index + 1] > points[index]))
            throw std::runtime_error(
                "Periodic Greville points are not strictly increasing");
    return points;
}

std::vector<double> PeriodicBSplineBasis1D::wrapped_greville_points() const
{
    std::vector<double> points = lifted_greville_points();
    for (double &point : points)
        point = wrap_parameter(point);
    return points;
}

} // namespace lor
