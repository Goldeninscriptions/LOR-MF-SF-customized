#ifndef LOR_ASSEMBLY_PERIODIC_GREVILLE_MASS_PRECONDITIONER_HPP
#define LOR_ASSEMBLY_PERIODIC_GREVILLE_MASS_PRECONDITIONER_HPP

#include "Assembly/BandedMassCholesky1D.hpp"

#include <vector>

namespace lor
{

// One-dimensional factors for the maximum-continuity periodic scalar mass
// approximation
//
//   M_periodic ~= P_periodic = T^T M_g T.
//
// Every matrix has elements-by-elements shape.  The corner couplings are
// retained, so these are cyclic sparse matrices rather than ordinary bands.
// The factors are directly usable by sparse_kronecker_product when periodic
// tensor-product directions are introduced.
struct PeriodicGrevilleMassPreconditioner1D
{
    int degree = 0;
    int elements = 0;
    double lower = 0.0;
    double upper = 0.0;
    std::vector<double> extended_knots;
    std::vector<double> lifted_greville_points;
    std::vector<double> greville_points;
    SparseMatrix1D spline_mass;
    SparseMatrix1D greville_mass;
    SparseMatrix1D collocation;
    SparseMatrix1D transformed_mass;
};

// Directly integrate the logical periodic basis on every physical knot span.
// This returns the E-by-E matrix M_ij = integral Phi_i Phi_j without first
// materializing the (E+p)-by-(E+p) extended-basis mass matrix.
SparseMatrix1D assemble_periodic_bspline_mass_1d(
    int degree, const std::vector<double> &extended_knots);

PeriodicGrevilleMassPreconditioner1D
build_periodic_greville_mass_preconditioner_1d(
    int degree, const std::vector<double> &extended_knots);

} // namespace lor

#endif
