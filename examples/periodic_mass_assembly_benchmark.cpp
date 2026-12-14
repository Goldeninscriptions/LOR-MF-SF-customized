#include "Assembly/GrevilleMassPreconditioner.hpp"
#include "Assembly/PeriodicGrevilleMassPreconditioner.hpp"
#include "Element/PeriodicBSplineBasis1D.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

using Clock = std::chrono::steady_clock;

volatile double timing_sink = 0.0;

int positive_integer(const char *text, const std::string &name)
{
    char *end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 || value > 1000000)
        throw std::invalid_argument(name + " must be a positive integer");
    return static_cast<int>(value);
}

lor::SparseMatrix1D assemble_tensor_mass(const int degree,
    const std::vector<double> &extended_knots, const int dimension)
{
    std::vector<lor::SparseMatrix1D> factors;
    factors.reserve(dimension);
    for (int direction = 0; direction < dimension; ++direction)
        factors.push_back(lor::assemble_periodic_bspline_mass_1d(
            degree, extended_knots));

    lor::SparseMatrix1D result = std::move(factors.front());
    for (int direction = 1; direction < dimension; ++direction)
        result = lor::sparse_kronecker_product(
            factors[direction], result);
    return result;
}

double median(std::vector<double> samples)
{
    std::sort(samples.begin(), samples.end());
    const std::size_t middle = samples.size() / 2;
    return samples.size() % 2 == 0 ?
        0.5 * (samples[middle - 1] + samples[middle]) : samples[middle];
}

double timed_assembly(const int degree,
    const std::vector<double> &extended_knots, const int dimension)
{
    const auto start = Clock::now();
    const auto matrix = assemble_tensor_mass(
        degree, extended_knots, dimension);
    const auto stop = Clock::now();
    timing_sink += static_cast<double>(matrix.nonzeros());
    if (!matrix.rows.empty() && !matrix.rows.front().empty())
        timing_sink += matrix.rows.front().front().second;
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

void run_case(const int degree, const int elements, const int dimension,
    const int repetitions)
{
    const auto knots =
        lor::periodic_uniform_knots_1d(degree, elements);

    constexpr int warmups = 3;
    for (int warmup = 0; warmup < warmups; ++warmup)
        timed_assembly(degree, knots, dimension);

    std::vector<double> samples;
    samples.reserve(repetitions);
    for (int repetition = 0; repetition < repetitions; ++repetition)
        samples.push_back(timed_assembly(degree, knots, dimension));

    const auto matrix = assemble_tensor_mass(degree, knots, dimension);
    const double assembly_ms = median(samples);

    std::cout << dimension << '\t' << degree << '\t' << elements << '\t'
              << matrix.size() << '\t' << matrix.nonzeros()
              << '\t' << repetitions << '\t'
              << std::fixed << std::setprecision(6)
              << assembly_ms << '\n';
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const int degree = argc > 1 ? positive_integer(argv[1], "degree") : 3;
        const int elements =
            argc > 2 ? positive_integer(argv[2], "elements") : 8;
        if (argc > 3)
            throw std::invalid_argument(
                "usage: periodic_mass_assembly_benchmark [degree elements]");
        if (elements <= degree)
            throw std::invalid_argument("elements must be greater than degree");

        std::cout << "dimension\tdegree\telements\tdofs\tnnz\trepetitions"
                  << "\tassembly_ms\n";
        run_case(degree, elements, 1, 200);
        run_case(degree, elements, 2, 50);
        run_case(degree, elements, 3, 20);
    }
    catch (const std::exception &error)
    {
        std::cerr << "periodic_mass_assembly_benchmark: "
                  << error.what() << '\n';
        return 1;
    }
    return timing_sink < 0.0 ? 1 : 0;
}
