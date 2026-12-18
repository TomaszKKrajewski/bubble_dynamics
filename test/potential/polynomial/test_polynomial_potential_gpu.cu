/*!
 * \file test_polynomial_potential_gpu.cu
 *
 * \brief potential::gpu::PolynomialPotential against potential::cpu::PolynomialPotential: the same values (only
 * +, -, * and /, compiled with --fmad=false).
 */
#include <vector>

#include "potential/polynomial/polynomial_potential.cuh"
#include "potential/potential_gpu.cuh"

int main()
{
    const potential::cpu::PolynomialPotential cpu(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                  0.007716049382716049, 34.25);
    const potential::gpu::PolynomialPotential gpu(cpu);
    std::vector<check::Point> points;
    for(const double phi : {0., 10., 50., 100., 150.})
    {
        for(const double T : {0., 50., 80., 100.})
        {
            points.push_back({phi, T});
        }
    }
    check::check_view("polynomial", cpu, gpu.view(), points, 0.);
    return (check::result());
}
