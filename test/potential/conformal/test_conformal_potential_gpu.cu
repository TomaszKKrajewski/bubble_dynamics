/*!
 * \file test_conformal_potential_gpu.cu
 *
 * \brief potential::gpu::ConformalPotential against potential::cpu::ConformalPotential, with both EoS: the same
 * values up to the last bits of CUDA's log, exp and asinh (relative 1e-12).
 */
#include <vector>

#include "potential/conformal/conformal_potential.cuh"
#include "potential/potential_gpu.cuh"

int main()
{
    std::vector<check::Point> points;
    for(const double phi : {0., 1e-60, 100., 1000., 3000., 10000.})
    {
        for(const double T : {100., 500., 1140., 2000.})
        {
            points.push_back({phi, T});
        }
    }
    for(const bool consistent_eos : {false, true})
    {
        const potential::cpu::ConformalPotential cpu(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR,
                                                     consistent_eos);
        const potential::gpu::ConformalPotential gpu(cpu);
        check::check_view(consistent_eos ? "conformal (consistent EoS)" : "conformal (EoS of Cpotential.pyx)", cpu,
                          gpu.view(), points, 1e-12);
    }
    return (check::result());
}
