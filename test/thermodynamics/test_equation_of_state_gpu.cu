/*!
 * \file test_equation_of_state_gpu.cu
 *
 * \brief thermodynamics::equation_of_state and sound_speed_squared on the GPU against the CPU at points of the
 * conformal potential: the same values (only +, -, * and one division, correctly rounded on both with
 * --fmad=false).
 */
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace
{

using thermodynamics::EquationOfState;

/*!
 * \brief The equation of state and the speed of sound squared at the points.
 * \param d V_T and its temperature derivatives at the points
 * \param T the temperatures (GeV)
 * \param n the number of points
 * \param eos the equations of state
 * \param cs2 the speeds of sound squared
 */
__global__ void evaluate(const potential::TemperatureDerivatives* d, const double* T, int n, EquationOfState* eos,
                         double* cs2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        eos[i] = thermodynamics::equation_of_state(d[i], T[i]);
        cs2[i] = thermodynamics::sound_speed_squared(eos[i]);
    }
}

}  /* namespace */

int main()
{
    const potential::cpu::ConformalPotential V(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    std::vector<potential::TemperatureDerivatives> d;
    std::vector<double> T;
    for(const double t : {100., 500., 1140., 2000.})
    {
        for(const double phi : {0., 100., 1000., 3000., 10000.})
        {
            d.push_back(V.T_derivatives(phi, t));
            T.push_back(t);
        }
    }
    const int n = static_cast<int>(T.size());

    potential::TemperatureDerivatives* d_device = nullptr;
    double *T_device = nullptr, *cs2_device = nullptr;
    EquationOfState* eos_device = nullptr;
    cudaMalloc(&d_device, n * sizeof(potential::TemperatureDerivatives));
    cudaMalloc(&T_device, n * sizeof(double));
    cudaMalloc(&cs2_device, n * sizeof(double));
    cudaMalloc(&eos_device, n * sizeof(EquationOfState));
    cudaMemcpy(d_device, d.data(), n * sizeof(potential::TemperatureDerivatives), cudaMemcpyHostToDevice);
    cudaMemcpy(T_device, T.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    evaluate<<<(n + 63) / 64, 64>>>(d_device, T_device, n, eos_device, cs2_device);
    if(!check::that("the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return (check::result());
    }
    std::vector<EquationOfState> eos(n);
    std::vector<double> cs2(n);
    cudaMemcpy(eos.data(), eos_device, n * sizeof(EquationOfState), cudaMemcpyDeviceToHost);
    cudaMemcpy(cs2.data(), cs2_device, n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(d_device);
    cudaFree(T_device);
    cudaFree(cs2_device);
    cudaFree(eos_device);

    double EquationOfState::*const fields[9] = {&EquationOfState::p,      &EquationOfState::eps,
                                                &EquationOfState::w,      &EquationOfState::dpdT,
                                                &EquationOfState::d2pdT2, &EquationOfState::depsdT,
                                                &EquationOfState::d2epsdT2, &EquationOfState::dwdT,
                                                &EquationOfState::d2wdT2};
    const char* names[9] = {"p", "eps", "w", "dp/dT", "d2p/dT2", "deps/dT", "d2eps/dT2", "dw/dT", "d2w/dT2"};
    for(int i = 0; i < n; ++i)
    {
        const EquationOfState host = thermodynamics::equation_of_state(d[i], T[i]);
        const std::string at = " on the GPU (T = " + std::to_string(T[i]) + ", point " + std::to_string(i) + ")";
        for(int k = 0; k < 9; ++k)
        {
            check::close(names[k] + at, eos[i].*fields[k], host.*fields[k], 0.);
        }
        check::close("c_s^2" + at, cs2[i], thermodynamics::sound_speed_squared(host), 0.);
    }
    return (check::result());
}
