/*!
 * \file test_equation_of_state_gpu.cu
 *
 * \brief thermodynamics::EquationOfState on the GPU against the CPU: with pure radiation (radiation.hpp) the
 * same values; with the view of the conformal potential (potential::gpu::ConformalPotential) those of the CPU
 * potential up to the last bits of CUDA's log, exp and asinh (1e-12 of the scale of p and eps).
 */
#include <cmath>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "potential/conformal/conformal_potential.cuh"
#include "radiation.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace
{

using thermodynamics::EquationOfState;
using thermodynamics::Quantities;

/*!
 * \brief The quantities and the speed of sound squared of the equation of state of a potential at the points.
 * \tparam Potential the class of the potential on the device
 * \param potential the potential
 * \param phi the fields (GeV)
 * \param T the temperatures (GeV)
 * \param n the number of points
 * \param q the quantities
 * \param cs2 the speeds of sound squared
 */
template<class Potential>
__global__ void evaluate(Potential potential, const double* phi, const double* T, int n, Quantities* q, double* cs2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        const EquationOfState<Potential> eos(potential);
        q[i] = eos(phi[i], T[i]);
        cs2[i] = eos.sound_speed_squared(phi[i], T[i]);
    }
}

/*!
 * \brief Checks the equation of state of a potential on the GPU against that of a potential on the CPU.
 * \tparam DevicePotential the class of the potential on the device
 * \tparam HostPotential the class of the potential on the host
 * \param name the potential, for the messages
 * \param device the potential on the device
 * \param host the potential on the host
 * \param phi the fields (GeV)
 * \param T the temperatures (GeV)
 * \param tolerance the tolerance relative to the scale of p and eps (of p and eps over T, T^2 for the first and
 * second derivatives; 0: the same values)
 */
template<class DevicePotential, class HostPotential>
void check_gpu(const std::string& name, const DevicePotential& device, const HostPotential& host,
               const std::vector<double>& phi, const std::vector<double>& T, double tolerance)
{
    const int n = static_cast<int>(T.size());
    double *phi_device = nullptr, *T_device = nullptr, *cs2_device = nullptr;
    Quantities* q_device = nullptr;
    cudaMalloc(&phi_device, n * sizeof(double));
    cudaMalloc(&T_device, n * sizeof(double));
    cudaMalloc(&cs2_device, n * sizeof(double));
    cudaMalloc(&q_device, n * sizeof(Quantities));
    cudaMemcpy(phi_device, phi.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(T_device, T.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    evaluate<<<(n + 63) / 64, 64>>>(device, phi_device, T_device, n, q_device, cs2_device);
    if(!check::that(name + ": the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return;
    }
    std::vector<Quantities> q(n);
    std::vector<double> cs2(n);
    cudaMemcpy(q.data(), q_device, n * sizeof(Quantities), cudaMemcpyDeviceToHost);
    cudaMemcpy(cs2.data(), cs2_device, n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(phi_device);
    cudaFree(T_device);
    cudaFree(cs2_device);
    cudaFree(q_device);

    /* the quantities, by the order of their temperature derivative */
    double Quantities::*const quantities[9] = {&Quantities::p,      &Quantities::eps,    &Quantities::w,
                                               &Quantities::dpdT,   &Quantities::depsdT, &Quantities::dwdT,
                                               &Quantities::d2pdT2, &Quantities::d2epsdT2, &Quantities::d2wdT2};
    const char* names[9] = {"p", "eps", "w", "dp/dT", "deps/dT", "dw/dT", "d2p/dT2", "d2eps/dT2", "d2w/dT2"};
    const EquationOfState<HostPotential> eos(host);
    for(int i = 0; i < n; ++i)
    {
        const Quantities expected = eos(phi[i], T[i]);
        const std::string at = " on the GPU (" + name + ")" + check::at(phi[i], T[i]);
        double scale = std::fabs(expected.p) + std::fabs(expected.eps);
        for(int k = 0; k < 9; ++k)
        {
            if(k == 3 || k == 6)
            {
                scale /= T[i];
            }
            check::close(names[k] + at, q[i].*quantities[k], expected.*quantities[k], tolerance, scale);
        }
        check::close("c_s^2" + at, cs2[i], eos.sound_speed_squared(phi[i], T[i]), tolerance);
    }
}

}  /* namespace */

int main()
{
    std::vector<double> phi, T;
    for(const double t : {100., 500., 1140., 2000.})
    {
        for(const double f : {0., 100., 1000., 3000., 10000.})
        {
            phi.push_back(f);
            T.push_back(t);
        }
    }

    /* pure radiation: only +, - and *, and one division for c_s^2, correctly rounded on both */
    const double kPi = 3.14159265358979323846;
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    check_gpu("radiation", radiation, radiation, phi, T, 0.);

    /* the conformal model at its production point: the view of the GPU potential against the CPU potential */
    const potential::cpu::ConformalPotential cpu(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    const potential::gpu::ConformalPotential gpu(cpu);
    check_gpu("conformal", gpu.view(), cpu, phi, T, 1e-12);
    return (check::result());
}
