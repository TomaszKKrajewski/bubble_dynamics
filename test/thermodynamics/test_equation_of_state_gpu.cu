/*!
 * \file test_equation_of_state_gpu.cu
 *
 * \brief The equation of state (thermodynamics/equation_of_state.hpp) on the GPU against the CPU: with pure
 * radiation (radiation.hpp) the same values; with the view of the conformal potential
 * (potential::gpu::ConformalPotential) those of the CPU potential up to the last bits of CUDA's log, exp and asinh
 * (1e-12 of the scale of p and eps).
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

/*! The number of quantities of the equation of state the test compares */
constexpr int kQuantities = 10;

/*! Their names, by the order of their temperature derivative, and the speed of sound squared last */
const char* const kNames[kQuantities] = {"p",     "eps",     "w",         "dp/dT",   "deps/dT",
                                         "dw/dT", "d2p/dT2", "d2eps/dT2", "d2w/dT2", "c_s^2"};

/*!
 * \brief The quantities of the equation of state of a potential at a point, in the order of kNames.
 * \tparam Potential the class of the potential
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \param q the kQuantities quantities
 */
template<class Potential>
CUDA_HOST_DEVICE void quantities(const Potential& V, double phi, double T, double* q)
{
    q[0] = thermodynamics::pressure(V, phi, T);
    q[1] = thermodynamics::energy_density(V, phi, T);
    q[2] = thermodynamics::enthalpy_density(V, phi, T);
    q[3] = thermodynamics::dpdT(V, phi, T);
    q[4] = thermodynamics::depsdT(V, phi, T);
    q[5] = thermodynamics::dwdT(V, phi, T);
    q[6] = thermodynamics::d2pdT2(V, phi, T);
    q[7] = thermodynamics::d2epsdT2(V, phi, T);
    q[8] = thermodynamics::d2wdT2(V, phi, T);
    q[9] = thermodynamics::sound_speed_squared(V, phi, T);
}

/*!
 * \brief The quantities of the equation of state of a potential at the points.
 * \tparam Potential the class of the potential on the device
 * \param V the potential
 * \param phi the fields (GeV)
 * \param T the temperatures (GeV)
 * \param n the number of points
 * \param q the kQuantities quantities of each point
 */
template<class Potential>
__global__ void evaluate(Potential V, const double* phi, const double* T, int n, double* q)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        quantities(V, phi[i], T[i], q + kQuantities * i);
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
 * second derivatives; relative for c_s^2; 0: the same values)
 */
template<class DevicePotential, class HostPotential>
void check_gpu(const std::string& name, const DevicePotential& device, const HostPotential& host,
               const std::vector<double>& phi, const std::vector<double>& T, double tolerance)
{
    const int n = static_cast<int>(T.size());
    double *phi_device = nullptr, *T_device = nullptr, *q_device = nullptr;
    cudaMalloc(&phi_device, n * sizeof(double));
    cudaMalloc(&T_device, n * sizeof(double));
    cudaMalloc(&q_device, kQuantities * n * sizeof(double));
    cudaMemcpy(phi_device, phi.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(T_device, T.data(), n * sizeof(double), cudaMemcpyHostToDevice);
    evaluate<<<(n + 63) / 64, 64>>>(device, phi_device, T_device, n, q_device);
    if(!check::that(name + ": the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return;
    }
    std::vector<double> q(kQuantities * n);
    cudaMemcpy(q.data(), q_device, kQuantities * n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(phi_device);
    cudaFree(T_device);
    cudaFree(q_device);

    for(int i = 0; i < n; ++i)
    {
        double expected[kQuantities];
        quantities(host, phi[i], T[i], expected);
        const std::string at = " on the GPU (" + name + ")" + check::at(phi[i], T[i]);
        double scale = std::fabs(expected[0]) + std::fabs(expected[1]);
        for(int k = 0; k < kQuantities - 1; ++k)
        {
            if(k == 3 || k == 6)
            {
                scale /= T[i];
            }
            check::close(kNames[k] + at, q[kQuantities * i + k], expected[k], tolerance, scale);
        }
        check::close(kNames[kQuantities - 1] + at, q[kQuantities * i + kQuantities - 1], expected[kQuantities - 1],
                     tolerance);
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
