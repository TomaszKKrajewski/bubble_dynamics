/*!
 * \file potential_gpu.cuh
 *
 * \brief The check of a potential's view on the GPU against the potential on the CPU: VT, dVTdphi,
 * T_derivatives and V_vacuum of the view against V, dV_dphi, T_derivatives and V_vacuum of the CPU potential.
 */
#ifndef BUBBLE_DYNAMICS_TEST_POTENTIAL_POTENTIAL_GPU_CUH_
#define BUBBLE_DYNAMICS_TEST_POTENTIAL_POTENTIAL_GPU_CUH_

#include <cstdio>
#include <string>
#include <vector>

#include "check.hpp"
#include "potential/potential.hpp"

namespace check
{

/*! A point of the field and the temperature */
struct Point
{
    double phi;  /*!< the field (GeV) */
    double T;    /*!< the temperature (GeV) */
};

/*!
 * \brief The view's functions at the points, seven values each: VT, dVTdphi, the four T derivatives, V_vacuum.
 * \param view the view of the potential
 * \param points the points
 * \param n the number of points
 * \param out 7 n values
 */
template<class View>
__global__ void evaluate_potential(View view, const Point* points, int n, double* out)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        const double phi = points[i].phi, T = points[i].T;
        out[7 * i] = view.VT(phi, T);
        out[7 * i + 1] = view.dVTdphi(phi, T);
        view.T_derivatives(phi, T, out + 7 * i + 2);
        out[7 * i + 6] = view.V_vacuum(phi);
    }
}

/*!
 * \brief Checks the view of a potential on the GPU against the potential on the CPU.
 * \param name the potential, for the messages
 * \param cpu the potential on the CPU
 * \param view the view of its GPU copy
 * \param points the points
 * \param tolerance the relative tolerance (0: the same values)
 */
template<class View>
void check_view(const std::string& name, const potential::cpu::Potential& cpu, const View& view,
                const std::vector<Point>& points, double tolerance)
{
    const int n = static_cast<int>(points.size());
    Point* points_device = nullptr;
    double* out_device = nullptr;
    cudaMalloc(&points_device, n * sizeof(Point));
    cudaMalloc(&out_device, 7 * n * sizeof(double));
    cudaMemcpy(points_device, points.data(), n * sizeof(Point), cudaMemcpyHostToDevice);
    evaluate_potential<<<(n + 63) / 64, 64>>>(view, points_device, n, out_device);
    std::vector<double> out(7 * n);
    if(!that(name + ": the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return;
    }
    cudaMemcpy(out.data(), out_device, out.size() * sizeof(double), cudaMemcpyDeviceToHost);
    cudaFree(points_device);
    cudaFree(out_device);

    const char* names[7] = {"V", "dV/dphi", "T_derivatives V", "dV/dT", "d2V/dT2", "d3V/dT3", "V_vacuum"};
    for(int i = 0; i < n; ++i)
    {
        const double phi = points[i].phi, T = points[i].T;
        const potential::TemperatureDerivatives d = cpu.T_derivatives(phi, T);
        const double expected[7] = {cpu.V(phi, T), cpu.dV_dphi(phi, T), d.V, d.dV_dT, d.d2V_dT2, d.d3V_dT3,
                                    cpu.V_vacuum(phi)};
        for(int k = 0; k < 7; ++k)
        {
            close(name + " " + names[k] + " on the GPU" + at(phi, T), out[7 * i + k], expected[k], tolerance);
        }
    }
}

}  /* namespace check */

#endif /* BUBBLE_DYNAMICS_TEST_POTENTIAL_POTENTIAL_GPU_CUH_ */
