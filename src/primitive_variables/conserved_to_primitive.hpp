/*!
 * \file conserved_to_primitive.hpp
 *
 * \brief The conversion of the conserved variables of a node (tau, Z and the field phi) to the primitive ones
 * (T, v, and the pressure p), on the CPU and the GPU: primitive_variables::from_conserved (Csolver.pyx).
 *
 * The plasma's conserved densities are tau = w gamma^2 - p and Z = w gamma^2 v, with p(phi, T), w(phi, T) of the
 * equation of state and gamma^2 = 1 / (1 - v^2). Since tau + p = w gamma^2 and v = Z / (tau + p), the
 * temperature is the root of
 *
 *     f(T) = tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2)) / 2,
 *
 * found by Halley's method (Newton's step with Halley's correction where it stays small, as
 * scipy.optimize.newton), then p = p(phi, T) and v = Z / (tau + p).
 *
 * Errors: Csolver.pyx dropped them to release the GIL (a vanishing derivative raised RuntimeError there, as no
 * convergence does in scipy); from_conserved returns them as a Status, which the device can return too. The
 * CPU conversion of all nodes throws them (primitive_variables.hpp).
 */
#ifndef PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_
#define PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_

#include <math.h>

#include "thermodynamics/equation_of_state.hpp"

namespace primitive_variables
{

/*! The primitive variables of a node: T and v, and the pressure there */
struct PrimitiveVariables
{
    double T;  /*!< the temperature (GeV) */
    double p;  /*!< the pressure p(phi, T) */
    double v;  /*!< the velocity of the plasma */
};

/*! How a conversion ended */
enum class Status
{
    converged,             /*!< the root, with T > 0 and |v| < 1 */
    vanishing_derivative,  /*!< f'(T) = 0 on the way */
    no_convergence,        /*!< no root to the tolerance in kMaxIterations iterations */
    unphysical             /*!< a root with T <= 0 or |v| >= 1, or values that are not finite */
};

/*! The most iterations of a conversion */
constexpr int kMaxIterations = 100;
/*! The iteration stops when the step |dT| <= kAbsoluteTolerance + kRelativeTolerance |T| */
constexpr double kAbsoluteTolerance = 1.11e-16;
/*! The iteration stops when the step |dT| <= kAbsoluteTolerance + kRelativeTolerance |T| */
constexpr double kRelativeTolerance = 1.48e-8;

/*!
 * \brief Why a conversion failed, for messages.
 * \param status how the conversion ended
 * \return a description
 */
CUDA_HOST_DEVICE inline const char* reason(Status status)
{
    switch(status)
    {
        case Status::converged:
        {
            return ("converged");
        }
        case Status::vanishing_derivative:
        {
            return ("the derivative of the equation for T vanished");
        }
        case Status::no_convergence:
        {
            return ("no convergence in 100 iterations");
        }
        default:
        {
            return ("no physical solution (T <= 0, |v| >= 1 or not finite)");
        }
    }
}

/*!
 * \brief The primitive variables of a node from its conserved ones.
 * \tparam Potential the class of the potential, with VT(phi, T) and T_derivatives(phi, T) (CPU or GPU, as for
 * thermodynamics::energy_density)
 * \param V the potential
 * \param tau the energy density tau = w gamma^2 - p
 * \param Z the momentum density Z = w gamma^2 v
 * \param phi the field (GeV)
 * \param x on entry: the temperature to start from (x.T); on success the primitive variables, else unchanged
 * \return Status::converged, or why the conversion failed
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE Status from_conserved(const Potential& V, double tau, double Z, double phi, PrimitiveVariables& x)
{
    double T = x.T, T0 = x.T;
    bool converged = false;
    for(int iteration = 0; iteration < kMaxIterations; ++iteration)
    {
        /* p, w and their derivatives at T0 from one evaluation of V_T and its temperature derivatives */
        const potential::TemperatureDerivatives VT = V.T_derivatives(phi, T0);
        const double p = thermodynamics::pressure(VT), w = thermodynamics::enthalpy_density(VT, T0);
        const double dp = thermodynamics::dpdT(VT), d2p = thermodynamics::d2pdT2(VT);
        const double dw = thermodynamics::dwdT(VT, T0), d2w = thermodynamics::d2wdT2(VT, T0);
        const double root = sqrt(w * w + 4 * Z * Z);

        const double f = tau + p - 0.5 * (w + root);
        if(f == 0.)
        {
            converged = true;
            break;
        }
        const double f1 = dp - 0.5 * (dw + (w * dw) / root);
        if(f1 == 0)
        {
            return (Status::vanishing_derivative);
        }
        /*
         * f'' as in Csolver.pyx, whose last term has an extra dw (w dw) / root: it only changes Halley's
         * correction, not the root
         */
        const double f2 = d2p - 0.5 * (d2w + ((w * d2w + dw * dw) * root - (dw + (w * dw)) * (w * dw) / root) /
                                                 (w * w + 4 * Z * Z));
        double step = f / f1;
        /* Halley's correction, only while it is small: otherwise it may send T the other way */
        const double halley = step * f2 / f1 / 2;
        if(fabs(halley) < 1.)
        {
            step /= 1.0 - halley;
        }
        T = T0 - step;
        if(fabs(T - T0) <= kAbsoluteTolerance + kRelativeTolerance * fabs(T))
        {
            converged = true;
            break;
        }
        T0 = T;
    }
    if(!converged)
    {
        return (Status::no_convergence);
    }
    const double p = thermodynamics::pressure(V, phi, T);
    const double v = Z / (tau + p);
    /* also false for values that are not finite */
    if(!(T > 0 && fabs(v) < 1))
    {
        return (Status::unphysical);
    }
    x = PrimitiveVariables{T, p, v};
    return (Status::converged);
}

}  /* namespace primitive_variables */

#endif /* PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_ */
