/*!
 * \file potential.cpp
 *
 * \brief potential::make_potential (potential.hpp).
 */
#include "potential/potential.hpp"

#include <stdexcept>

#include "config.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "potential/polynomial/polynomial_potential.hpp"

namespace potential
{

std::unique_ptr<cpu::Potential> make_potential(const Config& cfg)
{
    const std::string model = cfg.text("model");
    if(model == "conformal_BL")
    {
        /* the T derivatives are those of V_T: older configurations may say so with consistent_eos = 1 */
        if(cfg.integer("consistent_eos", 1) != 1)
        {
            throw std::runtime_error("consistent_eos: the T derivatives of Cpotential.pyx (0) are no longer available");
        }
        /* numbers of degrees of freedom are integers, as in Cpotential.pyx */
        return (std::make_unique<cpu::ConformalPotential>(
            cfg.number("gBL"), static_cast<double>(cfg.integer("nZp")), cfg.number("MBL"),
            static_cast<double>(cfg.integer("numBosonDof")), static_cast<double>(cfg.integer("numFermionDof")),
            /* the tables of thermal_functions, unless thermal_tables names another folder */
            cfg.has("thermal_tables") ? cfg.path("thermal_tables") : std::string(THERMAL_FUNCTIONS_DATA_DIR)));
    }
    if(model == "polynomial")
    {
        return (std::make_unique<cpu::PolynomialPotential>(cfg.number("gamma"), cfg.number("T0"), cfg.number("delta"),
                                                           cfg.number("lambda"), cfg.number("gstar")));
    }
    throw std::runtime_error("unknown model '" + model + "' (conformal_BL or polynomial)");
}

}  /* namespace potential */
