#include "gpu_model.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "npy.hpp"

namespace ffcuda {

namespace {

// potential.cpp
const double kPi = 3.14159265358979323846;
const double kPi2 = std::pow(kPi, 2);
const double kPi4 = std::pow(kPi, 4);

// thermal_functions.cpp: constants of the high-temperature expansion
const double kEulerGamma = 0.5772156649015329;
const double kAb = 16 * std::pow(kPi, 2) * std::exp(1.5 - 2 * kEulerGamma);
const double kLogAb = std::log(kAb);
const double kC0 = -std::pow(kPi, 4) / 45.;
const double kC1 = std::pow(kPi, 2) / 12.;
const double kC2 = -kPi / 6.;
const double kC3 = -1. / 32.;

}  // namespace

ModelParams make_model_params(const ff::Config& cfg) {
    ModelParams m;
    const std::string model = cfg.get_string("model");
    if (model == "polynomial") {
        // PolynomialPotential(gamma, T0, delta, lambda, gstar)
        m.kind = ModelParams::kPolynomial;
        const double T0 = cfg.get_double("T0");
        m.g = cfg.get_double("gamma");
        m.T0sq = T0 * T0;
        m.dl = cfg.get_double("delta");
        m.lam = cfg.get_double("lambda");
        m.a_rad = kPi * kPi / 90. * cfg.get_double("gstar");
        return m;
    }
    if (model != "conformal_BL") throw std::runtime_error("unknown model '" + model + "'");

    // make_potential and ConformalBLPotential(gBL, nZp, MBL, num_boson_dof, num_fermion_dof, table)
    m.kind = ModelParams::kConformal;
    const double gBL = cfg.get_double("gBL");
    const double nZp = cfg.get_double("nZp");
    const double MBL = cfg.get_double("MBL");
    const int num_boson_dof = static_cast<int>(cfg.get_int("numBosonDof") + static_cast<long long>(nZp));
    const int num_fermion_dof = static_cast<int>(cfg.get_int("numFermionDof"));
    const double renormScaleSq = MBL * MBL / (4 * std::pow(gBL, 2));
    m.nZp = nZp;
    m.log_s = std::log(renormScaleSq);
    m.nb = num_boson_dof - nZp;
    m.nf = num_fermion_dof;
    m.kPi2 = kPi2;
    m.kPi4 = kPi4;
    m.c_MZ = 4 * std::pow(gBL, 2);                 // MZp2(phi) = 4 * pow(gBL, 2) * pow(phi, 2)
    m.c_dMZ = 8 * std::pow(gBL, 2);                // dMZp2dphi(phi) = 8 * pow(gBL, 2) * phi
    m.c_V0 = nZp * std::pow(gBL, 4) / (4 * kPi2);  // V0 prefactor
    m.c_dV0 = nZp * std::pow(gBL, 4) / kPi2;       // dV0dphi prefactor
    m.consistent_eos = cfg.get_int("consistent_eos", 0) != 0;

    // BosonicThermalFunctions(coefficient_file)
    const double rescaling = 120 * 0.001;
    m.zmin = 0.001;
    m.zmax = 1000.0;
    const double xmin = std::asinh(rescaling * m.zmin / m.zmin);
    const double xmax = std::asinh(rescaling * m.zmax / m.zmin);
    const int intervals = 12;
    const double step = (xmax - xmin) / intervals;
    m.rescaling_total = rescaling / m.zmin;

    const std::string file = cfg.get_string("bosonic_table");
    const ff::NpyArray a = ff::read_npy(file);
    const std::size_t n = static_cast<std::size_t>(intervals * 9);
    if (a.shape.size() != 2 || a.shape[0] != 5 || a.shape[1] != n)
        throw std::runtime_error(file + ": expected shape (5, 108)");
    m.table.assign(a.data.begin() + n, a.data.begin() + 5 * n);  // rows 1..4: c0, c1, c2, c3
    for (int i = 0; i < intervals; ++i) m.table.push_back(i * step + xmin);
    m.table.push_back(xmax);

    m.C0 = kC0;
    m.C1 = kC1;
    m.C2 = kC2;
    m.C3 = kC3;
    m.logAb = kLogAb;
    return m;
}

}  // namespace ffcuda
