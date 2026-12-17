// Device (GPU) versions of the potential V_T, the bosonic thermal functions J_b, the friction
// sources and the primitive-variable solver of the C++ port (cpp/src/potential.cpp,
// thermal_functions.cpp, thermo.hpp, thermo.cpp).
//
// Every expression is written as in the C++ code (which follows the Cython code), with the same
// operation order; the build uses --fmad=false, so no multiply-adds are fused. Only +, -, *, / and
// sqrt are correctly rounded on both sides. pow with an integer exponent is evaluated correctly
// rounded (ipow below), as the host library does almost always; log, exp, asinh and pow with a
// fractional exponent come from the CUDA math library and can differ from the host's C library in
// the last bit (the polynomial benchmarks use none of them in the time step).
//
// Constants that the C++ code computes with the host's math library (pi^2, pi^4, log of the
// renormalisation scale, the high-temperature expansion constants, powers of g_BL) are computed on
// the host by the same expressions (gpu_model.cpp) and passed in, so that they are the same values.
#pragma once

#include <cuda_runtime.h>

namespace ffcuda {

constexpr double kPi = 3.14159265358979323846;
// potential.cpp: for z = M_Z'^2 / T^2 <= kZTiny the T-derivatives take the phi = 0 expressions (the
// J_b2, J_b3 terms are below rounding there, and give 0 * inf = NaN once M_Z'^2 or z underflows)
constexpr double kZTiny = 1e-100;

// thermo.hpp: gam(v) = 1 / sqrt(1 - v^2)
__host__ __device__ __forceinline__ double gam(double v) { return 1 / sqrt(1 - v * v); }

// pow(x, k) for an integer exponent k (-1 <= k <= 8), correctly rounded: x^2 and 1/x by one
// rounded operation, higher powers as exact double-double products rounded once. The host C
// library returns this value for all but ~0.05% of arguments; CUDA's pow (error up to 2 ulp)
// differs from it for 10-25% of arguments (cuda/README.md), so the C++ calls pow(x, k) are
// evaluated with ipow.
__device__ __forceinline__ double ipow(double x, int k) {
    if (k == 0) return 1.0;
    if (k == 1) return x;
    if (k == 2) return x * x;
    if (k == -1) return 1.0 / x;
    if (!isfinite(x)) return pow(x, static_cast<double>(k));
    double hi = x * x;
    double lo = fma(x, x, -hi);  // x^2 = hi + lo exactly
    for (int i = 3; i <= k; ++i) {
        const double p = hi * x;
        const double e = fma(hi, x, -p);  // hi x = p + e exactly
        const double l = lo * x + e;
        hi = p + l;
        lo = l - (hi - p);
    }
    return hi;
}

// ------------------------------------------------------------------------------------------------
// Bosonic thermal functions J_b0..J_b3 (thermal_functions.cpp)
// ------------------------------------------------------------------------------------------------

constexpr int kTableDegree = 8;                         // polynomial degree per interval
constexpr int kTableIntervals = 12;                     // number of intervals
constexpr int kTableSize = kTableIntervals * (kTableDegree + 1);  // 108 coefficients per function
constexpr int kTableIntervalOffset = 4 * kTableSize;    // the 13 interval edges follow c0..c3

struct ThermalTables {
    const double* table = nullptr;  // device: c0, c1, c2, c3 (108 each), then the 13 interval edges
    double zmin = 0, zmax = 0, rescaling_total = 0;
    double C0 = 0, C1 = 0, C2 = 0, C3 = 0, logAb = 0;  // high-temperature expansion

    // ---- expansions outside the table (low T: large z, high T: small z) ----
    __device__ static double Jb0_low(double x) { return sqrt(kPi / 2.) * pow(x, 0.75) * exp(-sqrt(x)); }
    __device__ static double Jb1_low(double x) {
        return sqrt(kPi / 2) / 4. * exp(-sqrt(x)) * (-3. + 2. * sqrt(x)) / pow(x, 0.25);
    }
    __device__ static double Jb2_low(double x) {
        return sqrt(kPi / 2.) / 16. * exp(-sqrt(x)) * (3. + 8. * sqrt(x) - 4. * x) / pow(x, 1.25);
    }
    __device__ static double Jb3_low(double x) {
        return sqrt(kPi / 2.) / 64. * exp(-sqrt(x)) * (-15. - 30. * sqrt(x) - 12. * x + 8. * pow(x, 1.5)) /
               pow(x, 2.25);
    }
    __device__ double Jb0_high(double x) const {
        const double x2 = x * x;
        if (x > 0) return C0 + C1 * x + C2 * pow(x, 1.5) + C3 * x2 * (log(x) - logAb);
        return C0;
    }
    __device__ double Jb1_high(double x) const {
        if (x > 0) return C1 - sqrt(x) * kPi * 0.25 + 2 * C3 * x * (log(x) - logAb) + C3 * x;
        return C1;
    }
    __device__ double Jb2_high(double x) const { return -0.128 * kPi / sqrt(x) + 2 * C3 * (log(x) - logAb) + 3. * C3; }
    __device__ double Jb3_high(double x) const { return 0.0625 * kPi / ipow(sqrt(x), 3) + 2 * C3 / x; }

    // ---- derivatives of x(z) = asinh(120 z) (bosonic_thermal_functions_jacobian.c) ----
    __device__ static double jacobian_1_1(double x) { return 120.0 / sqrt(14400.0 * ipow(x, 2) + 1); }
    __device__ static double jacobian_2_1(double x) {
        return -1728000.0 * x / pow(14400.0 * ipow(x, 2) + 1, 3.0 / 2.0);
    }
    __device__ static double jacobian_2_2(double x) { return 14400.0 / (14400.0 * ipow(x, 2) + 1); }
    __device__ static double jacobian_3_1(double x) {
        return 74649600000.0 * ipow(x, 2) / pow(14400.0 * ipow(x, 2) + 1, 5.0 / 2.0) -
               1728000.0 / pow(14400.0 * ipow(x, 2) + 1, 3.0 / 2.0);
    }
    __device__ static double jacobian_3_2(double x) { return -622080000.0 * x / ipow(14400.0 * ipow(x, 2) + 1, 2); }
    __device__ static double jacobian_3_3(double x) { return 1728000.0 / pow(14400.0 * ipow(x, 2) + 1, 3.0 / 2.0); }

    // ---- piecewise polynomial in x = asinh(120 z) ----
    __device__ int bisection(double x) const {
        const double* edges = table + kTableIntervalOffset;
        int i = 0;
        int j = kTableIntervals;
        int mid = (i + j) / 2;
        while (j - i > 1) {
            if (x >= edges[mid])
                i = mid;
            else
                j = mid;
            mid = (i + j) / 2;
        }
        return i;
    }
    // table(c_k, derivative = k, x) of thermal_functions.cpp: sum_m c[9 i + m] arg^(m - k)
    __device__ double poly(int k, int i, double x) const {
        const double* c = table + k * kTableSize;
        const double* edges = table + kTableIntervalOffset;
        const int j = i + 1;
        const double arg = (x - edges[i]) / (edges[j] - edges[j - 1]);
        double result = 0;
        for (int m = k; m <= kTableDegree; ++m)
            result += c[(kTableDegree + 1) * i + m] * ipow(arg, m - k);
        return result;
    }

    // J_b0 .. J_b(nmax) at z. The C++ J1, J2, J3 each re-evaluate the tables of the lower orders
    // (with the same x, so with the same result); here every table is evaluated once and reused,
    // which gives the same values. The zero-weighted table term (kJacobianZero) is kept: it fixes
    // the sign of an exactly vanishing result as in the C++ code.
    __device__ void J(double z, int nmax, double* out) const {
        if (z <= zmin) {
            out[0] = Jb0_high(z);
            if (nmax >= 1) out[1] = Jb1_high(z);
            if (nmax >= 2) out[2] = Jb2_high(z);
            if (nmax >= 3) out[3] = Jb3_high(z);
            return;
        }
        if (z >= zmax) {
            out[0] = Jb0_low(z);
            if (nmax >= 1) out[1] = Jb1_low(z);
            if (nmax >= 2) out[2] = Jb2_low(z);
            if (nmax >= 3) out[3] = Jb3_low(z);
            return;
        }
        const double x = asinh(rescaling_total * z);
        const int i = bisection(x);
        const double t0 = poly(0, i, x);
        out[0] = t0;
        if (nmax < 1) return;
        const double t1 = poly(1, i, x);
        out[1] = t0 * 0.0 + t1 * jacobian_1_1(z);
        if (nmax < 2) return;
        const double t2 = poly(2, i, x);
        out[2] = t0 * 0.0 + t1 * jacobian_2_1(z) + t2 * jacobian_2_2(z);
        if (nmax < 3) return;
        const double t3 = poly(3, i, x);
        out[3] = t0 * 0.0 + t1 * jacobian_3_1(z) + t2 * jacobian_3_2(z) + t3 * jacobian_3_3(z);
    }
    __device__ double J0(double z) const { double o[4]; J(z, 0, o); return o[0]; }
    __device__ double J1(double z) const { double o[4]; J(z, 1, o); return o[1]; }
    __device__ double J2(double z) const { double o[4]; J(z, 2, o); return o[2]; }
    __device__ double J3(double z) const { double o[4]; J(z, 3, o); return o[3]; }
};

// ------------------------------------------------------------------------------------------------
// Polynomial benchmark potential (PolynomialPotential of potential.cpp)
// ------------------------------------------------------------------------------------------------

struct PolynomialDevice {
    double g = 0, T0sq = 0, dl = 0, lam = 0, a_rad = 0;

    __device__ double VT(double field, double temp) const {
        const double V0 = -0.5 * g * T0sq * field * field + 0.25 * lam * field * field * field * field;
        const double Vtherm = -a_rad * temp * temp * temp * temp + 0.5 * g * temp * temp * field * field -
                              dl * temp * field * field * field / 3.;
        return V0 + Vtherm;
    }
    __device__ double dVTdphi(double field, double T) const {
        return g * (T * T - T0sq) * field - dl * T * field * field + lam * field * field * field;
    }
    __device__ double dVTdT(double field, double T) const {
        return -4. * a_rad * T * T * T + g * T * field * field - dl * field * field * field / 3.;
    }
    __device__ double d2VTdphidT(double field, double T) const { return 2. * g * T * field - dl * field * field; }
    __device__ double d2VTdT2(double field, double T) const { return -12. * a_rad * T * T + g * field * field; }
    __device__ double d3VTdT3(double /*field*/, double T) const { return -24. * a_rad * T; }
    // Potential::T_derivatives (base class): the four functions one by one
    __device__ void T_derivatives(double phi, double T, double out[4]) const {
        out[0] = VT(phi, T);
        out[1] = dVTdT(phi, T);
        out[2] = d2VTdT2(phi, T);
        out[3] = d3VTdT3(phi, T);
    }
};

// ------------------------------------------------------------------------------------------------
// Conformal B-L potential (ConformalBLPotential of potential.cpp)
// ------------------------------------------------------------------------------------------------

struct ConformalDevice {
    double nZp = 0, log_s = 0, nb = 0, nf = 0;
    double kPi2 = 0, kPi4 = 0;   // std::pow(kPi, 2), std::pow(kPi, 4) of the host
    double c_MZ = 0;             // 4 * pow(gBL, 2)          (MZp2 = c_MZ * pow(phi, 2))
    double c_dMZ = 0;            // 8 * pow(gBL, 2)          (dMZp2dphi = c_dMZ * phi)
    double c_V0 = 0;             // nZp * pow(gBL, 4) / (4 * kPi2)
    double c_dV0 = 0;            // nZp * pow(gBL, 4) / kPi2
    bool consistent = false;     // consistent_eos (ConformalBLPotential): radiation T-derivatives with 1/(2 pi^2)
    ThermalTables Jt;

    __device__ double MZp2(double phi) const { return c_MZ * ipow(phi, 2); }
    __device__ double dMZp2dphi(double phi) const { return c_dMZ * phi; }

    __device__ double V0(double phi) const {
        if (phi > 0.) {
            const double a = log(phi);
            const double b = 2.0 * a - log_s - 0.5;
            const double phi2 = phi * phi;
            return c_V0 * (phi2 * phi2) * b;
        }
        return 0.;
    }
    __device__ double dV0dphi(double phi) const {
        if (phi > 0) {
            const double phi2 = phi * phi;
            return c_dV0 * phi2 * phi * (2.0 * log(phi) - log_s);
        }
        return 0.;
    }
    __device__ double VT(double phi, double T) const {
        const double T2 = T * T;
        const double T4 = T2 * T2;
        double y = 0;
        y += nZp * Jt.J0(MZp2(phi) / T2);
        y -= nb * kPi4 / 45.;
        y -= nf * 7 * kPi4 / 360.;
        return V0(phi) + y * T4 / (2 * kPi * kPi);
    }
    __device__ double dVTdphi(double phi, double T) const {
        const double T2 = T * T;
        double y = 0;
        y += nZp * (T2 / (2 * kPi2)) * dMZp2dphi(phi) * Jt.J1(MZp2(phi) / T2);
        return dV0dphi(phi) + y;
    }
    __device__ double dVTdT(double phi, double T) const {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double z = MZp2(phi) / T2;
        double j[4];
        Jt.J(z, 1, j);
        double y = 0;
        y += nZp * (2 * T3 / kPi2) * j[0] - nZp * (T / kPi2) * MZp2(phi) * j[1];
        if (consistent) return y - (4 * T3 * nb * kPi4 / 45. + 4 * T3 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi);
        return y - 4 * T3 * nb * kPi4 / 45. - 4 * T3 * nf * 7 * kPi4 / 360.;
    }
    __device__ double d2VTdphidT(double phi, double T) const {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double z = MZp2(phi) / T2;
        const bool full = phi > 0 && z > kZTiny;
        double j[4];
        Jt.J(z, full ? 2 : 1, j);
        double y = 0;
        if (full)
            y += nZp * dMZp2dphi(phi) * (T / kPi2) * j[1] -
                 (consistent ? nZp * dMZp2dphi(phi) * MZp2(phi) / (T * kPi2) * j[2]
                             : nZp * MZp2(phi) / (T * kPi2) * j[2]);
        else
            y += nZp * dMZp2dphi(phi) * (T / kPi2) * j[1];
        if (consistent) return y;
        return y - 4 * T3 * nb * kPi4 / 45. - 4 * T3 * nf * 7 * kPi4 / 360.;
    }
    __device__ double d2VTdT2(double phi, double T) const {
        const double T2 = T * T;
        const double z = MZp2(phi) / T2;
        const bool full = phi > 0 && z > kZTiny;
        double j[4];
        Jt.J(z, full ? 2 : 1, j);
        double y = 0;
        if (full)
            y += nZp * 6 * (T2 / kPi2) * j[0] - nZp * MZp2(phi) * (5 / kPi2) * j[1] +
                 (consistent ? nZp * 2 * ipow(MZp2(phi), 2) / (T2 * kPi2) * j[2]
                             : nZp * ipow(MZp2(phi), 2) / (2 * T2 * kPi2) * j[2]);
        else
            y += nZp * 6 * (T2 / kPi2) * j[0] - nZp * MZp2(phi) * (5 / kPi2) * j[1];
        if (consistent) return y - (12 * T2 * nb * kPi4 / 45. + 12 * T2 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi);
        return y - 12 * T2 * nb * kPi4 / 45. - 12 * T2 * nf * 7 * kPi4 / 360.;
    }
    __device__ double d3VTdT3(double phi, double T) const {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double T5 = T2 * T3;
        const double z = MZp2(phi) / T2;
        const bool full = phi > 0 && z > kZTiny;
        double j[4];
        Jt.J(z, full ? 3 : 1, j);
        double y = 0;
        if (full)
            y += nZp * 12 * (T / kPi2) * j[0] - nZp * (12 / (T * kPi2)) * MZp2(phi) * j[1] +
                 nZp * ipow(MZp2(phi), 2) * ((consistent ? 6 : 9) / (T3 * kPi2)) * j[2] -
                 nZp * ipow(MZp2(phi), 3) * ((consistent ? 4 : 1) / (T5 * kPi2)) * j[3];
        else
            y += nZp * 12 * (T / kPi2) * j[0] - nZp * (12 / (T * kPi2)) * MZp2(phi) * j[1];
        if (consistent) return y - (24 * T * nb * kPi4 / 45. + 24 * T * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi);
        return y - 24 * T * nb * kPi4 / 45. - 24 * T * nf * 7 * kPi4 / 360.;
    }
    // ConformalBLPotential::T_derivatives: VT, dVT/dT, d2VT/dT2, d3VT/dT3 with each J_b evaluated once
    __device__ void T_derivatives(double phi, double T, double out[4]) const {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double T4 = T2 * T2;
        const double T5 = T2 * T3;
        const double m2 = MZp2(phi);
        const double z = m2 / T2;
        const bool full = phi > 0 && z > kZTiny;
        double j[4];
        Jt.J(z, full ? 3 : 1, j);
        const double J0 = j[0];
        const double J1 = j[1];
        double y;
        y = 0;
        y += nZp * J0;
        y -= nb * kPi4 / 45.;
        y -= nf * 7 * kPi4 / 360.;
        out[0] = V0(phi) + y * T4 / (2 * kPi * kPi);
        y = 0;
        y += nZp * (2 * T3 / kPi2) * J0 - nZp * (T / kPi2) * m2 * J1;
        out[1] = consistent ? y - (4 * T3 * nb * kPi4 / 45. + 4 * T3 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                            : y - 4 * T3 * nb * kPi4 / 45. - 4 * T3 * nf * 7 * kPi4 / 360.;
        if (full) {
            const double J2 = j[2];
            const double J3 = j[3];
            y = 0;
            y += nZp * 6 * (T2 / kPi2) * J0 - nZp * m2 * (5 / kPi2) * J1 +
                 (consistent ? nZp * 2 * ipow(m2, 2) / (T2 * kPi2) * J2 : nZp * ipow(m2, 2) / (2 * T2 * kPi2) * J2);
            out[2] = consistent ? y - (12 * T2 * nb * kPi4 / 45. + 12 * T2 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 12 * T2 * nb * kPi4 / 45. - 12 * T2 * nf * 7 * kPi4 / 360.;
            y = 0;
            y += nZp * 12 * (T / kPi2) * J0 - nZp * (12 / (T * kPi2)) * m2 * J1 +
                 nZp * ipow(m2, 2) * ((consistent ? 6 : 9) / (T3 * kPi2)) * J2 -
                 nZp * ipow(m2, 3) * ((consistent ? 4 : 1) / (T5 * kPi2)) * J3;
            out[3] = consistent ? y - (24 * T * nb * kPi4 / 45. + 24 * T * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 24 * T * nb * kPi4 / 45. - 24 * T * nf * 7 * kPi4 / 360.;
        } else {
            y = 0;
            y += nZp * 6 * (T2 / kPi2) * J0 - nZp * m2 * (5 / kPi2) * J1;
            out[2] = consistent ? y - (12 * T2 * nb * kPi4 / 45. + 12 * T2 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 12 * T2 * nb * kPi4 / 45. - 12 * T2 * nf * 7 * kPi4 / 360.;
            y = 0;
            y += nZp * 12 * (T / kPi2) * J0 - nZp * (12 / (T * kPi2)) * m2 * J1;
            out[3] = consistent ? y - (24 * T * nb * kPi4 / 45. + 24 * T * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 24 * T * nb * kPi4 / 45. - 24 * T * nf * 7 * kPi4 / 360.;
        }
    }
};

// ------------------------------------------------------------------------------------------------
// Friction sources (Thermo::Gf_tau, Thermo::Gf_Z) with dV = dV_T/dphi(phi, T) passed in, and the
// primitive-variable solver (tauZphi2Tpv of thermo.cpp)
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ double Gf_tau(double dV, double eta, double dphidt, double dphidr, double v) {
    return dV * dphidt + eta * gam(v) * (dphidt + v * dphidr) * dphidt;
}
__device__ __forceinline__ double Gf_Z(double dV, double eta, double dphidt, double dphidr, double v) {
    return -dV * dphidr - eta * gam(v) * (dphidt + v * dphidr) * dphidr;
}

// Newton-Halley iteration for T of tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2))/2 = 0, started from
// T; then P = p(phi, T), v = Z / (tau + P). Leaves T, P, v unchanged if the derivative vanishes.
template <class Pot>
__device__ void tauZphi2Tpv(const Pot& V, double tau, double Z, double phi, double& T, double& P, double& v) {
    const int maxiter = 100;
    const double tol = 1.11e-16;
    const double rtol = 1.48e-8;
    double x = T;
    double x0 = T;
    for (int itr = 0; itr < maxiter; ++itr) {
        double d[4];
        V.T_derivatives(phi, x0, d);
        const double p = -d[0];
        const double eps = d[0] - x0 * d[1];
        const double w = eps + p;
        const double dpdT = -d[1];
        const double d2pdT = -d[2];
        const double depsdT = -x0 * d[2];
        const double d2epsdT = -d[2] - x0 * d[3];
        const double dwdT = depsdT + dpdT;
        const double d2wdT = d2epsdT + d2pdT;
        const double root = sqrt(w * w + 4 * Z * Z);

        const double fval = tau + p - 0.5 * (w + root);
        if (fval == 0.) break;
        const double fder = dpdT - 0.5 * (dwdT + (w * dwdT) / root);
        if (fder == 0) return;
        double newton_step = fval / fder;
        const double fder2 =
            d2pdT - 0.5 * (d2wdT + ((w * d2wdT + dwdT * dwdT) * root - (dwdT + (w * dwdT)) * (w * dwdT) / root) /
                                       (w * w + 4 * Z * Z));
        const double adj = newton_step * fder2 / fder / 2;
        if (fabs(adj) < 1.) newton_step /= 1.0 - adj;
        x = x0 - newton_step;
        if (fabs(x - x0) <= tol + rtol * fabs(x)) break;
        x0 = x;
    }
    T = x;
    P = -V.VT(phi, x);
    v = Z / (tau + P);
}

}  // namespace ffcuda
