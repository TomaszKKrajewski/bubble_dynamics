#include "lattice.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

Lattice::Lattice(double R, double dr_, double dt_) : N(static_cast<int>(std::floor(R / dr_ + 1e-9))), dr(dr_), dt(dt_) {
    if (N < 4) throw std::runtime_error("lattice too small (N < 4)");
    r.resize(N + 1);
    for (int j = 0; j <= N; ++j) r[j] = static_cast<double>(j) * dr;
    // std::pow(x, 2), not x * x, as in cpp/: README.md, Build
    const auto square = [](double x) { return std::pow(x, 2); };
    const auto cube = [](double x) { return std::pow(x, 3); };
    const auto fourth = [](double x) { return std::pow(x, 4); };

    vol.assign(N + 1, 0.0);
    H.assign(N + 1, Row{});
    rp.assign(N + 1, 0.0);
    for (int j = 0; j < N; ++j) {
        vol[j] = (cube(r[j + 1]) - cube(r[j])) / 3;
        rp[j] = 0.75 * (fourth(r[j + 1]) - fourth(r[j])) / (cube(r[j + 1]) - cube(r[j]));
        const double inner = 0.5 * square(r[j]), outer = 0.5 * square(r[j + 1]);
        H[j] = {-inner, outer - inner, outer};
    }
    const double inner = 0.5 * square(r[N - 1]);
    H[N - 1] = {-inner, -inner + square(r[N]), 0.0};

    deriv_plus.assign(N + 1, 0.0);
    deriv_minus.assign(N + 1, 0.0);
    for (int j = 1; j < N; ++j) {
        const double a = r[j - 1], b = r[j], c = r[j + 1];
        deriv_minus[j] = 6 * square(b) / (b - a) / (square(a) + 2 * a * b + 3 * square(b));
        deriv_plus[j] = 6 * square(b) / (c - b) / (3 * square(b) + 2 * b * c + square(c));
    }
    stiff.assign(N, 0.0);
    for (int j = 0; j < N - 1; ++j) {
        const double a = r[j], b = r[j + 1], c = r[j + 2];
        stiff[j] = 3 * fourth(b) / ((c - b) * (3 * square(b) + 2 * b * c + square(c))) +
                   3 * fourth(b) / ((b - a) * (square(a) + 2 * a * b + 3 * square(b)));
    }
}

void Lattice::gradient(const Vec& f, Vec& df) const {
    for (int j = 0; j < N; ++j) {
        const double h = r[j + 1] - r[j];
        const double below = j > 0 ? deriv_plus[j] * (f[j] - f[j - 1]) * (r[j + 1] - rp[j]) / h : 0.0;
        const double above = j < N - 1 ? deriv_minus[j + 1] * (f[j + 1] - f[j]) * (rp[j] - r[j]) / h : 0.0;
        df[j] = below + above;
    }
}

double Lattice::laplacian(const Vec& f, int j) const {
    const double outer = j < N - 1 ? stiff[j] * (f[j + 1] - f[j]) : 0.0;
    const double inner = j > 0 ? stiff[j - 1] * (f[j] - f[j - 1]) : 0.0;
    return outer - inner;
}

void Lattice::upwind_matrix(const Vec& v, Tridiag& K) const {
    double below = 0;  // diffusion across the edge between nodes j - 1 and j
    for (int j = 0; j < N; ++j) {
        const double above = j < N - 1 ? std::max({0.0, H[j].up * v[j + 1], H[j + 1].down * v[j]}) : 0.0;
        K[j] = {j > 0 ? H[j].down * v[j - 1] - below : 0.0, H[j].diag * v[j] + (below + above),
                j < N - 1 ? H[j].up * v[j + 1] - above : 0.0};
        below = above;
    }
}

double Lattice::apply(const Tridiag& K, const Vec& F, int j) const {
    if (j == 0) return K[0].diag * F[0] + K[0].up * F[1];
    if (j == N - 1) return K[j].down * F[j - 1] + K[j].diag * F[j];
    return K[j].down * F[j - 1] + K[j].diag * F[j] + K[j].up * F[j + 1];
}
