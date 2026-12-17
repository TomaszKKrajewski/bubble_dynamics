// Radial lattice r_j = j dr (j = 0..N) and the finite-element matrices of matrices_field.py and
// matrices_high_order.py (with c_alpha = c_beta = c_gamma = 0, as in lattice.py).
//
// Three-diagonal matrices are stored per row as {diagonal, upper (j+1), lower (j-1)}, i.e. index 2
// is the Python index -1.
#pragma once

#include <array>
#include <vector>

namespace ff {

using Vec = std::vector<double>;
using Mat3 = std::vector<std::array<double, 3>>;

enum : int { kDiag = 0, kUp = 1, kDown = 2 };

struct Lattice {
    Lattice(double R, double dr, double dt, long long N_override = -1);

    int N = 0;  // last node index; arrays have N + 1 entries
    double R = 0, dr = 0, dt = 0;
    Vec r;

    // matrices_high_order.py
    Vec mass;     // (r_{j+1}^3 - r_j^3)/3, mass[N] = 0
    Mat3 adv;     // advection_matrix
    Vec sources;  // sources_matrix[j][0] = -mass[j]

    // matrices_field.py
    Mat3 lap;  // laplacian_matrix (upper and lower entries)
    Vec kinetic, deriv_plus, deriv_minus;

    // evaluate_psi: rp_j = 3/4 (r_{j+1}^4 - r_j^4)/(r_{j+1}^3 - r_j^3)
    Vec rp;
};

}  // namespace ff
