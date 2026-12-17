"""Benchmark models for the verification suite.

Polynomial potential of Krajewski, Lewicki & Zych, "Hydrodynamical constraints on bubble wall
velocity", PRD 108 (2023) 103523, arXiv:2303.18216, Eq. (3) and Table I:

    V(phi, T) = 1/2 gamma (T^2 - T0^2) phi^2 - 1/3 delta T phi^3 + 1/4 lam phi^4,
    p = a T^4 - V,  a = pi^2/90 g*.

g* is not quoted in the paper; g* = 34.25 (the value of Hindmarsh et al., ref. [24] there)
reproduces Table I's alpha_theta: 0.0046 (quoted 0.005) for M1 and 0.0495 (0.05) for M2.
"""
import json
import math

GSTAR = 34.25
CS = 1.0 / math.sqrt(3.0)          # speed of sound in the symmetric (radiation) phase

MODELS = {
    "M1": dict(Tc=100.0, T0=100.0 / math.sqrt(2.0), gamma=1.0 / 18.0, delta=math.sqrt(10.0) / 72.0,
               lam=10.0 / 648.0, Tn=86.0, gstar=GSTAR),
    "M2": dict(Tc=100.0, T0=100.0 / math.sqrt(2.0), gamma=2.0 / 18.0, delta=math.sqrt(10.0) / 72.0,
               lam=5.0 / 648.0, Tn=80.0, gstar=GSTAR),
}


def load_case(path):
    """Case JSON -> dict with the model parameters merged in (case keys win)."""
    with open(path, encoding="utf-8") as fh:
        case = json.load(fh)
    params = dict(MODELS[case["model"]])
    params.update(case.get("model_overrides", {}))
    return {**params, **case}


def broken_minimum(p, T):
    """Field value of the broken-phase minimum at temperature T."""
    m2 = p["gamma"] * (T * T - p["T0"] ** 2)
    disc = (p["delta"] * T) ** 2 - 4.0 * p["lam"] * m2
    return (p["delta"] * T + math.sqrt(disc)) / (2.0 * p["lam"])


def alpha_theta(p, T=None):
    """Transition strength alpha = (theta_s - theta_b)/rho_r at T (default Tn), Eqs. (7)-(8)."""
    T = p["Tn"] if T is None else T
    phi = broken_minimum(p, T)
    V = 0.5 * p["gamma"] * (T * T - p["T0"] ** 2) * phi ** 2 - p["delta"] * T * phi ** 3 / 3.0 + 0.25 * p["lam"] * phi ** 4
    dVdT = p["gamma"] * T * phi ** 2 - p["delta"] * phi ** 3 / 3.0
    a = math.pi ** 2 / 90.0 * p["gstar"]
    return -(V - 0.25 * T * dVdT) / (3.0 * a * T ** 4)


def enthalpy(p, phi, T):
    """w = e + p = -T dV_T/dT with V_T = -a T^4 + V(phi, T); works on numpy arrays."""
    a = math.pi ** 2 / 90.0 * p["gstar"]
    return 4.0 * a * T ** 4 - p["gamma"] * T ** 2 * phi ** 2 + p["delta"] * T * phi ** 3 / 3.0


def c_jouguet(alpha):
    """Jouguet velocity, Eq. (16)."""
    return (1.0 + math.sqrt(3.0 * alpha ** 2 + 2.0 * alpha)) / (math.sqrt(3.0) * (1.0 + alpha))


def classify(xi_w, alpha):
    """Solution type from the stationary wall velocity (definitions of Sec. 'Analytical approximation')."""
    if xi_w > c_jouguet(alpha):
        return "detonation"
    if xi_w > CS:
        return "hybrid"
    return "deflagration"


if __name__ == "__main__":
    for name, p in MODELS.items():
        a = alpha_theta(p)
        print(f"{name}: Tn = {p['Tn']}, v(Tn) = {broken_minimum(p, p['Tn']):.2f} GeV, "
              f"alpha_theta = {a:.4f}, c_s = {CS:.4f}, c_J = {c_jouguet(a):.4f}")
