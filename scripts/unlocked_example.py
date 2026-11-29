"""The unlocked assignment X = e^c_1 - e^c_2 and its minimal monopole.

X charges only two charged-lepton singlets, with x_e = (1, -1, 0) and every
other field neutral. It is anomaly-free: e^c enters neither SU(3)^2 U(1) nor
SU(2)^2 U(1), and sum x_e = sum x_e^3 = 0. It is locked to neither centre,
since the quarks and lepton doublets are neutral, so the gauge group is the
product SU(3) x SU(2) x U(1) and the minimal monopole has X flux one with no
non-abelian flux.

The script checks the four perturbative anomaly conditions, lists the minimal
sectors with their stability and movers, and gives the smallest g^2 over all boundaries
(monobound/completion.py, exact) and whether a boundary with Delta <= 2 and
that g^2 exists. The two movers, one in and one out with opposite charges,
are a vector-like pair with the gauge-invariant mass e^c_1 e^c_2; the trivial
reflection, Delta = 1 and g^2 = 1, glues them.

    python3 scripts/unlocked_example.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import delta2_boundaries
from monobound.completion import minimal_completion
from monobound.flux import GLUON_ROOTS, W_ROOTS
from monobound.survey import fmt_flux
from stage5_three_gen import sectors

X = (0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0)


def anomalies(x):
    """(SU(3)^2 X, SU(2)^2 X, grav^2 X, X^3) for three generations."""
    g = [x[5 * i:5 * i + 5] for i in range(len(x) // 5)]
    return (sum(2 * q + u + d for q, u, d, l, e in g),
            sum(3 * q + l for q, u, d, l, e in g),
            sum(6 * q + 3 * u + 3 * d + 2 * l + e for q, u, d, l, e in g),
            sum(6 * q ** 3 + 3 * u ** 3 + 3 * d ** 3 + 2 * l ** 3 + e ** 3 for q, u, d, l, e in g))


def stable(mono, flux):
    """No gauge boson with |q| >= 2 (Brandt-Neri)."""
    G = mono.generators
    f = mono._flux(flux)
    for r in W_ROOTS + GLUON_ROOTS:
        vals = {"T3L": r[0], "T3c": r[1], "T8c": r[2]}
        if abs(sum(f[g] * vals.get(g, 0) for g in G)) >= 2:
            return False
    return True


def main():
    print(f"x = {X}; anomalies (SU3^2, SU2^2, grav, cubic) = {anomalies(X)}")
    mono, secs = sectors(X)
    for f in secs:
        red = mono.reduce(f)
        Q, Qbar = red.charge_rows()
        movers = [(c.multiplet, c.gen, v) for c, v in zip(mono.comps, red.q) if v]
        r = minimal_completion(Q, Qbar, max_D=12, max_nodes=10 ** 6)
        d2 = delta2_boundaries(Q, Qbar, r.volume)
        print(f"[{fmt_flux(f)}] {'stable' if stable(mono, f) else 'unstable, a gauge boson has |q| >= 2'}; N = {red.n_in}, movers (field, generation, q) = {movers}; "
              f"smallest g^2 = {r.volume} ({'exact' if r.exact else 'bracket'}); "
              f"boundaries with Delta <= 2 at that g^2: {len(d2)}")


if __name__ == "__main__":
    main()
