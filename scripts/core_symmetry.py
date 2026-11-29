"""The unbroken non-abelian symmetry at the minimal monopole, and which cores
preserve it.

At m_Y = (1/6, 1/2, 0, 1/3) the flux commutes with an SU(2) inside colour,
acting on the first two colours; at its colour image (1/6, 1/2, 1/2, -1/6) it
is the SU(2) of another pair of colours. The core boundaries of the letter
preserve the Cartan generators only. This script asks which of them also
preserve the unbroken colour SU(2).

The SU(2) acts on the movers through its currents. For an unbroken root alpha
(a gauge boson with q = 0 at the flux), the in-mover current is the sum of
exp(i (e_a - e_b) . phi_in) over the pairs of in-movers that are components of
one field, in the same copy, with charges differing by alpha; likewise on the
out-movers. A boundary R preserves the SU(2) when it glues every in-mover
current term to an out-mover current term: R (e_a - e_b) = f_c - f_d for an
out-mover pair (c, d) of the same kind, bijectively. Together with the Cartan
generator, which every boundary here preserves, this is the whole SU(2).

The boundaries are enumerated up to permutations of identical in-movers, and
an identification of which identical movers belong to one field is part of
the boundary. With no Yukawa couplings the generations of a species with equal
charges can be permuted, so the script asks whether some permutation of
identical in-movers, and if needed of identical out-movers, makes R preserve
the SU(2).

It also prints the largest |q| among the movers: a component with |q| = 1
gives one mode, a rotation singlet in the lowest partial wave, while |q| >= 2
gives a spin-(|q| - 1)/2 multiplet on which rotations act.

Checked: the Delta = 2, g^2 = 8 core of 6Y in both minimal sectors, and the
boundaries with g^2 = 6 of 6Y and of F3 (several minutes).

    python3 scripts/core_symmetry.py [--skip-g6]
"""

import argparse
import sys
from itertools import permutations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import delta2_boundaries
from generation_structure import g2_6_boundaries
from monobound.flux import GLUON_ROOTS, W_ROOTS
from monobound.survey import fmt_flux
from mover_count import F3
from stage5_three_gen import SIXY3, sectors


def movers(red):
    """In- and out-movers as (component, copy) in the order of charge_rows."""
    ins, outs = [], []
    for c, v in zip(red.monopole.comps, red.q):
        for k in range(abs(v)):
            (ins if v > 0 else outs).append((c, k))
    return ins, outs


def unbroken_roots(mono, flux):
    G = mono.generators
    f = mono._flux(flux)
    out = []
    for r in W_ROOTS + GLUON_ROOTS:
        vals = {"T3L": r[0], "T3c": r[1], "T8c": r[2]}
        vec = tuple(vals.get(g, 0) for g in G)
        if sum(f[g] * v for g, v in zip(G, vec)) == 0:
            out.append(vec)
    return out


def current_pairs(ms, Q, alpha):
    """Pairs (a, b) of movers of one field and copy with Q_a - Q_b = alpha."""
    out = []
    for a, (ca, ka) in enumerate(ms):
        for b, (cb, kb) in enumerate(ms):
            if (ka == kb and (ca.gen, ca.multiplet, ca.isospin) == (cb.gen, cb.multiplet, cb.isospin)
                    and all(Q[g][a] - Q[g][b] == alpha[g] for g in range(len(alpha)))):
                out.append((a, b))
    return out


def preserves(R, pin, pout):
    N = len(R)
    target = set(pout)
    img = set()
    for a, b in pin:
        v = [R[j][a] - R[j][b] for j in range(N)]
        nz = [j for j in range(N) if v[j] != 0]
        if len(nz) != 2:
            return False
        c = next((j for j in nz if v[j] == 1), None)
        d = next((j for j in nz if v[j] == -1), None)
        if c is None or d is None or (c, d) not in target:
            return False
        img.add((c, d))
    return img == target


def identical_groups(Q):
    cols = {}
    for i in range(len(Q[0])):
        cols.setdefault(tuple(r[i] for r in Q), []).append(i)
    return [g for g in cols.values() if len(g) > 1]


def relabellings(Q):
    """Every permutation of the movers that permutes identical ones."""
    groups = identical_groups(Q)
    N = len(Q[0])
    for choice in product(*(permutations(g) for g in groups)):
        p = list(range(N))
        for g, img in zip(groups, choice):
            for i, j in zip(g, img):
                p[i] = j
        yield p


def preserving_relabelling(R, Q, Qbar, pairs_in, pairs_out, outs_too):
    """A relabelling of identical movers under which R preserves every
    unbroken current, or None."""
    N = len(R)
    out_perms = list(relabellings(Qbar)) if outs_too else [list(range(N))]
    for pi in relabellings(Q):
        Rin = [[R[j][pi[i]] for i in range(N)] for j in range(N)]
        for po in out_perms:
            Rp = [Rin[po[j]] for j in range(N)]
            if all(preserves(Rp, pin, pout) for pin, pout in zip(pairs_in, pairs_out)):
                return pi, po
    return None


def report(name, x, label, bounds_of):
    mono, secs = sectors(x)
    for f in secs:
        red = mono.reduce(f)
        Q, Qbar = red.charge_rows()
        ins, outs = movers(red)
        roots = unbroken_roots(mono, f)
        pairs_in = [current_pairs(ins, Q, a) for a in roots]
        pairs_out = [current_pairs(outs, Qbar, a) for a in roots]
        bounds = bounds_of(Q, Qbar)
        print(f"{name} [{fmt_flux(f)}] N = {len(ins)}, largest |q| = {max(abs(v) for v in red.q)}, "
              f"unbroken roots {roots}, current terms in/out {[len(p) for p in pairs_in]}"
              f"/{[len(p) for p in pairs_out]}; {len(bounds)} {label} boundaries")
        for k, R in enumerate(bounds):
            as_is = all(preserves(R, pin, pout) for pin, pout in zip(pairs_in, pairs_out))
            found = None if as_is else preserving_relabelling(R, Q, Qbar, pairs_in, pairs_out, False)
            if not as_is and found is None:
                found = preserving_relabelling(R, Q, Qbar, pairs_in, pairs_out, True)
            verdict = ("preserves the unbroken SU(2)" if as_is else
                       "preserves it after relabelling identical movers" if found else
                       "breaks it under every relabelling of identical movers")
            print(f"  {label} boundary {k}: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-g6", action="store_true")
    a = ap.parse_args()
    report("6Y", SIXY3, "Delta=2, g^2=8", lambda Q, Qb: delta2_boundaries(Q, Qb, 8))
    if not a.skip_g6:
        report("6Y", SIXY3, "g^2=6", g2_6_boundaries)
        report("F3", F3, "g^2=6", g2_6_boundaries)


if __name__ == "__main__":
    main()
