"""Every non-minimal sector with nonzero X flux, for all W: no core with Delta <= 2 and g^2 <= 8.

The theorem compares the locked classes X = 6Y + 6W at their minimal
monopoles, the Brandt-Neri stable sectors with X flux 1/6, where 6Y has
N - z = 12 and g^2 = 8. This script shows, for every W, that every other
sector with X flux k/6, k >= 1, has N - z >= 13, so every boundary with
Delta <= 2 there has g^2 >= 2^ceil(13/4) = 16. Sectors with X flux -k/6 are
those of the antimonopole, with in- and out-movers exchanged and the same
N - z.

Sectors with X flux 0 are topologically trivial: the fundamental group of the
faithful group is Z and the class of a sector is 6 m_X. Completeness does not
require them, and they must be excluded rather than bounded. The script checks
that among the allowed fluxes with m_X = 0 and every non-abelian flux at most
4 in size only the vacuum is Brandt-Neri stable, and counts the locked
classes with |W_i| <= 2 that reach Delta = 2, g^2 = 8 at the coroot m_L = 1,
where every class has N = 12. It also reduces one generation at the
charge-three Standard Model monopole of arXiv:2610.31737, m_X = 1/2,
m_L = 1/2 with no colour flux.

The bound uses the quarks, and the leptons where the quarks fall short.

1. Quark movers are never paired. A pair is an in-mover and an out-mover
   with opposite charges, so opposite X. Locking fixes x mod 6: 1 on Q, 2 on
   u^c and d^c, 3 on L, 0 on e^c. The negatives of the quark residues are 5
   and 4, which no species has. So N - z >= the number of quark in-movers.

2. A component with effective charge q gives |q| movers, in for q > 0. At X
   flux k/6 and non-abelian flux m, q_c = k x/6 + b_c(m), where b_c(m) is the
   component's non-abelian charge paired with m. The sum of q over all quark
   components is (k/6) sum_gen (6 x_Q + 3 x_u + 3 x_d), which vanishes by the
   SU(3)^2 X anomaly, so quark in- and out-movers are equal in number and

       N - z >= (1/2) sum over quark components of |q_c|.

3. For k >= 3. Within a multiplet the b_c sum to zero, so its components give
   sum |q_c| >= d k |x| / 6 >= d k m_s / 6 with m_s the smallest |x| allowed by
   the residue (1 for Q, 2 for u^c, d^c). Per generation 6 + 6 + 6 = 18, so
   N - z >= (1/2)(k/6)(54) = 9k/2 >= 13.5.

4. For k = 1, 2. The bound in 2 is a sum over generations and species, so it
   is smallest when each generation's x_Q, x_u, x_d separately minimises its
   multiplet's sum, x_Q over 1 + 6Z and x_u, x_d over 2 + 6Z. The anomaly
   conditions are not needed, so the result holds for every W. For each
   multiplet, sum_c |a + b_c| >= sum_c |b_c - median(b)|, and pairing the
   components gives: for Q, >= 6|m_L| (three weak doublets) and >= 2 R
   (two colour triplets); for u^c and d^c, >= R; here R = max - min of the
   colour eigenvalues m_c + m_8, -m_c + m_8, -2 m_8, so R >= max(|m_c|, 2|m_8|).
   Hence N - z >= (3/2)(max(6|m_L|, 2R) + 2R), which is at least 13 unless
   |m_L| <= 1, |m_c| <= 2 and |m_8| <= 1. The script enumerates every
   Dirac-allowed flux in that box (m_L in (1/2)Z, m_c and m_8 in (1/6)Z),
   skips the minimal sectors (k = 1 and Brandt-Neri stable), and computes the
   exact minimum of the quark bound over the residue classes.

5. Where that minimum is below 13, the script imposes the one anomaly
   condition that involves quarks only, SU(3)^2 X: sum_gen (2 x_Q + x_u + x_d)
   = 0. Each generation contributes its quark sum v and t = 2 x_Q + x_u + x_d;
   the smallest v for each t is tabulated, and the three generations are
   joined with t1 + t2 + t3 = 0. A total below 2 * 13 needs
   (k/6) sum_gen (6|x_Q| + 3|x_u| + 3|x_d|) < 26, so every charge obeys
   |x| <= 26 * 6 / (3k), and that window is enumerated in full.

6. Where it is still below 13 and m_L = 0, the leptons are added. With
   m_L = 0 a lepton component has q = k x / 6. A lepton can pair only with a
   lepton of the same species (L with L, e^c with e^c), since L carries T3L
   and e^c does not, so pairs cancel within each species and the unpaired
   movers of a species carry its net mover number S. The anomalies fix these:
   SU(2)^2 X gives sum x_L = -3 sum x_Q, and gravity minus SU(3)^2 X gives
   2 sum x_L + sum x_e = 0, so S_L = (k/6) 2 sum x_L = -k sum x_Q = -S_e.
   Hence there are at least k |sum x_Q| unpaired lepton in-movers, and
   sum x_Q = 3 mod 6 gives |sum x_Q| >= 3. So N - z >= (quark bound) + 3k.

    python3 scripts/sector_bound.py
"""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.atlas_sm import z6_family
from monobound.flux import is_allowed, make_monopole
from monobound.gap2 import gapping_le2, marginal_g2_lower_bound
from monobound.quotient import brandt_neri_stable
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, WITHOUT_Y, relabel_class

RESIDUE = {"Q": 1, "u^c": 2, "d^c": 2, "L": 3, "e^c": 0}
FLOOR = {"Q": 1, "u^c": 2, "d^c": 2}
NONABELIAN = ("T3L", "T3c", "T8c")
XWIN = 120          # |x| scanned for the exact minimum; checked to be interior
THRESHOLD = 13      # N - z >= 13 gives g^2 >= 16 at Delta <= 2


def multiplets(mono):
    """Non-abelian charge rows of each quark multiplet of one generation."""
    out = {}
    for i, c in enumerate(mono.comps):
        if c.gen == 0 and c.multiplet in FLOOR:
            out.setdefault(c.multiplet, []).append(
                tuple(mono.charges[g][i] for g in NONABELIAN))
    return out


def min_multiplet(k, b, residue):
    """min over x = residue mod 6 of sum_c |k x/6 + b_c|, and the minimising x."""
    best = None
    vals = {}
    for x in range(-XWIN, XWIN + 1):
        if x % 6 != residue:
            continue
        v = sum(abs(Fraction(k * x, 6) + bc) for bc in b)
        vals[x] = v
        if best is None or v < best[0]:
            best = (v, x)
    xs = sorted(vals)
    if best[1] in (xs[0], xs[-1]):
        raise RuntimeError("minimum at the edge of the scanned window; enlarge XWIN")
    return best


def quark_bound(k, m, mults):
    """(1/2) sum over the three generations of the minimised quark sums."""
    total, xs = Fraction(0), {}
    for name, rows in mults.items():
        b = [sum(Fraction(mm) * r for mm, r in zip(m, row)) for row in rows]
        v, x = min_multiplet(k, b, RESIDUE[name])
        total += v
        xs[name] = x
    return Fraction(3, 2) * total, xs


def constrained_bound(k, m, mults):
    """(1/2) min of the quark sum over all three generations subject to
    sum_gen (2 x_Q + x_u + x_d) = 0, with every |x| in the window that can
    give a total below 2 * THRESHOLD."""
    win = (2 * THRESHOLD * 6) // (3 * k)
    b = {name: [sum(Fraction(mm) * r for mm, r in zip(m, row)) for row in rows]
         for name, rows in mults.items()}

    def vals(name):
        return {x: sum(abs(Fraction(k * x, 6) + bc) for bc in b[name])
                for x in range(-win, win + 1) if x % 6 == RESIDUE[name]}

    vQ, vu, vd = vals("Q"), vals("u^c"), vals("d^c")
    per_t = {}
    for xQ, a in vQ.items():
        for xu, c in vu.items():
            for xd, d in vd.items():
                t = 2 * xQ + xu + xd
                v = a + c + d
                if t not in per_t or v < per_t[t][0]:
                    per_t[t] = (v, (xQ, xu, xd))
    best = None
    ts = list(per_t)
    for t1 in ts:
        for t2 in ts:
            t3 = -t1 - t2
            if t3 not in per_t:
                continue
            v = per_t[t1][0] + per_t[t2][0] + per_t[t3][0]
            if best is None or v < best[0]:
                best = (v, (per_t[t1][1], per_t[t2][1], per_t[t3][1]))
    return Fraction(best[0], 2), best[1]


def main():
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    mults = multiplets(mono)
    print("quark residues mod 6:", {s: RESIDUE[s] for s in FLOOR},
          "; negatives:", {s: (-RESIDUE[s]) % 6 for s in FLOOR},
          "; residues present:", sorted(set(RESIDUE.values())))
    assert not ({(-RESIDUE[s]) % 6 for s in FLOOR} & set(RESIDUE.values()))
    print("quark movers are never paired\n")

    for k in (3, 4, 5, 6):
        print(f"k = {k}: N - z >= 9k/2 = {Fraction(9 * k, 2)}")
    print("so every sector with X flux k/6, k >= 3, has N - z >= 13.5\n")

    halves = [Fraction(n, 2) for n in range(-2, 3)]
    sixths_c = [Fraction(n, 6) for n in range(-12, 13)]
    sixths_8 = [Fraction(n, 6) for n in range(-6, 7)]
    worst_all = None
    for k in (1, 2):
        rows = []
        for mL, mc, m8 in product(halves, sixths_c, sixths_8):
            flux = {"X": Fraction(k, 6), "T3L": mL, "T3c": mc, "T8c": m8}
            if not is_allowed(mono, flux):
                continue
            if k == 1 and brandt_neri_stable(flux):
                continue
            lb, xs = quark_bound(k, (mL, mc, m8), mults)
            rows.append((lb, fmt_flux(flux), xs))
        rows.sort(key=lambda r: r[0])
        lb, f, xs = rows[0]
        print(f"k = {k}: {len(rows)} non-minimal allowed fluxes in the box; smallest quark "
              f"bound N - z >= {lb} at [{f}] with x = {xs}")
        print("   lowest bounds:", [str(r[0]) for r in rows[:8]])
        worst = None
        for lb, f, _ in rows:
            if lb >= THRESHOLD:
                worst = lb if worst is None else min(worst, lb)
                continue
            m = tuple(Fraction(v) for v in _flux_values(f))
            clb, gens = constrained_bound(k, m, mults)
            print(f"   [{f}]: {lb} without the anomaly; with SU(3)^2 X, N - z >= {clb} "
                  f"at (x_Q, x_u, x_d) per generation = {gens}")
            if clb < THRESHOLD and m[0] == 0:
                clb += 3 * k
                print(f"      m_L = 0, adding the unpaired leptons: N - z >= {clb}")
            worst = clb if worst is None else min(worst, clb)
        worst_all = worst if worst_all is None else min(worst_all, worst)
    print()
    if worst_all >= THRESHOLD:
        print(f"every non-minimal sector with nonzero X flux has N - z >= {THRESHOLD} for every W, so no boundary "
              f"with Delta <= 2 there has g^2 <= 8")
    else:
        print(f"the quark bound falls to {worst_all} somewhere: not enough on its own")
    print()
    zero_flux(mono)
    print()
    charge_three()


def charge_three():
    """The charge-three Standard Model monopole of Ohmori, Watanabe, Wei and
    Zheng (arXiv:2610.31737): one generation at m_X = 1/2, m_L = 1/2 and no
    colour flux, its movers and its Brandt-Neri stability."""
    from collections import Counter
    mono1 = make_monopole(SIXY3[:5], 1, WITHOUT_Y)
    flux = {"X": Fraction(1, 2), "T3L": Fraction(1, 2), "T3c": Fraction(0), "T8c": Fraction(0)}
    red = mono1.reduce(flux)
    qs = Counter()
    for i, c in enumerate(mono1.comps):
        q = sum(flux[g] * mono1.charges[g][i] for g in WITHOUT_Y)
        if q:
            qs[(c.multiplet, str(q))] += 1
    print(f"charge-three monopole (m_X, m_L) = (1/2, 1/2), one generation: allowed "
          f"{is_allowed(mono1, flux)}, Brandt-Neri stable {brandt_neri_stable(flux)}, "
          f"{red.n_in} in- and {red.n_out} out-movers; components (species, q): {dict(qs)}")


def zero_flux(mono, box=4, wmax=2):
    """The sectors with m_X = 0: their stability, and the classes that reach
    Delta = 2, g^2 = 8 at the coroot m_L = 1."""
    allowed, stable = 0, []
    for mL, mc, m8 in product([Fraction(n, 2) for n in range(-2 * box, 2 * box + 1)],
                              [Fraction(n, 6) for n in range(-6 * box, 6 * box + 1)],
                              [Fraction(n, 6) for n in range(-6 * box, 6 * box + 1)]):
        flux = {"X": Fraction(0), "T3L": mL, "T3c": mc, "T8c": m8}
        if not is_allowed(mono, flux):
            continue
        allowed += 1
        if brandt_neri_stable(flux):
            stable.append((mL, mc, m8))
    print(f"m_X = 0: {allowed} allowed fluxes with non-abelian fluxes up to {box}; "
          f"Brandt-Neri stable: {[tuple(map(str, f)) for f in stable]}")
    coroot = {"X": Fraction(0), "T3L": Fraction(1), "T3c": Fraction(0), "T8c": Fraction(0)}
    classes = {}
    for x in z6_family(wmax):
        classes.setdefault(relabel_class(x), x)
    ties, counts = 0, set()
    for x in classes.values():
        Q, Qbar = make_monopole(x, 3, WITHOUT_Y).reduce(coroot).charge_rows()
        counts.add(len(Q[0]))
        if marginal_g2_lower_bound(Q, Qbar) <= 8:
            r = gapping_le2(Q, Qbar, minimise=True)
            ties += r.status == "found" and r.g2 <= 8
    print(f"at the coroot m_L = 1: N = {sorted(counts)} over the {len(classes)} classes with "
          f"|W_i| <= {wmax}; {ties} reach Delta = 2, g^2 = 8: these sectors must be excluded")


def _flux_values(f):
    """(m_L, m_c, m_8) from fmt_flux output."""
    vals = {"T3L": "0", "T3c": "0", "T8c": "0"}
    for part in f.split(", "):
        g, v = part.split("=")
        if g in vals:
            vals[g] = v
    return [Fraction(vals[g]) for g in NONABELIAN]


if __name__ == "__main__":
    main()
