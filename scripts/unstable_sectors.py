"""Three-generation cores at the non-minimal sectors.

The theorem compares the locked assignments X = 6Y + 6W at their minimal
monopoles: X flux 1/6 and Brandt-Neri stable, the Weyl images of m_Y. Every
other sector with X flux 1/6 has some W boson or gluon with |q| >= 2. This
script checks that none of those sectors gives any locked class a core that
reaches 6Y's, Delta <= 2 with g^2 <= 8. With --mx k it does the same for every
allowed sector with X flux k/6, stable or not, which covers the monopoles of
larger magnetic charge that completeness puts in the spectrum.

At X flux k/6 the effective charges are k x/6 + (non-abelian part), and
x/6 = Y + W with W integral, so the allowed non-abelian fluxes are the same
for every locked class. They are enumerated once, with m_L in (1/2)Z and
(m_c, m_8) in (1/6)Z inside the box |m| <= --box, and reduced modulo the Weyl
group (m_L -> -m_L, and permutations of the three triplet eigenvalues
m_c t_c + m_8 t_8). For every class and every unstable flux the script
computes N, the number z of opposite-charge pairs and the bound
g^2 >= 2^ceil((N - z)/4) at Delta <= 2 (monobound/gap2.py); only where this
bound is at most 8 does it run the exact Delta <= 2 test with the smallest g^2.

Rows go to results/unstable_sectors_w<wmax>_b<box>.tsv (k = 1) or
results/sectors_mx<k>_w<wmax>_b<box>.tsv, and the summary prints, per flux,
the smallest N - z over all classes.

    python3 scripts/unstable_sectors.py [--mx 1] [--wmax 2] [--box 2] [--jobs 12]
                                        [--max-nodes N]
"""

import argparse
import sys
import time
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.atlas_sm import z6_family
from monobound.flux import is_allowed, make_monopole
from monobound.gap2 import gapping_le2, marginal_g2_lower_bound
from monobound.pool import run_tasks
from monobound.quotient import brandt_neri_stable
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, WITHOUT_Y, relabel_class

TRIPLET = [(1, 1), (-1, 1), (0, -2)]


def weyl_key(m2, m3, m8):
    eig = tuple(sorted(m3 * a + m8 * b for a, b in TRIPLET))
    return (abs(m2), eig)


def unstable_fluxes(box, k=1):
    """One representative per Weyl class of the allowed fluxes with X flux k/6
    inside the box, as {generator: flux}; for k = 1 only the unstable ones,
    since the stable ones are the minimal sectors."""
    m_x = Fraction(k, 6)
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    halves = [Fraction(k, 2) for k in range(-2 * box, 2 * box + 1)]
    sixths = [Fraction(k, 6) for k in range(-6 * box, 6 * box + 1)]
    reps = {}
    for m2, m3, m8 in product(halves, sixths, sixths):
        flux = {"X": m_x, "T3L": m2, "T3c": m3, "T8c": m8}
        if (k == 1 and brandt_neri_stable(flux)) or not is_allowed(mono, flux):
            continue
        key = weyl_key(m2, m3, m8)
        if key not in reps or (abs(m2), abs(m3), abs(m8)) < tuple(abs(v) for v in
                                                                  (reps[key]["T3L"], reps[key]["T3c"], reps[key]["T8c"])):
            reps[key] = flux
    return sorted(reps.values(), key=lambda f: (abs(f["T3L"]) + abs(f["T3c"]) + abs(f["T8c"]),
                                                f["T3L"], f["T3c"], f["T8c"]))


def run(x, fluxes, max_nodes):
    """For one class: (N, N - z, bound, status, g2) at every flux."""
    mono = make_monopole(x, 3, WITHOUT_Y)
    rows = []
    for flux in fluxes:
        red = mono.reduce(flux)
        Q, Qbar = red.charge_rows()
        N = red.n_in
        lb = marginal_g2_lower_bound(Q, Qbar)
        # recover N - z from the bound's ingredients
        r = len(Q)
        ins, outs = {}, {}
        for i in range(N):
            c = tuple(Q[a][i] for a in range(r))
            ins[c] = ins.get(c, 0) + 1
        for j in range(N):
            c = tuple(Qbar[a][j] for a in range(r))
            outs[c] = outs.get(c, 0) + 1
        z = sum(min(n, outs.get(tuple(-v for v in c), 0)) for c, n in ins.items())
        status, g2 = "bound", None
        if lb <= 8:
            res = gapping_le2(Q, Qbar, max_nodes=max_nodes, minimise=True)
            status, g2 = res.status, res.g2
        rows.append((fmt_flux(flux), N, N - z, lb, status, g2))
    return x, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mx", type=int, default=1, help="X flux in units of 1/6")
    ap.add_argument("--wmax", type=int, default=2)
    ap.add_argument("--box", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--max-nodes", type=int, default=10**8)
    a = ap.parse_args()

    t0 = time.time()
    fluxes = unstable_fluxes(a.box, a.mx)
    what = "unstable fluxes" if a.mx == 1 else "fluxes"
    print(f"{len(fluxes)} Weyl classes of allowed {what} with X flux {a.mx}/6 and "
          f"|m| <= {a.box} ({time.time() - t0:.0f}s)", flush=True)
    classes = {}
    for x in z6_family(a.wmax):
        classes.setdefault(relabel_class(x), x)
    print(f"{len(classes)} locked classes with |W| <= {a.wmax}", flush=True)

    name = (f"unstable_sectors_w{a.wmax}_b{a.box}" if a.mx == 1
            else f"sectors_mx{a.mx}_w{a.wmax}_b{a.box}")
    OUT = ROOT / "results" / f"{name}.tsv"
    OUT.parent.mkdir(exist_ok=True)
    worst = {}
    hits = []
    with open(OUT, "w") as fh:
        fh.write("class\tx\tflux\tN\tN_minus_z\tg2_lower_bound\tstatus\tg2\n")

        def record(args, status, value):
            if status != "ok":
                fh.write(f"?\t{args[0]}\t?\t?\t?\t?\t{status}\t\n")
                fh.flush()
                hits.append((args[0], status))
                return
            x, rows = value
            c = relabel_class(x)
            for flux, N, nz, lb, st, g2 in rows:
                fh.write(f"{c}\t{x}\t{flux}\t{N}\t{nz}\t{lb}\t{st}\t{g2}\n")
                worst[flux] = min(worst.get(flux, 10**9), nz)
                if st == "open" or (st == "found" and g2 is not None and g2 <= 8):
                    hits.append((c, flux, N, st, g2))
            fh.flush()

        run_tasks(run, [(x, fluxes, a.max_nodes) for x in classes.values()], a.jobs, None, record)

    print(f"\nresults in {OUT} ({time.time() - t0:.0f}s)")
    print("smallest N - z over all classes, per flux:")
    for flux in sorted(worst, key=lambda f: worst[f]):
        print(f"  [{flux}]  {worst[flux]}")
    if hits:
        print("sectors with Delta <= 2 and g^2 <= 8, or undecided:")
        for h in hits:
            print("  ", h)
    else:
        print(f"no sector with X flux {a.mx}/6 here gives any locked class a boundary with "
              "Delta <= 2 and g^2 <= 8")


if __name__ == "__main__":
    main()
