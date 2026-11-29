"""Brandt-Neri stability of the minimal monopole sectors.

A sector is stable when every W boson and gluon has |q| <= 1
(monobound/quotient.py). This script

  1. lists, for one generation of the observed hypercharge with the Z6
     quotient, every flux with m = 1/6 and non-abelian fluxes in [-2, 2] that
     is allowed and stable, showing that they are exactly the colour Weyl
     images of m_Y;
  2. marks each sector of results/stage3_quotients.tsv as stable or not and
     gives, per assignment and global form, the smallest g^2 and Delta over
     the stable minimal sectors (results/stability_quotients.tsv);
  3. marks the sectors used in results/stage5_*.tsv and
     results/locking_partial_*.tsv, so that every quoted three-generation and
     partial-locking result can be seen to come from a stable sector.

    python3 scripts/stability.py
"""

import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monobound.flux import is_allowed, make_monopole
from monobound.quotient import admitted, brandt_neri_stable

SIXY = (1, -4, 2, -3, 6)


def parse_flux(text):
    flux = {}
    for part in text.split(","):
        k, v = part.strip().split("=")
        flux[k] = Fraction(v)
    return flux


def stable_text(text):
    return brandt_neri_stable(parse_flux(text))


def main():
    mono = make_monopole(SIXY, 1, None)
    G = mono.generators
    along = [g for g in G if g not in ("T3L", "T3c", "T8c")][0]
    grid = [Fraction(n, 6) for n in range(-12, 13)]
    found = []
    for m2, m3, m8 in product(grid, repeat=3):
        flux = {along: Fraction(1, 6), "T3L": m2, "T3c": m3, "T8c": m8}
        if is_allowed(mono, flux) and admitted(flux, "Z6") and brandt_neri_stable(flux):
            found.append((m2, m3, m8))
    print(f"(1) stable allowed fluxes of 6Y with m = 1/6 (T3L, T3c, T8c): "
          f"{[tuple(str(v) for v in f) for f in found]}")

    rows = open(ROOT / "results" / "stage3_quotients.tsv").read().splitlines()
    head = rows[0].split("\t")
    idx = {k: i for i, k in enumerate(head)}
    best = {}
    with open(ROOT / "results" / "stability_quotients.tsv", "w") as fh:
        fh.write("label\tquotient\tflux\tN\tstable\tg2\tg2_lower\tdelta\n")
        for line in rows[1:]:
            c = line.split("\t")
            st = stable_text(c[idx["flux"]])
            fh.write("\t".join([c[idx["label"]], c[idx["quotient"]], c[idx["flux"]], c[idx["N"]],
                                str(st), c[idx["g2"]], c[idx["g2_lower"]], c[idx["delta"]]]) + "\n")
            if st:
                key = (c[idx["label"]], c[idx["quotient"]])
                best.setdefault(key, []).append((c[idx["g2"]], c[idx["g2_lower"]], c[idx["delta"]], c[idx["N"]]))
    print("(2) stable minimal sectors, one generation (g2, g2_lower, delta, N):")
    for key, v in best.items():
        print("   ", key, v)

    for f in sorted((ROOT / "results").glob("stage5_*.tsv")) + \
            sorted((ROOT / "results").glob("locking_partial_*.tsv")):
        lines = open(f).read().splitlines()
        if not lines or "flux" not in lines[0].split("\t"):
            continue
        k = lines[0].split("\t").index("flux")
        fluxes = {l.split("\t")[k] for l in lines[1:] if len(l.split("\t")) > k and "=" in l.split("\t")[k]}
        print(f"(3) {f.name}: " + "; ".join(f"[{x}] {'stable' if stable_text(x) else 'UNSTABLE'}"
                                            for x in sorted(fluxes)))


if __name__ == "__main__":
    main()
