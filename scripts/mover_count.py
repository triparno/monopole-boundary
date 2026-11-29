"""The number of chiral modes at the minimal monopole, and what separates 6Y
from F3 without ranking Delta first.

N, the number of in-movers (equal to the number of out-movers), is the
central charge of the two-dimensional theory at the core. For every
Z6-locked three-generation class X = 6Y + 6W, at its minimal monopoles,

    N >= N - z >= 12,

and N - z = 12 only for 6Y and the families F_v, G_v (scripts/stage5_general_proof.py).
In F_v and G_v the lepton doublets of charge v and -v give |v|/3 in- and
out-movers of opposite charges, which pair, so z >= |v|/3 >= 1 and N >= 13.
Hence 6Y is the unique class with N = 12, for every W. This script checks it
on the classes with |W| <= 2, and prints for 6Y and F3 the quantities that
separate them: N and z, the sizes of the charges, and, given a Higgs doublet
of charge x = 3, the electric charges of the leptons. It also prints the
one-generation counts in the faithful forms, 4 for 6Y and 3 for MRW, where
counting and the boundary measures disagree.

It also checks two identities used in the letter. At the minimal monopole
N = sum d|x|/12 + n_1, with d the dimension of the multiplet and n_1 the
number of copies of Q with x = 1, so N is a weighted size of the charges.
Every pair counted by z is a gauge-invariant mass term (L_i L_j or e_i e_j
with opposite charges), so z = 0 for assignments without one.

Rows go to results/mover_count.tsv.

    python3 scripts/mover_count.py
"""

import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.atlas_sm import z6_family
from monobound.flux import make_monopole
from monobound.quotient import brandt_neri_stable, minimal_sectors
from monobound.sm import NAMED
from stage5_three_gen import SIXY3, WITHOUT_Y, relabel_class, sectors

F3 = (1, -4, -4, -9, 0, 1, -4, 2, -3, 6, 1, 2, 2, 3, 12)
DIM = [6, 3, 3, 2, 1]


def n_and_z(x):
    """(N, z) at each minimal sector."""
    mono = make_monopole(x, 3, WITHOUT_Y)
    _, secs = sectors(x)
    out = []
    for f in secs:
        Q, Qbar = mono.reduce(f).charge_rows()
        N = len(Q[0])
        ins = Counter(tuple(r[i] for r in Q) for i in range(N))
        outs = Counter(tuple(r[j] for r in Qbar) for j in range(N))
        z = sum(min(n, outs.get(tuple(-v for v in c), 0)) for c, n in ins.items())
        out.append((N, z))
    return out


def weighted_size(x):
    """sum d|x| / 12 + n_1, with d the dimension of the multiplet and n_1 the
    number of copies of Q with x = 1; equal to N at the minimal monopole."""
    return Fraction(sum(DIM[i % 5] * abs(v) for i, v in enumerate(x)), 12) + sum(
        1 for i in range(0, 15, 5) if x[i] == 1)


def mass_terms(x):
    """Gauge-invariant fermion bilinears: L_i L_j with x_i + x_j = 0 (i != j)
    and e_i e_j with x_i + x_j = 0 (i = j allowed). No quark bilinear is a
    colour singlet, and a single doublet has no Majorana mass."""
    xl, xe = x[3::5], x[4::5]
    return ([("L", i, j) for i in range(3) for j in range(i + 1, 3) if xl[i] + xl[j] == 0]
            + [("e", i, j) for i in range(3) for j in range(i, 3) if xe[i] + xe[j] == 0])


def sizes(x):
    return {"sum|x|": sum(map(abs, x)),
            "sum d|x|": sum(DIM[i % 5] * abs(c) for i, c in enumerate(x)),
            "sum d x^2": sum(DIM[i % 5] * c * c for i, c in enumerate(x)),
            "max|x|": max(map(abs, x))}


def lepton_charges(x):
    """Electric charges Q = x/6 + T3 of the leptons, for a Higgs with x = 3."""
    L = [(Fraction(x[5 * g + 3], 6) + Fraction(1, 2), Fraction(x[5 * g + 3], 6) - Fraction(1, 2))
         for g in range(3)]
    e = [Fraction(x[5 * g + 4], 6) for g in range(3)]
    return L, e


def main():
    cls = {}
    for x in z6_family(2):
        cls.setdefault(relabel_class(x), x)
    rows = sorted((min(n for n, _ in n_and_z(x)), relabel_class(x), x) for x in cls.values())
    OUT = ROOT / "results" / "mover_count.tsv"
    with open(OUT, "w") as fh:
        fh.write("class\tx\tN\n")
        for n, c, x in rows:
            fh.write(f"{c}\t{x}\t{n}\n")
    ident = all(n == weighted_size(x) for x in cls.values() for n, _ in n_and_z(x))
    print(f"N = sum d|x|/12 + n_1 at every minimal sector of every class: {ident}")
    paired = [x for x in cls.values() if any(z for _, z in n_and_z(x))]
    print(f"classes with z > 0: {len(paired)}; every one has a gauge-invariant mass term: "
          f"{all(mass_terms(x) for x in paired)}")
    chiral = sorted(r[0] for r in rows if not mass_terms(r[2]))
    print(f"classes with no gauge-invariant mass term: {len(chiral)}; smallest N: {chiral[:4]}")
    key6y = relabel_class(SIXY3)
    unique = rows[0][1] == key6y and rows[1][0] > rows[0][0]
    print(f"{len(rows)} locked classes with |W| <= 2; smallest N: {[r[0] for r in rows[:8]]}")
    print(f"6Y is the unique class with the smallest N = {rows[0][0]}: {unique}")
    for name, x in (("6Y", SIXY3), ("F3", F3)):
        L, e = lepton_charges(x)
        print(f"{name}: (N, z) per sector {n_and_z(x)}; sizes {sizes(x)}")
        print(f"    with a Higgs of x = 3, lepton charges: L {[tuple(map(str, p)) for p in L]}, "
              f"e^c {[str(q) for q in e]}")
    for name in ("6Y", "MRW"):
        mono = make_monopole(NAMED[name], 1, WITHOUT_Y)
        quot = "Z6" if name == "6Y" else "1"
        _, secs = minimal_sectors(mono, "X", quot)
        stable = [mono.reduce(f).n_in for f in secs if brandt_neri_stable(f)]
        print(f"one generation, {name} in its faithful form ({quot}): N = {stable} "
              f"at the minimal stable monopole")
    print(f"results in {OUT}")


if __name__ == "__main__":
    main()
