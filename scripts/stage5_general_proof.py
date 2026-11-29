"""Checks for the general-W proof that 6Y is the unique Z6-locked three-generation
assignment with the cheapest marginally gapped monopole core.

The proof (README, "Three generations: general W") rests on

  (1) N - z >= A/2 + n1 + B/4 + |sigma| >= 12, where at the Z6 monopole
      A = sum |x_Q|, n1 = #{x_Q = 1}, B = sum |x| over the six antitriplets,
      sigma = sum x_Q; derived from the mover counts and the linear anomaly
      conditions alone;
  (2) equality only for 6Y and the families
        F_v: Q = (1,1,1), antitriplets as 6Y, L = (-9, v, -v), e = (0, 6, 12),
        G_v: Q = (1,1,-5), antitriplets (-4,2,2,2,2,2), L = (9, v, -v), e = (-6,-6,-6),
      v = 3, 9, 15, ...;
  (3) once opposite-charge pairs are removed, F_v and G_v have the same movers
      for every v, and these cannot be split into three blocks of four in- and
      four out-movers each satisfying the block anomaly conditions
      sum_in x^2 = sum_out x^2, sum_in t^2 = sum_out t^2, sum_in x t = sum_out x t
      (t = 2 T^3_L), which every Callan-Rubakov block of a g^2 = 8 core obeys.

This script checks (1) and (2) on every locked class with |W_i| <= --wmax,
solves the cubic condition at equality for every W (the unpaired lepton
charges form finitely many sets, and pairs +-v drop out),
checks (3) for v up to --vmax by searching all splittings of the unpaired
movers into three such blocks, and confirms with the Delta <= 2 test that F_3
and G_3 have no marginally gapped core at all.

    python3 scripts/stage5_general_proof.py [--wmax 2] [--vmax 51]
"""

import argparse
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound import anomaly
from monobound.atlas_sm import z6_family
from monobound.flux import make_monopole
from monobound.gap2 import gapping_le2
from stage5_three_gen import WITHOUT_Y, relabel_class

Z6 = {"X": Fraction(1, 6), "T3L": Fraction(1, 2), "T3c": Fraction(0), "T8c": Fraction(1, 3)}


def movers(x):
    Q, Qbar = make_monopole(x, 3, WITHOUT_Y).reduce(Z6).charge_rows()
    return Counter(zip(*Q)), Counter(zip(*Qbar))


def unpaired(x):
    """Multisets of in- and out-mover charges left after a maximum matching of
    opposite-charge pairs, and N, z."""
    ins, outs = movers(x)
    N = sum(ins.values())
    left_in, left_out = Counter(ins), Counter(outs)
    z = 0
    for c in list(ins):
        oc = tuple(-v for v in c)
        k = min(left_in[c], left_out.get(oc, 0))
        if k:
            z += k
            left_in[c] -= k
            left_out[oc] -= k
    return +left_in, +left_out, N, z


def rhs(cls):
    Qs, abar = cls[0], cls[1]
    sigma = sum(Qs)
    return (Fraction(sum(abs(v) for v in Qs), 2) + sum(1 for v in Qs if v == 1)
            + Fraction(sum(abs(v) for v in abar), 4) + abs(sigma))


def build(Q, ud, L, e):
    """A length-15 vector from per-species triples (ud: six antitriplet values)."""
    x = []
    for g in range(3):
        x += [Q[g], ud[g], ud[g + 3], L[g], e[g]]
    return tuple(x)


SIXY = build((1, 1, 1), (-4, -4, -4, 2, 2, 2), (-3, -3, -3), (6, 6, 6))


def F(v):
    return build((1, 1, 1), (-4, -4, -4, 2, 2, 2), (-9, v, -v), (0, 6, 12))


def G(v):
    return build((1, 1, -5), (-4, 2, 2, 2, 2, 2), (9, v, -v), (-6, -6, -6))


def block_splittings(left_in, left_out):
    """Splittings of the unpaired movers into three blocks of 4 + 4 obeying the
    block conditions on (x^2, t^2, x t), with x and t the first two charges."""
    def key(c):
        x, t = c[0], c[1]
        return (x * x, t * t, x * t)

    ins = sorted(left_in.elements())
    outs = sorted(left_out.elements())

    def multisets(pool, k):
        pool = Counter(pool)
        items = sorted(pool)
        out = []

        def rec(i, left, cur):
            if left == 0:
                out.append(tuple(cur))
                return
            if i == len(items):
                return
            c = items[i]
            for n in range(min(pool[c], left), -1, -1):
                rec(i + 1, left - n, cur + [c] * n)

        rec(0, k, [])
        return out

    def total(ms):
        return tuple(sum(key(c)[j] for c in ms) for j in range(3))

    def split(ins, outs, blocks):
        if not ins:
            return 1 if not outs else 0
        first = ins[0]
        count = 0
        for bi in multisets(ins, 4):
            if first not in bi:
                continue
            for bo in multisets(outs, 4):
                if total(bi) == total(bo):
                    ri = list((Counter(ins) - Counter(bi)).elements())
                    ro = list((Counter(outs) - Counter(bo)).elements())
                    count += split(sorted(ri), sorted(ro), blocks + 1)
        return count

    return split(ins, outs, 0)


def denominator_two_rows(x):
    """Out-movers of x whose charges are neither minus those of an in-mover nor
    half a signed sum of the charges of four in-movers. By the block lemma every
    row of R is one of these two kinds when Delta <= 2, so any such out-mover
    rules out a boundary with Delta <= 2."""
    from itertools import combinations_with_replacement, product
    ins, outs = movers(x)
    cs = list(ins)
    bad = []
    for t in outs:
        if tuple(-v for v in t) in ins:
            continue
        hit = False
        for combo in combinations_with_replacement(range(len(cs)), 4):
            if any(combo.count(i) > ins[cs[i]] for i in set(combo)):
                continue
            for sg in product((1, -1), repeat=4):
                if all(sum(sg[k] * cs[combo[k]][j] for k in range(4)) == 2 * t[j] for j in range(len(t))):
                    hit = True
                    break
            if hit:
                break
        if not hit:
            bad.append(t)
    return bad


def anomaly_free(x):
    c = anomaly.coefficients(x, 3)
    return all(c[k] == 0 for k in ("X^3", "X grav", "X SU2^2", "X SU3^2"))


def tight_sets(total, residue, size):
    """Multisets of `size` charges, each = residue mod 6 and of the sign of
    `total` (zero allowed), summing to `total`: the unpaired copies when the
    lepton bound |sum x|/6 or /12 is attained. Finite, since the signs agree."""
    sgn = 1 if total > 0 else -1
    vals = [v for v in range(0, abs(total) + 1) if (sgn * v - residue) % 6 == 0]
    out = set()

    def rec(k, left, lo, cur):
        if k == 0:
            if left == 0:
                out.add(tuple(sgn * v for v in cur))
            return
        for v in vals:
            if v >= lo and v <= left:
                rec(k - 1, left - v, v, cur + [v])

    rec(size, abs(total), 0, [])
    return sorted(out)


def equality_cubic():
    """The cubic condition at equality. With the quarks at their unique
    minimisers, 2 sum x_L^3 + sum x_e^3 is fixed (486 for sigma = 3, 810 for
    sigma = -3). Pairs +-v contribute nothing to it or to the sums, so only the
    unpaired copies matter, and those form finitely many tight sets: one or
    three doublets with sum -3 sigma, one or three singlets with sum 6 sigma."""
    quarks = {3: ((1, 1, 1), (-4, -4, -4, 2, 2, 2)), -3: ((1, 1, -5), (-4, 2, 2, 2, 2, 2))}
    for sigma, (xq, xa) in quarks.items():
        need = -(6 * sum(q ** 3 for q in xq) + 3 * sum(a ** 3 for a in xa))
        ls = [t for n in (1, 3) for t in tight_sets(-3 * sigma, 3, n)]
        es = [t for n in (1, 3) for t in tight_sets(6 * sigma, 0, n)]
        cl = sorted({2 * sum(v ** 3 for v in t) for t in ls})
        ce = sorted({sum(v ** 3 for v in t) for t in es})
        sols = [(t, u) for t in ls for u in es if 2 * sum(v ** 3 for v in t) + sum(v ** 3 for v in u) == need]
        print(f"sigma = {sigma}: 2 sum x_L^3 + sum x_e^3 = {need}; unpaired doublets {ls} give {cl}, "
              f"unpaired singlets {es} give {ce}; solutions (unpaired L, unpaired e^c): {sols}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmax", type=int, default=2)
    ap.add_argument("--vmax", type=int, default=51)
    a = ap.parse_args()

    classes = {}
    for x in z6_family(a.wmax):
        classes.setdefault(relabel_class(x), x)
    equality = []
    for cls, x in classes.items():
        _, _, N, z = unpaired(x)
        assert N - z >= rhs(cls) >= 12, (cls, N - z, rhs(cls))
        if N - z == 12:
            equality.append(cls)
    print(f"(1) N - z >= bound >= 12 on all {len(classes)} classes with |W| <= {a.wmax}")

    expected = {relabel_class(SIXY)}
    for v in range(3, a.vmax + 1, 6):
        for fam in (F, G):
            x = fam(v)
            if max(abs(c) for c in x) <= 6 * a.wmax + 12:
                expected.add(relabel_class(x))
    found = set(equality)
    in_range = {c for c in expected if c in classes}
    assert found == in_range, (found ^ in_range)
    print(f"(2) classes with N - z = 12: 6Y and the members of F_v, G_v in range: {sorted(found)}")
    equality_cubic()

    for fam, name in ((F, "F"), (G, "G")):
        base = unpaired(fam(3))[:2]
        for v in range(3, a.vmax + 1, 6):
            x = fam(v)
            assert anomaly_free(x), (name, v)
            li, lo, N, z = unpaired(x)
            assert N - z == 12 and (li, lo) == base, (name, v)
        assert block_splittings(*base) == 0, name
        Q, Qbar = make_monopole(fam(3), 3, WITHOUT_Y).reduce(Z6).charge_rows()
        res = gapping_le2(Q, Qbar)
        assert res.status == "none", (name, res.status)
        print(f"(3) {name}_v for v = 3..{a.vmax}: anomaly-free, N - z = 12, the same unpaired movers, "
              f"which admit no splitting into three anomaly-free 4+4 blocks; {name}_3 has Delta > 2")
    bad = denominator_two_rows(F(3))
    assert bad and all(t[0] == -9 for t in bad), bad
    print(f"(4) F_3, tied with 6Y on g: out-movers {sorted(bad)} admit no row of denominator two, so Delta > 2")
    # the block search does find 6Y's own three Callan-Rubakov blocks
    assert block_splittings(*unpaired(SIXY)[:2]) > 0
    print("(3) the same search finds the three Callan-Rubakov blocks of 6Y")
    print("all checks passed")


if __name__ == "__main__":
    main()
