"""Plain charge minimality in the Z6-locked family, for all W.

The locked assignments are X = 6Y + 6W, three generations, W integral and
anomaly-free (scripts/stage5_gap2.py). Up to the overall sign of X, locking to
the full centre Z6 fixes every charge modulo 6:

    x_Q = 1,  x_u = x_d = 2,  x_L = 3,  x_e = 0   (mod 6),

so each charge has a smallest possible size m_s: |x_Q| >= 1, |x_u|, |x_d| >= 2,
|x_L| >= 3, |x_e| >= 0.

This script asks whether 6Y is the unique minimum of a plain size of the
charges, with no reference to monopoles. The sizes are

    sum|x|      sum over the 15 charges of |x|
    sum d|x|    the same weighted by the multiplet dimension d (6, 3, 3, 2, 1)
    sum d x^2   the dimension-weighted sum of squares
    max|x|      the largest |x|

Each is a sum (or maximum) over charges of w_s phi(|x|) with phi increasing.
Let B be its value at 6Y. A class can tie or beat 6Y only if its size is at
most B. Every other charge contributes at least its floor w_s phi(m_s), so a
single charge of species s obeys

    w_s phi(|x|) <= B - F + w_s phi(m_s),   F = 3 sum_s w_s phi(m_s),

(for max|x|, simply |x| <= B). This bounds every charge, so only finitely many
classes can compete, and enumerating them settles the question for all W.

The enumeration lists the generations (x_Q, x_u, x_d, x_L, x_e) inside the box,
with their four anomaly terms (SU(3)^2 X, SU(2)^2 X, grav^2 X, X^3) and their
size, and joins three of them by meet-in-the-middle: generations are sorted by
size, t1 <= t2 <= t3, and t3 is looked up from the anomaly terms of t1 and t2.
Sizes are bounded at every step, so the search never leaves the region where a
class could still reach B. Classes are reduced modulo permutations of the
generations and of the six antitriplets u^c, d^c (scripts/stage5_three_gen.py),
and only primitive X are counted.

Rows go to results/charge_minimality.tsv: one per size and per class with size
at most B.

    python3 scripts/charge_minimality.py [--size all|sum|dsum|dsq|max]
"""

import argparse
import sys
import time
from itertools import product
from math import gcd, isqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stage5_three_gen import SIXY3, relabel_class

# species order (Q, u^c, d^c, L, e^c)
DIMS = [(3, 2), (3, 1), (3, 1), (1, 2), (1, 1)]
D = [a * b for a, b in DIMS]
RES = [1, 2, 2, 3, 0]           # x mod 6 under Z6 locking, x_Q = 1 mod 6
FLOOR = [1, 2, 2, 3, 0]         # smallest |x| with that residue

SIZES = {
    # name: (per-charge weight, phi, combine)
    "sum": ([1] * 5, lambda t: t, "sum"),
    "dsum": (D, lambda t: t, "sum"),
    "dsq": (D, lambda t: t * t, "sum"),   # phi(t) = t^2
    "max": ([1] * 5, lambda t: t, "max"),
}
LABEL = {"sum": "sum|x|", "dsum": "sum d|x|", "dsq": "sum d x^2", "max": "max|x|"}


def anomaly(t):
    su3 = su2 = grav = cube = 0
    for (d3, d2), q in zip(DIMS, t):
        if d3 > 1:
            su3 += d2 * q
        if d2 > 1:
            su2 += d3 * q
        grav += d3 * d2 * q
        cube += d3 * d2 * q ** 3
    return (su3, su2, grav, cube)


def gen_size(t, w, phi, combine):
    vals = [ws * phi(abs(q)) for ws, q in zip(w, t)]
    return max(vals) if combine == "max" else sum(vals)


def box(name, bound=None):
    """The size B of 6Y (or `bound`, if given) and the largest |x| allowed for
    each species by size <= B."""
    w, phi, combine = SIZES[name]
    if combine == "max":
        B = max(abs(q) for q in SIXY3) if bound is None else bound
        return B, [B] * 5
    B = 3 * gen_size(SIXY3[:5], w, phi, combine) if bound is None else bound
    F = 3 * sum(ws * phi(m) for ws, m in zip(w, FLOOR))
    caps = []
    for ws, m in zip(w, FLOOR):
        room = B - F + ws * phi(m)          # w_s phi(|x|) <= room
        if ws == 0:
            raise ValueError("zero weight leaves the charge unbounded")
        lim = room // ws
        caps.append(isqrt(lim) if name == "dsq" else lim)
    return B, caps


def values(res, cap):
    return [q for q in range(-cap, cap + 1) if q % 6 == res]


def competitors(name, bound=None):
    """Primitive anomaly-free locked classes whose size is at most 6Y's (or at
    most `bound`)."""
    w, phi, combine = SIZES[name]
    B, caps = box(name, bound)
    gens = []
    for t in product(*(values(r, c) for r, c in zip(RES, caps))):
        s = gen_size(t, w, phi, combine)
        if s <= B:
            gens.append((s, t))
    gens.sort()
    by = {}
    for idx, (s, t) in enumerate(gens):
        by.setdefault(anomaly(t), []).append(idx)

    def total(a, b, c):
        return max(a, b, c) if combine == "max" else a + b + c

    found = {}
    n = len(gens)
    for i in range(n):
        s1, t1 = gens[i]
        if total(s1, s1, s1) > B:
            break
        a1 = anomaly(t1)
        for j in range(i, n):
            s2, t2 = gens[j]
            if total(s1, s2, s2) > B:
                break
            a2 = anomaly(t2)
            need = tuple(-(u + v) for u, v in zip(a1, a2))
            for k in by.get(need, ()):
                if k < j:
                    continue
                s3, t3 = gens[k]
                size = total(s1, s2, s3)
                if size > B:
                    continue
                x = t1 + t2 + t3
                g = 0
                for c in x:
                    g = gcd(g, c)
                if g != 1:
                    continue
                key = relabel_class(x)
                if key not in found or x < found[key][1]:
                    found[key] = (size, x)
    return B, caps, len(gens), sorted(found.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["all"] + list(SIZES), default="all")
    a = ap.parse_args()
    names = list(SIZES) if a.size == "all" else [a.size]

    OUT = ROOT / "results" / "charge_minimality.tsv"
    OUT.parent.mkdir(exist_ok=True)
    key6y = relabel_class(SIXY3)
    with open(OUT, "w") as fh:
        fh.write("size\tvalue_6Y\tbox_Q_u_d_L_e\tclass\tx\tvalue\tis_6Y\n")
        for name in names:
            t0 = time.time()
            B, caps, ngens, rows = competitors(name)
            others = [r for r in rows if relabel_class(r[1]) != key6y]
            for size, x in rows:
                fh.write(f"{LABEL[name]}\t{B}\t{tuple(caps)}\t{relabel_class(x)}\t{x}\t{size}\t"
                         f"{relabel_class(x) == key6y}\n")
            fh.flush()
            verdict = ("6Y is the unique minimum for all W" if not others and rows
                       else f"{len(others)} other classes with size <= {B}")
            print(f"{LABEL[name]:10s} 6Y = {B}, box |x| <= {tuple(caps)} (Q, u, d, L, e), "
                  f"{ngens} generations, {len(rows)} classes <= {B}: {verdict} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            for size, x in others:
                print(f"    {size}  {x}")
    print(f"results in {OUT}")


if __name__ == "__main__":
    main()
