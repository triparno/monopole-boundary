"""How 6Y's core boundaries sit with respect to the three generations.

The argument that a boundary flow cannot take 6Y's Delta = 2, g^2 = 8
boundary to one of its g^2 = 6 boundaries uses four facts, each checked here
at both minimal sectors of 6Y.

1. One generation. Every boundary of a single generation of 6Y at the same
   flux has g^2 >= 2 (monobound/completion.py, exact minimum over all R).
   A boundary that splits into three blocks, each carrying the movers of one
   generation, therefore has g^2 >= 2^3 = 8. So every boundary with g^2 < 8
   mixes generations.

2. The g^2 = 8 boundary. Its in- and out-movers split into connected blocks
   (R_ji != 0 joins out-mover j and in-mover i). The script prints the
   blocks, their charge content in units of one generation's, and their
   volumes: three one-generation blocks of volume 2.

3. The g^2 = 6 boundaries. They are the denominator-6 frames of volume 6
   (scripts/ranking_gfirst.py), enumerated up to permutations of identical
   in-movers. The script prints their blocks: each is a single block joining
   all twelve in-movers and all twelve out-movers, so it mixes the
   generations.

4. Flavour. With no Yukawas, multiplets of the same gauge representation and
   the same charge X can be rotated into each other, U(n) for n of them. The
   script lists these groups for 6Y and for the class tied with it on g.

    python3 scripts/generation_structure.py
"""

import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import delta2_boundaries
from monobound.completion import frame_volume, minimal_completion
from monobound.flux import make_monopole
from monobound.orbits import OrbitProblem
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, WITHOUT_Y, sectors

TIED = (1, -4, -4, -9, 0, 1, -4, 2, -3, 6, 1, 2, 2, 3, 12)
# species order (Q, u^c, d^c, L, e^c) and their gauge representations
REPS = ["(3,2)", "(3bar,1)", "(3bar,1)", "(1,2)", "(1,1)"]


def blocks(R):
    """Connected blocks of R as (in-movers, out-movers)."""
    N = len(R)
    seen_in, out = set(), []
    for start in range(N):
        if start in seen_in:
            continue
        ins, outs, stack = {start}, set(), [("in", start)]
        while stack:
            side, k = stack.pop()
            if side == "in":
                for j in range(N):
                    if R[j][k] != 0 and j not in outs:
                        outs.add(j)
                        stack.append(("out", j))
            else:
                for i in range(N):
                    if R[k][i] != 0 and i not in ins:
                        ins.add(i)
                        stack.append(("in", i))
        seen_in |= ins
        out.append((sorted(ins), sorted(outs)))
    return out


def content(M, cols):
    return Counter(tuple(M[a][c] for a in range(len(M))) for c in cols)


def block_volume(R, ins, outs, D):
    """Vol Lambda of the block: the frame restricted to its coordinates."""
    frame = [[int(D * R[j][i]) for i in ins] for j in outs]
    return frame_volume(frame, D)


def g2_6_boundaries(Q, Qbar):
    prob = OrbitProblem(Q, Qbar)
    prob.candidates(6)
    node = prob.root(6)
    out = []
    if node is None:
        return out
    seen = set()

    def rec(node):
        chosen, _, need, _ = node
        if all(v == 0 for v in need.values()):
            frame = prob.frame_from(chosen)
            if frame_volume(frame, 6) == 6:
                N = prob.N
                out.append([[Fraction(frame[j][i], 6) for i in range(N)] for j in range(N)])
            return
        for child in prob.expand(6, node, lambda: 7, seen):
            rec(child)

    rec(node)
    return out


def describe(R, Q, Qbar, gen_in, gen_out, D):
    rows = []
    for ins, outs in blocks(R):
        cin, cout = content(Q, ins), content(Qbar, outs)
        k_in = {c: n / gen_in[c] for c, n in cin.items() if c in gen_in}
        whole = (set(cin) <= set(gen_in) and set(cout) <= set(gen_out)
                 and len(set(k_in.values())) == 1
                 and all(cout[c] == gen_out[c] * next(iter(k_in.values())) for c in gen_out)
                 and all(cin[c] == gen_in[c] * next(iter(k_in.values())) for c in gen_in))
        gens = next(iter(k_in.values())) if whole else None
        rows.append((len(ins), len(outs), gens, block_volume(R, ins, outs, D)))
    return rows


def fmt_gens(g):
    """A block's content: some number of whole generations, or not."""
    if g is None:
        return "not whole generations"
    return "one generation" if g == 1 else f"{int(g)} generations"


def flavour(x):
    groups = Counter()
    for g in range(3):
        for s in range(5):
            groups[(REPS[s], x[5 * g + s])] += 1
    return sorted(groups.items())


def main():
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    mono1 = make_monopole(SIXY3[:5], 1, WITHOUT_Y)
    _, secs = sectors(SIXY3)
    for flux in secs:
        print(f"[{fmt_flux(flux)}]")
        Q1, Qb1 = mono1.reduce(flux).charge_rows()
        res = minimal_completion(Q1, Qb1)
        print(f"  1. one generation: N = {len(Q1[0])}, smallest g^2 = {res.volume} "
              f"({'exact' if res.exact else 'bracket, lower bound ' + str(res.lower_bound)})")
        gen_in, gen_out = content(Q1, range(len(Q1[0]))), content(Qb1, range(len(Qb1[0])))
        Q, Qbar = mono.reduce(flux).charge_rows()
        for R in delta2_boundaries(Q, Qbar, 8):
            rows = describe(R, Q, Qbar, gen_in, gen_out, 2)
            print("  2. Delta <= 2, g^2 = 8 boundary, blocks (in, out, generations, volume): "
                  + ", ".join(f"({a}, {b}, {fmt_gens(g)}, {v})" for a, b, g, v in rows))
        b6 = g2_6_boundaries(Q, Qbar)
        print(f"  3. {len(b6)} boundaries with g^2 = 6, up to permutations of identical in-movers")
        for k, R in enumerate(b6):
            rows = describe(R, Q, Qbar, gen_in, gen_out, 6)
            ok = all(g == 1 for _, _, g, _ in rows)
            print(f"     boundary {k}: blocks (in, out, generations, volume) "
                  + ", ".join(f"({a}, {b}, {fmt_gens(g)}, {v})" for a, b, g, v in rows)
                  + (" -- splits into one-generation blocks" if ok else " -- mixes generations"))
    for name, x in (("6Y", SIXY3), ("tied", TIED)):
        groups = flavour(x)
        desc = " x ".join(f"U({n})" for (_, _), n in groups if n > 1)
        ones = sum(1 for (_, _), n in groups if n == 1)
        print(f"4. {name}: flavour group {desc}" + (f" x U(1)^{ones}" if ones else "")
              + "   " + ", ".join(f"{r} X={q}: {n}" for (r, q), n in groups))


if __name__ == "__main__":
    main()
