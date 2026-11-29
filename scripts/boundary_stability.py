"""Boundary operators on 6Y's core boundaries with Delta = 2, g^2 = 8.

The g-theorem orders boundary RG flows within one bulk theory: a flow
triggered by a relevant boundary operator ends at a boundary of smaller g.
6Y's minimal monopole also admits boundaries with g^2 = 6
(results/ranking_gfirst.tsv), so the question is whether the Delta = 2,
g^2 = 8 boundary can flow to them. It can only if it carries a relevant
boundary operator that preserves the charges the boundary preserves.

For a boundary R the open-string spectrum on the boundary follows from the
boundary state by Poisson resummation over Lambda = Lambda[R]: its primaries
are the vertex operators exp(i mu . phi_L) with mu in the dual lattice
Lambda*, of dimension h = |mu|^2 / 2, together with the U(1) currents at h = 1.
Such an operator carries charge Q_a . mu under the a-th preserved generator
(Q the in-mover charge rows). It is relevant when |mu|^2 < 2.

For a boundary of denominator two, Lambda = {lambda in Z^N : P lambda = 0 mod 2}
with P = 2R mod 2, so Lambda* = Z^N + (1/2) rowspace(P), the row space taken
over GF(2). Every mu with |mu|^2 <= 2 is (1/2) v + n with v in that row space,
|v| <= 8 and n integral; the script lists them all, with their charges, and
reports the neutral ones at h < 1 (relevant) and at h = 1 (marginal).

Every boundary with Delta <= 2 and g^2 = 8 is checked, not only the one
gapping_le2 returns: the Delta <= 2 frames of volume 8 are enumerated up to
permutations of identical in-movers (monobound/orbits.py), which map
boundaries to boundaries with the same spectrum.

The neutral marginal operators fall into three families: currents of the
in-movers (mu integral), currents of the out-movers (R mu integral) and fields
that exist only on the boundary (neither). Two boundary vertex operators are
mutually local when mu . nu is an integer. A deformation by fields that are
all mutually local is exactly marginal (Recknagel and Schomerus), so g stays
constant along it. The script reports the inner products within and between
the families: within each family they are integers, between the
families some are half-integers. Each family is closed under reflections, so
it is the root system of a Lie algebra of h = 1 boundary currents; the script
prints its irreducible components.

Every neutral marginal direction is tangent to a family of conformal
boundaries with the same g, which the script checks in three parts.

  * Broken generators. An in-mover current mu has R mu non-integral, so the
    boundary does not map it to an out-mover current: the bulk generation
    symmetries of the in- and out-movers are broken, and their action G on
    boundary conditions moves the core without changing g. Deforming by a
    bulk current is that action, infinitesimally (Callan, Klebanov, Ludwig
    and Maldacena).
  * The boundary-only family. Its Gram matrix is integral with diagonal 2, so
    the fields are mutually local and span an even lattice; with the neutral
    Cartan currents they form a current algebra on the boundary, and deforming
    by it is exactly marginal (Recknagel and Schomerus). Call the resulting
    family of boundaries M.
  * Span. The tangent space of G.M at the core contains the in- and out-mover
    currents, the boundary-only family and the neutral Cartan currents, whose
    number is N - rank Q. The script checks that these are all the neutral
    marginal operators, so every neutral marginal direction is tangent to a
    curve of conformal boundaries with the same g. An all-orders statement for
    mixtures of mutually non-local fields would need conformal perturbation
    theory for them, which is not attempted.

    python3 scripts/boundary_stability.py
"""

import sys
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.completion import frame_volume
from monobound.flux import make_monopole
from monobound.gap2 import has_unique_nonzero_column, spanned_by_short_vectors
from monobound.orbits import OrbitProblem
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, WITHOUT_Y, sectors


def rowspace_gf2(P):
    """All vectors of the GF(2) row space of P, as 0/1 tuples."""
    basis = []
    for row in P:
        v = list(row)
        for b in basis:
            piv = next(i for i, x in enumerate(b) if x)
            if v[piv]:
                v = [x ^ y for x, y in zip(v, b)]
        if any(v):
            basis.append(v)
    space = set()
    for coeffs in product((0, 1), repeat=len(basis)):
        v = [0] * len(P[0])
        for c, b in zip(coeffs, basis):
            if c:
                v = [x ^ y for x, y in zip(v, b)]
        space.add(tuple(v))
    return space, len(basis)


def dual_vectors(R, max_norm=2):
    """Every mu in Lambda[R]* with 0 < |mu|^2 <= max_norm (R of denominator 2)."""
    N = len(R)
    P = [[int(2 * R[i][j]) % 2 for j in range(N)] for i in range(N)]
    space, rank = rowspace_gf2(P)
    out = set()
    for v in space:
        supp = [i for i in range(N) if v[i]]
        base = Fraction(len(supp), 4)
        if base > max_norm:
            continue
        rest = [i for i in range(N) if not v[i]]
        for signs in product((1, -1), repeat=len(supp)):
            mu = [Fraction(0)] * N
            for i, s in zip(supp, signs):
                mu[i] = Fraction(s, 2)
            # integral entries off the support: total extra norm <= max_norm - base
            room = max_norm - base
            for k in range(int(room) + 1):
                for idx in combinations(rest, k):
                    for ss in product((1, -1), repeat=k):
                        m = list(mu)
                        for i, s in zip(idx, ss):
                            m[i] = Fraction(s)
                        if any(m):
                            out.add(tuple(m))
    return sorted(out, key=lambda m: (sum(x * x for x in m), m)), rank


def delta2_boundaries(Q, Qbar, vol):
    """Every boundary with Delta <= 2 and g^2 = vol, up to permutations of
    identical in-movers, as matrices R."""
    prob = OrbitProblem(Q, Qbar)
    N = prob.N
    node = prob.root(2)
    out = []
    if node is None:
        return out
    seen = set()

    def rec(node):
        chosen, _, need, _ = node
        if all(v == 0 for v in need.values()):
            frame = prob.frame_from(chosen)
            if frame_volume(frame, 2) == vol and spanned_by_short_vectors(frame, N):
                out.append([[Fraction(frame[j][i], 2) for i in range(N)] for j in range(N)])
            return
        for child in prob.expand(2, node, lambda: vol + 1, seen):
            if has_unique_nonzero_column([z for _, z in child[0]], N):
                continue
            rec(child)

    rec(node)
    return out


def charge(Q, mu):
    return tuple(sum(Q[a][i] * mu[i] for i in range(len(mu))) for a in range(len(Q)))


def spectrum(Q, R):
    """Neutral operators at h < 1 and at h = 1, the counts per h, and the
    neutral marginal ones sorted into families."""
    N = len(R)
    mus, rank = dual_vectors(R)
    counts, neutral = {}, {}
    for mu in mus:
        h = sum(x * x for x in mu) / 2
        counts[h] = counts.get(h, 0) + 1
        if not any(charge(Q, mu)):
            neutral.setdefault(h, []).append(mu)
    fam = {"in-mover currents": [], "out-mover currents": [], "boundary only": []}
    for mu in neutral.get(Fraction(1), []):
        Rmu = [sum(R[i][j] * mu[j] for j in range(N)) for i in range(N)]
        if all(x.denominator == 1 for x in mu):
            fam["in-mover currents"].append(mu)
        elif all(x.denominator == 1 for x in Rmu):
            fam["out-mover currents"].append(mu)
        else:
            fam["boundary only"].append(mu)
    relevant = [mu for h, ms in neutral.items() if h < 1 for mu in ms]
    return rank, counts, relevant, fam


def root_components(roots):
    """Is the set closed under reflections; its irreducible components as
    (number of roots, rank)."""
    S = set(roots)

    def refl(a, b):
        d = sum(x * y for x, y in zip(a, b))
        return tuple(y - d * x for x, y in zip(a, b))

    closed = all(refl(a, b) in S for a in roots for b in roots)
    comps, left = [], set(roots)
    while left:
        stack, comp = [left.pop()], set()
        while stack:
            a = stack.pop()
            comp.add(a)
            for b in list(left):
                if sum(x * y for x, y in zip(a, b)) != 0:
                    left.discard(b)
                    stack.append(b)
        comps.append((len(comp), _rank(list(comp))))
    return closed, sorted(comps)


def _rank(rows):
    rows = [list(r) for r in rows]
    r = 0
    for c in range(len(rows[0])):
        p = next((i for i in range(r, len(rows)) if rows[i][c] != 0), None)
        if p is None:
            continue
        rows[r], rows[p] = rows[p], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c] != 0:
                f = rows[i][c] / rows[r][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[r])]
        r += 1
    return r


def dots(A, B):
    return sorted({sum(x * y for x, y in zip(a, b)) for a in A for b in B})


def main():
    _, secs = sectors(SIXY3)
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    for flux in secs:
        Q, Qbar = mono.reduce(flux).charge_rows()
        bounds = delta2_boundaries(Q, Qbar, 8)
        print(f"[{fmt_flux(flux)}] N = {len(Q[0])}: {len(bounds)} boundaries with Delta <= 2 and "
              f"g^2 = 8, up to permutations of identical in-movers")
        for b, R in enumerate(bounds):
            rank, counts, relevant, fam = spectrum(Q, R)
            print(f"  boundary {b}: [Lambda* : Z^N] = 2^{rank}")
            for h in sorted(counts):
                kind = "relevant" if h < 1 else "marginal"
                n = len(relevant) if h < 1 else sum(len(v) for v in fam.values())
                print(f"    h = {h}: {counts[h]} vertex operators ({kind}), {n} neutral")
            print("    no relevant symmetric boundary operator" if not relevant
                  else f"    {len(relevant)} relevant symmetric boundary operators")
            print("    neutral marginal: " + ", ".join(f"{len(v)} {k}" for k, v in fam.items()))
            for k, v in fam.items():
                closed, comps = root_components(v)
                print(f"      {k}: {'a root system' if closed else 'not closed under reflections'}, "
                      f"components (roots, rank) {comps}")
            N = len(R)
            Rint = lambda mu: all(sum(R[i][j] * mu[j] for j in range(N)).denominator == 1
                                  for i in range(N))
            broken_in = all(not Rint(mu) for mu in fam["in-mover currents"])
            broken_out = all(any(x.denominator != 1 for x in mu)
                             for mu in fam["out-mover currents"])
            B = fam["boundary only"]
            even = all(sum(x * y for x, y in zip(a, c)).denominator == 1 for a in B for c in B) and \
                all(sum(x * x for x in a) == 2 for a in B)
            cartan = N - _rank([list(map(Fraction, row)) for row in Q])
            total = sum(len(v) for v in fam.values())
            print(f"    in-mover currents are broken generators (R mu not integral): {broken_in}")
            print(f"    out-mover currents are broken generators (mu not integral): {broken_out}")
            print(f"    boundary-only family spans an even lattice (mutually local): {even}")
            print(f"    neutral Cartan currents: {cartan}; tangent directions of G.M: "
                  f"{len(fam['in-mover currents'])} + {len(fam['out-mover currents'])} + {len(B)} "
                  f"+ {cartan} = {total + cartan} = all {total} neutral marginal vertex operators "
                  f"and {cartan} Cartan currents")
            names = list(fam)
            for i, a in enumerate(names):
                for c in names[i:]:
                    d = dots(fam[a], fam[c])
                    local = all(x.denominator == 1 for x in d)
                    print(f"      {a} with {c}: inner products {[str(x) for x in d]}"
                          f" -> {'mutually local' if local else 'not mutually local'}")


if __name__ == "__main__":
    main()
