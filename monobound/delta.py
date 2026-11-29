"""F_Delta: the cheapest symmetric gapping of the 2d theory on a monopole core.

N in-movers with charges Q (r x N) and N out-movers with charges Qbar are
gapped by N vertex operators cos(lambda . phi_in - mu . phi_out) with integer
gapping vectors l = (lambda, mu) that are

    null:            |lambda|^2 = |mu|^2,
    mutually null:   lambda_a . lambda_b = mu_a . mu_b,
    neutral:         Q lambda = Qbar mu,

and generate a Lagrangian sublattice of Z^N + Z^N. Then mu = R lambda for a
rational orthogonal R with Qbar R = Q, and the lambda_a form a basis of
Lambda[R]; the operator has scaling dimension (|lambda|^2 + |mu|^2)/2 = |lambda|^2.

F_Delta = min over gapping sets of max_a |lambda_a|^2. It is found exactly by
trying T = 1, 2, ...: collect every gapping vector with |lambda|^2 <= T, then
search for N mutually null ones with independent lambdas whose lattice is
saturated, |det(lambda_1..lambda_N)| = Vol Lambda[R].
"""

from dataclasses import dataclass
from fractions import Fraction

from . import linalg as la
from .boundary import lattice_volume
from .completion import _candidates, canonical_state


@dataclass
class DeltaResult:
    delta: int | None        # F_Delta, None if no gapping set with |lambda|^2 <= max_T
    lower_bound: int         # proven lower bound
    gapping: list | None     # the gapping vectors (lambda, mu) found
    R: list | None
    complete: bool

    @property
    def exact(self):
        return self.delta is not None and self.lower_bound >= self.delta


def _norm_points(N, n):
    out = []
    z = [0] * N

    def rec(k, budget):
        if k == N:
            if budget == 0:
                out.append(tuple(z))
            return
        if budget == 0:
            for i in range(k, N):
                z[i] = 0
            out.append(tuple(z))
            return
        m = int(budget ** 0.5)
        while (m + 1) * (m + 1) <= budget:
            m += 1
        for v in range(-m, m + 1):
            z[k] = v
            rec(k + 1, budget - v * v)
        z[k] = 0

    rec(0, n)
    return out


def _constrained(A, target, n):
    """All z with |z|^2 = n and A z = target (A has rows over coordinates)."""
    r = len(A)
    N = len(A[0])
    suffix = [[0] * (N + 1) for _ in range(r)]
    for a in range(r):
        for k in range(N - 1, -1, -1):
            suffix[a][k] = suffix[a][k + 1] + A[a][k] ** 2
    out = []
    z = [0] * N

    def rec(k, budget, rem):
        for a in range(r):
            if rem[a] * rem[a] > budget * suffix[a][k]:
                return
        if k == N or budget == 0:
            if budget == 0 and all(v == 0 for v in rem):
                for i in range(k, N):
                    z[i] = 0
                out.append(tuple(z))
            return
        m = int(budget ** 0.5)
        while (m + 1) * (m + 1) <= budget:
            m += 1
        for v in range(-m, m + 1):
            z[k] = v
            rec(k + 1, budget - v * v, [rem[a] - v * A[a][k] for a in range(r)])
        z[k] = 0

    rec(0, n, list(target))
    return out


def gapping_vectors(Q, Qbar, n):
    """Gapping vectors (lambda, mu) with |lambda|^2 = |mu|^2 = n, one per sign."""
    N = len(Q[0])
    out = []
    for lam in _norm_points(N, n):
        first = next(v for v in lam if v)
        if first < 0:
            continue
        t = [sum(q * l for q, l in zip(row, lam)) for row in Q]
        for mu in _constrained(Qbar, t, n):
            out.append(lam + mu)
    return out


def _rank_add(basis, v):
    """Add v to a rational row-echelon basis; returns the new basis or None if dependent."""
    v = [Fraction(x) for x in v]
    for piv, row in basis:
        if v[piv]:
            f = v[piv] / row[piv]
            v = [a - f * b for a, b in zip(v, row)]
    piv = next((i for i, x in enumerate(v) if x), None)
    if piv is None:
        return None
    return basis + [(piv, v)]


def minimal_gapping(Q, Qbar, max_T=8, max_nodes=500_000, max_seen=None):
    """F_Delta for in-charges Q and out-charges Qbar (rows per preserved U(1))."""
    Q = [list(map(int, row)) for row in Q]
    Qbar = [list(map(int, row)) for row in Qbar]
    N = len(Q[0])
    if la.matmul(Q, la.transpose(Q)) != la.matmul(Qbar, la.transpose(Qbar)):
        raise ValueError("anomalous: Q Q^T != Qbar Qbar^T")
    r = len(Q)
    in_cols = [tuple(Q[a][i] for a in range(r)) for i in range(N)]
    out_cols = [tuple(Qbar[a][j] for a in range(r)) for j in range(N)]
    groups = [[i for i in range(N) if in_cols[i] == c] for c in sorted(set(in_cols))]
    groups += [[N + j for j in range(N) if out_cols[j] == c] for c in sorted(set(out_cols))]
    groups = [g for g in groups if len(g) > 1]

    pool = []
    incomplete = None
    for T in range(1, max_T + 1):
        pool = pool + gapping_vectors(Q, Qbar, T)
        found, done = _search_cover(pool, N, max_nodes, groups, max_seen)
        if not done and incomplete is None:
            incomplete = T
        if found is not None:
            lam = [list(v[:N]) for v in found]
            mu = [list(v[N:]) for v in found]
            # R lambda_a = mu_a  =>  R = M L^{-1} with columns lambda_a, mu_a
            L, M = la.transpose(lam), la.transpose(mu)
            R = la.matmul(M, la.inverse(L))
            lower = T if incomplete is None else incomplete
            return DeltaResult(T, lower, [(tuple(a), tuple(b)) for a, b in zip(lam, mu)], R,
                               incomplete is None)
    lower = max_T + 1 if incomplete is None else incomplete
    return DeltaResult(None, lower, None, None, incomplete is None)


def _search(pool, N, groups, max_nodes):
    """N mutually null vectors from pool, independent lambdas, saturated lattice.

    Returns (vectors or None, finished)."""
    st = {"nodes": 0, "truncated": False}
    seen = set()
    result = [None]

    def nullprod(u, v):
        return sum(a * b for a, b in zip(u[:N], v[:N])) - sum(a * b for a, b in zip(u[N:], v[N:]))

    def rec(chosen, live, lam_basis, mu_basis):
        if result[0] is not None or st["truncated"]:
            return
        if len(chosen) == N:
            lam = [list(v[:N]) for v in chosen]
            mu = [list(v[N:]) for v in chosen]
            L, M = la.transpose(lam), la.transpose(mu)
            R = la.matmul(M, la.inverse(L))
            if abs(la.det(L)) == lattice_volume(R):
                result[0] = list(chosen)
            return
        st["nodes"] += 1
        if st["nodes"] > max_nodes:
            st["truncated"] = True
            return
        if len(live) < N - len(chosen):
            return
        # every in- and out-coordinate must still be reachable
        cover = [False] * (2 * N)
        for v in chosen + live:
            for i, x in enumerate(v):
                if x:
                    cover[i] = True
        if not all(cover):
            return
        for k, v in enumerate(live):
            nl = _rank_add(lam_basis, v[:N])
            nm = _rank_add(mu_basis, v[N:])
            if nl is None or nm is None:
                continue
            child = chosen + [v]
            key = canonical_state([(0, w) for w in child], groups, {0: 0})
            if key in seen:
                continue
            seen.add(key)
            rest = [w for w in live[k + 1:] if nullprod(v, w) == 0]
            rec(child, rest, nl, nm)
            if result[0] is not None or st["truncated"]:
                return

    rec([], list(pool), [], [])
    return result[0], not st["truncated"]


def basis_covering_minimum(R, max_T=30):
    """Smallest T such that Lambda[R] has a basis of vectors with |lambda|^2 <= T,
    by enumerating short lattice vectors (a direct check for fixed R)."""
    R = la.to_frac(R)
    N = len(R)
    vol = lattice_volume(R)
    for T in range(1, max_T + 1):
        short = []
        for n in range(1, T + 1):
            for z in _norm_points(N, n):
                if all(sum(R[i][k] * z[k] for k in range(N)).denominator == 1 for i in range(N)):
                    short.append(z)
        if _has_basis(short, N, vol):
            return T
    return None


def _has_basis(vectors, N, vol):
    """Do N of these integer vectors form a basis of the lattice of index vol?"""
    def rec(start, chosen, basis):
        if len(chosen) == N:
            return abs(la.det(la.transpose([list(v) for v in chosen]))) == vol
        for k in range(start, len(vectors)):
            nb = _rank_add(basis, vectors[k])
            if nb is None:
                continue
            if rec(k + 1, chosen + [vectors[k]], nb):
                return True
        return False

    return rec(0, [], [])


def _primitive(vectors):
    """Do these integer vectors span a primitive (saturated) sublattice?

    Column operations bring the k x n matrix to [L | 0] with L lower
    triangular; the gcd of its maximal minors is |det L|, which is 1 exactly
    when the span is primitive."""
    H, _, rank = la.column_hnf([list(v) for v in vectors])
    if rank < len(vectors):
        return False
    d = 1
    for k in range(rank):
        d *= H[k][k]
    return abs(d) == 1


def _search_cover(pool, N, max_nodes, groups=(), max_seen=None):
    """N mutually null vectors from pool, independent lambdas, saturated lattice.

    Branches on the uncovered coordinate (of the 2N) with the fewest live
    vectors touching it: the lambdas and mus are bases, so some chosen vector
    is nonzero there. A partial set must span a primitive sublattice of
    Z^{2N}, because a subset of a basis of the final primitive lattice does.
    The subtree below a state depends on the state alone, so states equal up
    to permuting identical movers are merged. Returns (vectors or None, finished).
    """
    st = {"nodes": 0, "truncated": False}
    result = [None]
    seen = set()

    def nullprod(u, v):
        return sum(a * b for a, b in zip(u[:N], v[:N])) - sum(a * b for a, b in zip(u[N:], v[N:]))

    def saturated(chosen):
        lam = [list(v[:N]) for v in chosen]
        mu = [list(v[N:]) for v in chosen]
        L, M = la.transpose(lam), la.transpose(mu)
        R = la.matmul(M, la.inverse(L))
        return abs(la.det(L)) == lattice_volume(R)

    def rec(chosen, live, lam_basis, covered):
        if result[0] is not None or st["truncated"]:
            return
        if len(chosen) == N:
            if saturated(chosen):
                result[0] = list(chosen)
            return
        st["nodes"] += 1
        if st["nodes"] > max_nodes:
            st["truncated"] = True
            return
        counts = [0] * (2 * N)
        for v in live:
            for i, x in enumerate(v):
                if x:
                    counts[i] += 1
        open_coords = [i for i in range(2 * N) if not covered[i]]
        if any(counts[i] == 0 for i in open_coords):
            return
        if open_coords:
            i = min(open_coords, key=lambda c: counts[c])
            branch = [v for v in live if v[i]]
        else:
            branch = list(live)
        for v in branch:
            nl = _rank_add(lam_basis, v[:N])
            if nl is None:
                continue
            child = chosen + [v]
            key = canonical_state([(0, w) for w in child], groups, {0: 0})
            if key in seen:
                continue
            if max_seen is None or len(seen) < max_seen:
                seen.add(key)
            if not _primitive(child):
                continue
            rest = [w for w in live if w != v and nullprod(v, w) == 0]
            cov = [c or bool(x) for c, x in zip(covered, v)]
            rec(child, rest, nl, cov)
            if result[0] is not None or st["truncated"]:
                return

    rec([], list(pool), [], [False] * (2 * N))
    return result[0], not st["truncated"]
