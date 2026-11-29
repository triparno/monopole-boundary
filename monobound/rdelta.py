"""Delta of a fixed boundary: the smallest T such that Lambda[R] has a basis of
vectors with |lambda|^2 <= T.

R is given as a frame: N integer vectors z_j with R = Z / D (row j of R is
z_j / D), so Lambda[R] = {lambda in Z^N : z_j . lambda = 0 mod D for all j}.

When Z^N / Lambda[R] is cyclic of order n (always so when n is squarefree),
Lambda[R] = {lambda : c . lambda = 0 mod n} for one c in (Z/n)^N. A unimodular
change of coordinates makes some entry of c a unit, and then lattice
coordinates are integer linear functions of lambda, so the test runs in
integer arithmetic: enumerate short vectors, keep the members, check that they
span (incremental echelon form over Z), and search for a basis among them.
Other quotients fall back to rational arithmetic.
"""

import random
from math import gcd

from . import linalg as la
from .completion import frame_volume


def short_vectors(N, T):
    """Integer vectors with 1 <= |v|^2 <= T, one per sign (first nonzero > 0),
    in order of norm, as sparse tuples ((i, v_i), ...)."""
    by_norm = {n: [] for n in range(1, T + 1)}

    def rec(k, budget, cur, started):
        if k == N:
            n = T - budget
            if n >= 1:
                by_norm[n].append(tuple(cur))
            return
        rec(k + 1, budget, cur, started)
        m = 1
        while m * m <= budget:
            for v in ((m,) if not started else (m, -m)):
                cur.append((k, v))
                rec(k + 1, budget - m * m, cur, True)
                cur.pop()
            m += 1

    rec(0, T, [], False)
    out = []
    for n in range(1, T + 1):
        out.append((n, by_norm[n]))
    return out


def _cyclic_generator(frame, D, n, tries=400):
    """c in (Z/n)^N with Lambda = {c . lambda = 0 mod n}, or None if the
    quotient is not cyclic."""
    N = len(frame)
    n = int(n)
    rows = [[z[i] % D for i in range(N)] for z in frame]
    rows = [r for r in rows if any(r)]
    if n == 1:
        return [0] * N
    if D % n:
        return None
    s = D // n
    rng = random.Random(1)
    cands = list(rows)
    for _ in range(tries):
        cands.append([sum(rng.randrange(D) * r[i] for r in rows) % D for i in range(N)])
    for c in cands:
        g = D
        for v in c:
            g = gcd(g, v)
        if D // g != n:
            continue
        # every row must be a multiple of c mod D
        if all(any(all((k * c[i] - r[i]) % D == 0 for i in range(N)) for k in range(n)) for r in rows):
            return [(v // s) % n for v in c]
    return None


class _CyclicLattice:
    """Lambda = {lambda : c . lambda = 0 mod n}, with integer coordinates."""

    def __init__(self, c, n):
        N = self.N = len(c)
        self.n = n
        self.c = list(c)
        # shift f_i = e_i + sum_k t_k e_k until c . f_i is a unit mod n
        best = None
        for i in range(N):
            if gcd(c[i], n) == 1:
                best = (i, {})
                break
        if best is None:
            i = max(range(N), key=lambda j: (c[j] % n != 0, -gcd(c[j], n)))
            u, shifts = c[i] % n, {}
            for k in range(N):
                if k == i or gcd(u, n) == 1:
                    continue
                target = gcd(gcd(u, c[k]), n)
                for t in range(1, n):
                    if gcd((u + t * c[k]) % n, n) == target and target < gcd(u, n):
                        u = (u + t * c[k]) % n
                        shifts[k] = t
                        break
            if gcd(u, n) != 1:
                raise ValueError("c does not generate a quotient of order n")
            best = (i, shifts)
        self.i, self.shifts = best
        i = self.i
        cp = list(c)
        cp[i] = (c[i] + sum(t * c[k] for k, t in self.shifts.items())) % n
        inv = pow(cp[i], -1, n)
        self.k = [(cp[j] * inv) % n for j in range(N)]

    def member(self, sparse):
        return sum(self.c[i] * v for i, v in sparse) % self.n == 0

    def coords(self, sparse):
        lam = [0] * self.N
        for i, v in sparse:
            lam[i] = v
        i = self.i
        for k, t in self.shifts.items():
            lam[k] -= t * lam[i]
        s = lam[i] + sum(self.k[j] * lam[j] for j in range(self.N) if j != i)
        x = list(lam)
        x[i] = s // self.n
        return x


class _GenericLattice:
    def __init__(self, frame, D):
        N = self.N = len(frame)
        A = [[frame[j][i] for i in range(N)] + [D * int(j == k) for k in range(N)] for j in range(N)]
        K = la.integer_kernel(A)
        gens = [row[:] for row in K[:N]]
        self.B = la.lattice_basis(gens)
        self.Binv = la.inverse(self.B)
        self.frame, self.D = frame, D

    def member(self, sparse):
        return all(sum(z[i] * v for i, v in sparse) % self.D == 0 for z in self.frame)

    def coords(self, sparse):
        out = []
        for row in self.Binv:
            s = sum(row[i] * v for i, v in sparse)
            assert s.denominator == 1
            out.append(int(s))
        return out


class _Echelon:
    """Incremental row echelon form over Z; spans Z^N when all pivots are +-1."""

    def __init__(self, N):
        self.N = N
        self.rows = {}

    def add(self, v):
        v = list(v)
        for j in range(self.N):
            if v[j] == 0:
                continue
            if j not in self.rows:
                if v[j] < 0:
                    v = [-a for a in v]
                self.rows[j] = v
                return
            p = self.rows[j]
            a, b = p[j], v[j]
            g, x, y = la._egcd(a, b)
            # new pivot row x p + y v, eliminated row (a/g) v - (b/g) p
            newp = [x * pp + y * vv for pp, vv in zip(p, v)]
            v = [(a // g) * vv - (b // g) * pp for pp, vv in zip(p, v)]
            if newp[j] < 0:
                newp = [-q for q in newp]
            self.rows[j] = newp
            # reduce the remainder further down the columns
        return

    def unimodular(self):
        return len(self.rows) == self.N and all(abs(self.rows[j][j]) == 1 for j in self.rows)


def _primitive(vectors):
    H, _, rank = la.column_hnf([list(v) for v in vectors])
    if rank < len(vectors):
        return False
    d = 1
    for k in range(rank):
        d *= H[k][k]
    return abs(d) == 1


def _find_basis(vecs, N, budget):
    """N vectors among `vecs` (lattice coordinates) with determinant +-1.
    Returns True, False, or None when the budget runs out."""
    st = {"nodes": 0}

    def rec(start, chosen):
        if len(chosen) == N:
            return True
        st["nodes"] += 1
        if st["nodes"] > budget:
            return None
        undecided = False
        for k in range(start, len(vecs)):
            if len(vecs) - k < N - len(chosen):
                break
            child = chosen + [vecs[k]]
            if not _primitive(child):
                continue
            r = rec(k + 1, child)
            if r:
                return True
            if r is None:
                undecided = True
                if st["nodes"] > budget:
                    return None
        return None if undecided else False

    return rec(0, [])


def delta_of_frame(frame, D, max_T, short=None, basis_budget=200_000, vol=None):
    """(Delta, status) for the boundary R = frame / D.

    status is 'exact' when Delta is the true value, 'above' when Delta > max_T
    (Delta returned as None), and 'bound' when some T <= max_T has short
    vectors spanning Lambda but the basis search ran out of budget (Delta is
    then the first T with a basis found, or None)."""
    N = len(frame)
    if vol is None:
        vol = frame_volume(frame, D)
    vol = int(vol)
    if short is None:
        short = short_vectors(N, max_T)
    c = _cyclic_generator(frame, D, vol)
    lat = _CyclicLattice(c, vol) if c is not None else _GenericLattice(frame, D)
    # Delta <= 2 lattices have index a power of 2
    T0 = 1 if vol & (vol - 1) == 0 else 3
    ech = _Echelon(N)
    members = []
    uncertain = False
    for n, vecs in short:
        new = [lat.coords(v) for v in vecs if lat.member(v)]
        members += new
        for x in new:
            ech.add(x)
        if n < T0 or not ech.unimodular():
            continue
        r = _find_basis(members, N, basis_budget)
        if r:
            return n, ("bound" if uncertain else "exact")
        if r is None:
            uncertain = True
    return None, ("bound" if uncertain else "above")
