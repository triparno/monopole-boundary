"""F_Delta: minimal largest scaling dimension over symmetric gapping sets."""

import random
from fractions import Fraction

import pytest

from monobound import linalg as la
from monobound.delta import basis_covering_minimum, minimal_gapping
from monobound.reduce import Monopole
from monobound.sm import NAMED

F = Fraction


def check(res, Q, Qbar):
    R = res.R
    N = len(R)
    assert la.matmul(la.transpose(R), R) == la.identity(N, F(1))
    assert la.matmul(la.to_frac(Qbar), R) == la.to_frac(Q)
    for lam, mu in res.gapping:
        assert sum(a * a for a in lam) <= res.delta
        assert [sum(R[i][k] * lam[k] for k in range(N)) for i in range(N)] == list(mu)


def test_3450():
    Q, Qbar = [[3, 4]], [[5, 0]]
    res = minimal_gapping(Q, Qbar)
    assert res.delta == 5 and res.exact
    check(res, Q, Qbar)


def test_vector_pair():
    res = minimal_gapping([[1, 2]], [[2, 1]])
    assert res.delta == 1 and res.exact


def test_mrw_dyon_needs_dimension_three():
    red = Monopole(NAMED["MRW"], 1, ("X", "T3c", "T8c")).reduce({"X": 1})
    Q, Qbar = red.charge_rows()
    res = minimal_gapping(Q, Qbar)
    assert res.delta == 3 and res.exact
    check(res, Q, Qbar)


def cayley(A):
    N = len(A)
    I = la.identity(N, F(1))
    return la.matmul(la.matsub(I, A), la.inverse(la.matadd(I, A)))


@pytest.mark.parametrize("seed", range(12))
def test_full_rank_matches_basis_covering(seed):
    rng = random.Random(seed)
    N = rng.randint(2, 3)
    A = [[F(0)] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            x = F(rng.randint(-2, 2), rng.randint(1, 2))
            A[i][j], A[j][i] = x, -x
    R = cayley(A)
    L = la.common_denominator(R)
    Qbar = [[L * int(i == j) for j in range(N)] for i in range(N)]
    Q = la.to_int(la.scale(R, L))
    res = minimal_gapping(Q, Qbar, max_T=30)
    assert res.exact
    assert res.delta == basis_covering_minimum(R)
    assert res.R == R
