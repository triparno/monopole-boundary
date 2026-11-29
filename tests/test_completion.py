"""Minimal g over full-rank completions."""

import random
from fractions import Fraction

import pytest

from monobound import dyon, lattice_volume
from monobound import linalg as la
from monobound.completion import minimal_completion
from monobound.reduce import Monopole
from monobound.sm import NAMED

F = Fraction


def check_R(res, Q, Qbar):
    R = res.R
    N = len(R)
    assert la.matmul(la.transpose(R), R) == la.identity(N, F(1))
    assert la.matmul(la.to_frac(Qbar), R) == la.to_frac(Q)
    assert lattice_volume(R) == res.volume


def test_3450_single_u1():
    # Only the first U(1) is preserved: both completions have Vol 5.
    Q, Qbar = [[3, 4]], [[5, 0]]
    res = minimal_completion(Q, Qbar)
    assert res.volume == 5 and res.exact
    check_R(res, Q, Qbar)


def test_vector_and_axial_pairs():
    res = minimal_completion([[1, 2]], [[2, 1]])
    assert res.volume == 1 and res.exact
    res = minimal_completion([[1, 2]], [[-2, -1]])
    assert res.volume == 1 and res.exact


def test_mrw_from_reducer():
    red = Monopole(NAMED["MRW"], 1, ("X", "T3c", "T8c")).reduce({"X": 1})
    Q, Qbar = red.charge_rows()
    res = minimal_completion(Q, Qbar)
    assert res.volume == 3 and res.exact
    assert res.R == dyon(3)


def test_mrw_with_only_x_preserved():
    # Without the colour Cartans the dyon is not forced: Vol 1 is possible.
    red = Monopole(NAMED["MRW"], 1, ("X",)).reduce({"X": 1})
    Q, Qbar = red.charge_rows()
    res = minimal_completion(Q, Qbar)
    assert res.volume == 1 and res.exact


def cayley(A):
    N = len(A)
    I = la.identity(N, F(1))
    return la.matmul(la.matsub(I, A), la.inverse(la.matadd(I, A)))


@pytest.mark.parametrize("seed", range(15))
def test_full_rank_is_unique(seed):
    # With N independent preserved rows, R is fixed and the search must find it.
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
    res = minimal_completion(Q, Qbar, max_D=40)
    assert res.volume == lattice_volume(R) and res.exact
    assert res.R == R


@pytest.mark.parametrize("seed", range(20))
def test_frame_volume_matches_lattice_volume(seed):
    from monobound.completion import frame_volume
    rng = random.Random(500 + seed)
    N = rng.randint(2, 5)
    A = [[F(0)] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            x = F(rng.randint(-3, 3), rng.randint(1, 3))
            A[i][j], A[j][i] = x, -x
    O = cayley(A)
    D = la.common_denominator(O)
    Z = [[int(O[i][j] * D) for i in range(N)] for j in range(N)]
    assert frame_volume(Z, D) == lattice_volume(O)


@pytest.mark.parametrize("name,gens,flux,vol", [
    ("MRW", ("X", "T3c", "T8c"), "X", 3),
    ("6Y", ("X", "Y6", "T3L", "T3c", "T8c"), "T8c", 4),
])
def test_parallel_matches_serial(name, gens, flux, vol):
    red = Monopole(NAMED[name], 1, gens).reduce({flux: 1})
    Q, Qbar = red.charge_rows()
    serial = minimal_completion(Q, Qbar)
    par = minimal_completion(Q, Qbar, workers=2)
    assert serial.volume == par.volume == vol
    assert serial.exact and par.exact
    check_R(par, Q, Qbar)


def test_below_bound():
    # MRW at unit flux has Vol 3: nothing below 3, and 3 is found below 4.
    red = Monopole(NAMED["MRW"], 1, ("X", "T3c", "T8c")).reduce({"X": 1})
    Q, Qbar = red.charge_rows()
    none = minimal_completion(Q, Qbar, below=3)
    assert none.volume is None and none.lower_bound == 3 and none.complete
    some = minimal_completion(Q, Qbar, below=4)
    assert some.volume == 3 and some.exact
