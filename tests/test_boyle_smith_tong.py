"""Gate for stage 1: reproduce Boyle Smith and Tong, arXiv:1912.01602.

Each test quotes the paper's value it checks.
"""

import random
from fractions import Fraction

import pytest

from monobound import (
    BoundaryCondition,
    axial,
    degeneracy,
    degeneracy_squared,
    dyon,
    g_value,
    lattice_volume,
    plus_one_multiplicity,
    r_matrix,
    same_class,
    vector,
)
from monobound import linalg as la

F = Fraction


def rot(a, b, c):
    return [[F(a, c), F(b, c)], [F(-b, c), F(a, c)]]


def refl(a, b, c):
    return [[F(a, c), F(b, c)], [F(b, c), F(-a, c)]]


def euclid(p, q):
    a, b, c = p * p - q * q, 2 * p * q, p * p + q * q
    if p % 2 and q % 2:
        a, b, c = a // 2, b // 2, c // 2
    return a, b, c


# --- Section 4.1: vector, axial, dyon -------------------------------------

@pytest.mark.parametrize("N", range(1, 9))
def test_vector_axial_volume_one(N):
    assert lattice_volume(vector(N)) == 1
    assert lattice_volume(axial(N)) == 1


@pytest.mark.parametrize("N", range(1, 9))
def test_vector_axial_degeneracy(N):
    # G[V, A] = 2^{N/2}: N Majorana zero modes
    assert degeneracy_squared(vector(N), axial(N)) == 2 ** N


@pytest.mark.parametrize("N", range(2, 11))
def test_dyon_volume(N):
    # Vol = N/2 for N even, N for N odd
    assert lattice_volume(dyon(N)) == (N // 2 if N % 2 == 0 else N)


@pytest.mark.parametrize("N", range(2, 11))
def test_vector_dyon(N):
    # n_- = 1, Vol Lambda[V, D] = sqrt(N), G = 1 (N even) or sqrt(2) (N odd)
    assert plus_one_multiplicity(vector(N), dyon(N)) == N - 1
    assert degeneracy_squared(vector(N), dyon(N)) == (1 if N % 2 == 0 else 2)


@pytest.mark.parametrize("N", range(2, 11))
def test_axial_dyon(N):
    # G[A, D] = 2^{ceil(N/2) - 1}
    assert degeneracy_squared(axial(N), dyon(N)) == 4 ** (-(-N // 2) - 1)


def test_dyon_from_charges_N4():
    # The N = 4 dyon charges are +-1: left all +1 on the first U(1),
    # right all -1 on it, Cartan-like rows shared.
    Q = [[1, 1, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1], [1, 1, -1, -1]]
    Qbar = [[-1, -1, -1, -1]] + Q[1:]
    assert r_matrix(Q, Qbar) == dyon(4)


# --- Section 4.2: two Dirac fermions, the 3-4-5-0 model -----------------

@pytest.mark.parametrize("second", [((-4, 3), (0, 5)), ((4, -3), (0, 5))])
def test_3450_volume(second):
    left, right = second
    bc = BoundaryCondition([[3, 4], list(left)], [[5, 0], list(right)])
    assert bc.volume == 5
    assert bc.g == "√5"


def test_3450_completion_matrices():
    rot_bc = BoundaryCondition([[3, 4], [-4, 3]], [[5, 0], [0, 5]])
    ref_bc = BoundaryCondition([[3, 4], [4, -3]], [[5, 0], [0, 5]])
    assert rot_bc.R == rot(3, 4, 5)
    assert ref_bc.R == refl(3, 4, 5)


@pytest.mark.parametrize("p,q", [(2, 1), (3, 1), (3, 2), (4, 1), (5, 2), (5, 3), (7, 4), (8, 5)])
def test_euclid_volume(p, q):
    # Vol = p^2 + q^2 if p or q even, (p^2 + q^2)/2 if both odd
    a, b, c = euclid(p, q)
    expected = p * p + q * q if (p % 2 == 0 or q % 2 == 0) else (p * p + q * q) // 2
    assert c == expected
    assert lattice_volume(rot(a, b, c)) == expected
    assert lattice_volume(refl(a, b, c)) == expected


R1, R2 = vector(2), axial(2)
R3, R4 = rot(3, 4, 5), rot(4, 3, 5)

# Ground-state degeneracies on an interval, section 4.2, stored as G^2:
# G = [[1, 2, 2, √2], [2, 1, 4, 3√2], [2, 4, 1, √2], [√2, 3√2, √2, 1]].
G_SQUARED = [
    [1, 4, 4, 2],
    [4, 1, 16, 18],
    [4, 16, 1, 2],
    [2, 18, 2, 1],
]


@pytest.mark.parametrize("i", range(4))
@pytest.mark.parametrize("j", range(4))
def test_3450_degeneracy_table(i, j):
    Rs = [R1, R2, R3, R4]
    assert degeneracy_squared(Rs[i], Rs[j]) == G_SQUARED[i][j]


def test_3450_classes():
    # R1, R2, R3 in class V; R4 in class A
    Rs = [R1, R2, R3, R4]
    cls = [same_class(R1, R) for R in Rs]
    assert cls == [True, True, True, False]


def _class(p, q):
    # same class as the vector iff G[V, R] is an integer
    a, b, c = euclid(p, q)
    return same_class(vector(2), rot(a, b, c))


PAIRS = [(2, 1), (3, 1), (3, 2), (4, 1), (4, 3), (5, 2), (5, 4), (7, 2)]


@pytest.mark.parametrize("pq", PAIRS)
@pytest.mark.parametrize("pq2", PAIRS)
def test_rotation_rotation_formula(pq, pq2):
    # G = 2|pq' - qp'| (same class) or sqrt2 |pq' - qp'| (different classes),
    # stated for rotations with Lambda[R, R'] = {0}.
    (p, q), (pp, qq) = pq, pq2
    if pq == pq2:
        return
    R, Rp = rot(*euclid(p, q)), rot(*euclid(pp, qq))
    k = abs(p * qq - q * pp)
    G2 = degeneracy_squared(R, Rp)
    if _class(p, q) == _class(pp, qq):
        assert G2 == 4 * k * k
    else:
        assert G2 == 2 * k * k


@pytest.mark.parametrize("pq", PAIRS)
@pytest.mark.parametrize("pq2", PAIRS)
def test_rotation_reflection_formula(pq, pq2):
    # det(R^T R') = -1: G = 1 (same class) or sqrt 2 (different classes)
    R, Rp = rot(*euclid(*pq)), refl(*euclid(*pq2))
    G2 = degeneracy_squared(R, Rp)
    assert G2 == (1 if same_class(R, Rp) else 2)


# --- General properties on random rational orthogonal matrices ------------

def cayley(A):
    N = len(A)
    I = la.identity(N, F(1))
    return la.matmul(la.matsub(I, A), la.inverse(la.matadd(I, A)))


def random_orthogonal(N, rng, height=3):
    A = [[F(0)] * N for _ in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            x = F(rng.randint(-height, height), rng.randint(1, height))
            A[i][j], A[j][i] = x, -x
    R = cayley(A)
    if rng.random() < 0.5:
        R[0] = [-x for x in R[0]]
    return R


@pytest.mark.parametrize("seed", range(40))
def test_random_properties(seed):
    rng = random.Random(seed)
    N = rng.randint(2, 5)
    R, Rp = random_orthogonal(N, rng), random_orthogonal(N, rng)
    assert lattice_volume(R) >= 1
    assert degeneracy_squared(R, R) == 1
    G2 = degeneracy_squared(R, Rp)
    assert G2 == degeneracy_squared(Rp, R)
    a, b = la.sqrt_rational(G2)
    assert a.denominator == 1 and b in (1, 2)
