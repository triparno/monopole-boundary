from fractions import Fraction

from monobound.delta import basis_covering_minimum
from monobound.rdelta import delta_of_frame, short_vectors, _CyclicLattice


def dyon_frame(N, D):
    # R = 1 - (2/N) J with D R integral
    return [[D * int(i == j) - (2 * D) // N for i in range(N)] for j in range(N)]


def test_callan_rubakov():
    assert delta_of_frame(dyon_frame(4, 2), 2, 4) == (2, "exact")


def test_mrw():
    assert delta_of_frame(dyon_frame(3, 3), 3, 4) == (3, "exact")


def test_six_flavour_dyon_against_direct():
    fr = dyon_frame(6, 3)
    R = [[Fraction(v, 3) for v in row] for row in fr]
    d, st = delta_of_frame(fr, 3, 6)
    assert st == "exact" and d == basis_covering_minimum(R, max_T=6)


def test_short_vector_count():
    # one per sign: norm 1: N, norm 2: N(N-1)*2/2 + 0 (2e_i has norm 4)
    s = dict(short_vectors(5, 2))
    assert len(s[1]) == 5 and len(s[2]) == 20


def test_cyclic_coordinates_without_unit_entry():
    # c = (3, 2, 0) mod 6: no unit entry; coordinates must be integral and unimodular
    lat = _CyclicLattice([3, 2, 0], 6)
    for v in [((0, 2),), ((1, 3),), ((2, 1),), ((0, 2), (1, 3)), ((0, 4), (1, -3), (2, 5))]:
        assert lat.member(v)
        x = lat.coords(v)
        assert all(isinstance(a, int) for a in x)


def test_cyclic_coordinates_are_unimodular():
    import random
    from monobound import linalg as la
    from monobound.rdelta import _GenericLattice, _cyclic_generator
    rng = random.Random(3)
    checked = 0
    for _ in range(40):
        N = 5
        c0 = [rng.choice([0, 2, 3, 4, 1, 5]) for _ in range(N)]
        frame = [[k * c0[i] + 6 * rng.randrange(-1, 2) for i in range(N)]
                 for k in [1] + [rng.randrange(6) for _ in range(N - 1)]]
        gen = _GenericLattice(frame, 6)
        vol = abs(la.det(gen.B))
        c = _cyclic_generator(frame, 6, vol)
        if vol == 1:
            continue
        assert c is not None
        checked += 1
        lat = _CyclicLattice(c, int(vol))
        cols = [[gen.B[i][j] for i in range(N)] for j in range(N)]
        X = []
        for col in cols:
            sp = tuple((i, v) for i, v in enumerate(col) if v)
            assert lat.member(sp)
            X.append(lat.coords(sp))
        assert abs(la.det(X)) == 1
    assert checked > 20


def test_brandt_neri_stability():
    from fractions import Fraction as F
    from monobound.quotient import brandt_neri_stable
    assert brandt_neri_stable({"T3L": F(1, 2), "T3c": 0, "T8c": F(1, 3)})
    assert brandt_neri_stable({"T3L": F(1, 2), "T3c": F(1, 2), "T8c": F(-1, 6)})
    assert not brandt_neri_stable({"T3c": F(1, 2), "T8c": F(1, 2)})   # a gluon with |q| = 2
    assert not brandt_neri_stable({"T3L": F(3, 2)})
