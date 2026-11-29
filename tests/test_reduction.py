"""Gate for stage 2: the flux expansion of the monopole reduction returns the
4d anomaly polynomial, computed independently from representation data."""

import random
from fractions import Fraction
from itertools import product

import pytest

from monobound import anomaly
from monobound.reduce import DEFAULT_GENERATORS, Monopole, unit_fluxes

GEN_SETS = [
    DEFAULT_GENERATORS,
    ("X", "T3L", "T3c", "T8c"),
    ("X", "Y6"),
    ("X", "Y6", "T3L"),
]


def random_x(rng, ngen, height=5):
    n = rng.choice([5, 5 * ngen])
    return tuple(rng.randint(-height, height) for _ in range(n))


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("ngen", [1, 3])
@pytest.mark.parametrize("gens", GEN_SETS)
def test_tensor_matches_anomaly_polynomial(seed, ngen, gens):
    rng = random.Random(seed)
    x = random_x(rng, ngen)
    mono = Monopole(x, ngen, gens)
    assert mono.anomaly_tensor() == anomaly.cartan_tensor(x, gens, ngen)
    assert mono.gravitational() == anomaly.gravitational(x, gens, ngen)


@pytest.mark.parametrize("seed", range(30))
@pytest.mark.parametrize("ngen", [1, 3])
def test_flux_expansion(seed, ngen):
    """A_ab(m) = sum_c m_c T_cab and sum_i q_i(m) = m . grav, at random fluxes."""
    rng = random.Random(1000 + seed)
    x = random_x(rng, ngen)
    mono = Monopole(x, ngen)
    G = mono.generators
    T = anomaly.cartan_tensor(x, G, ngen)
    grav = anomaly.gravitational(x, G, ngen)
    m = {g: rng.randint(-3, 3) for g in G}
    red = mono.reduce(m)
    A = red.anomaly_matrix()
    for a, b in product(G, repeat=2):
        assert A[(a, b)] == sum(m[c] * T[(c, a, b)] for c in G)
    assert red.gravitational() == sum(m[c] * grav[c] for c in G)
    assert red.n_in - red.n_out == red.gravitational()


@pytest.mark.parametrize("seed", range(30))
def test_unit_fluxes_recover_every_coefficient(seed):
    """Unit fluxes read off each slice T_c.. of the tensor."""
    rng = random.Random(2000 + seed)
    x = random_x(rng, 1)
    mono = Monopole(x)
    T = anomaly.cartan_tensor(x, mono.generators)
    for c, m in unit_fluxes(mono).items():
        A = mono.reduce(m).anomaly_matrix()
        for (a, b), v in A.items():
            assert v == T[(c, a, b)]


def test_six_y_unit_flux_mode_count():
    red = Monopole((1, -4, 2, -3, 6)).reduce({"Y6": 1})
    assert (red.n_in, red.n_out) == (18, 18)


def test_z6_minimal_flux_is_quantised():
    mono = Monopole((1, -4, 2, -3, 6))
    z6 = {"Y6": Fraction(1, 6), "T3L": Fraction(1, 2), "T8c": Fraction(1, 3)}
    assert mono.is_quantised(z6)
    assert not mono.is_quantised({"Y6": Fraction(1, 6)})
    assert mono.reduce(z6).admits_symmetric_boundary()


def _anomaly_free(x, gens, ngen):
    return (all(v == 0 for v in anomaly.cartan_tensor(x, gens, ngen).values())
            and all(v == 0 for v in anomaly.gravitational(x, gens, ngen).values()))


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("gens", GEN_SETS)
def test_boundary_iff_anomaly_free(seed, gens):
    """Symmetric boundary in every flux sector of a box <=> anomaly-free."""
    rng = random.Random(3000 + seed)
    # mix random vectors with multiples of 6Y and of MRW, which are anomaly-free
    # alongside Y and in place of Y respectively
    if seed % 4 == 1:
        x = tuple(rng.randint(1, 3) * u for u in (1, -4, 2, -3, 6))
    elif seed % 4 == 3:
        x = tuple(rng.randint(1, 3) * u for u in (0, 1, -1, 0, 0))
    else:
        x = random_x(rng, 1, height=3)
    mono = Monopole(x, 1, gens)
    box = [dict(zip(gens, m)) for m in product(range(-1, 2), repeat=len(gens))]
    always = all(mono.reduce(m).admits_symmetric_boundary() for m in box)
    assert always == _anomaly_free(x, gens, 1)
