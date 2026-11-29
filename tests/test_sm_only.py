"""One generation of SM fermions: Y against the MRW hypercharge."""

from fractions import Fraction as F

import pytest

from monobound.completion import minimal_completion
from monobound.delta import minimal_gapping
from monobound.flux import make_monopole, minimal_sectors, x_direction
from monobound.reduce import DEFAULT_GENERATORS

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")


def costs(x, gens):
    mono = make_monopole(x, 1, gens)
    mu, secs = minimal_sectors(mono, x_direction(mono))
    out = []
    for flux in secs:
        Q, Qbar = mono.reduce(flux).charge_rows()
        g, d = minimal_completion(Q, Qbar), minimal_gapping(Q, Qbar)
        assert g.exact and d.exact
        out.append((g.volume, d.delta))
    return mu, min(v for v, _ in out), min(d for _, d in out)


def test_hypercharge_with_y():
    assert costs((1, -4, 2, -3, 6), DEFAULT_GENERATORS) == (F(1, 6), 2, 2)


@pytest.mark.parametrize("x", [(1, -4, 2, -3, 6), (1, 2, -4, -3, 6)])
def test_hypercharge_alone(x):
    # u^c <-> d^c is a relabelling once Y is not preserved
    assert costs(x, WITHOUT_Y) == (F(1, 6), 2, 2)


def test_mrw_alone():
    assert costs((0, 1, -1, 0, 0), WITHOUT_Y) == (1, 3, 3)
