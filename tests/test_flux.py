"""Dirac-allowed fluxes and the minimal X monopoles."""

from fractions import Fraction as F

from monobound.flux import is_allowed, make_monopole, minimal_sectors, x_direction
from monobound.sm import NAMED

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")


def test_six_y_reduces_to_hypercharge():
    mono = make_monopole(NAMED["6Y"])
    assert "X" not in mono.generators
    assert x_direction(mono) == "Y6"


def test_z6_minimal_hypercharge_monopole():
    mono = make_monopole(NAMED["6Y"])
    assert is_allowed(mono, {"Y6": F(1, 6), "T3L": F(1, 2), "T8c": F(1, 3)})
    assert not is_allowed(mono, {"Y6": F(1, 6)})
    mu, secs = minimal_sectors(mono, "Y6")
    assert mu == F(1, 6)
    assert {"Y6": F(1, 6), "T3L": F(1, 2), "T3c": F(0), "T8c": F(1, 3)} in secs


def test_gluon_quantisation():
    mono = make_monopole(NAMED["MRW"], 1, WITHOUT_Y)
    # colour flux alone must keep gluon charges integral
    assert not is_allowed(mono, {"T3c": F(1, 2)})
    assert is_allowed(mono, {"T3c": F(1, 2), "T8c": F(1, 2)})


def test_minimal_x_flux_values():
    assert minimal_sectors(make_monopole(NAMED["MRW"], 1, WITHOUT_Y))[0] == 1
    assert minimal_sectors(make_monopole(NAMED["6Y"], 1, WITHOUT_Y))[0] == F(1, 6)


def test_minimal_sectors_are_allowed():
    for name, gens in [("6Y", None), ("6Y", WITHOUT_Y), ("MRW", WITHOUT_Y)]:
        mono = make_monopole(NAMED[name], 1, gens)
        _, secs = minimal_sectors(mono, x_direction(mono))
        assert secs and all(is_allowed(mono, m) for m in secs)
