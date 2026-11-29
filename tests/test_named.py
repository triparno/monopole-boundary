"""Named U(1)s through the reduction: which unit-flux sectors admit a
symmetric boundary, and the MRW boundary built from the reducer's output."""

import pytest

from monobound import BoundaryCondition, dyon
from monobound.reduce import DEFAULT_GENERATORS, Monopole
from monobound.sm import NAMED, lepton_flavour_difference

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")


def failing(mono):
    return [g for g in mono.generators if not mono.reduce({g: 1}).admits_symmetric_boundary()]


@pytest.mark.parametrize("name", ["6Y"])
def test_with_hypercharge_pass(name):
    assert failing(Monopole(NAMED[name])) == []


@pytest.mark.parametrize("name", ["3B", "L"])
def test_baryon_lepton_fail_on_y_and_su2_flux(name):
    # B Y^2 and B SU(2)^2 are both non-zero (and likewise for L)
    assert failing(Monopole(NAMED[name])) == ["X", "Y6", "T3L"]
    assert failing(Monopole(NAMED[name], 1, WITHOUT_Y)) == ["X", "T3L"]


@pytest.mark.parametrize("name", ["MRW", "T3R quark"])
def test_alternative_hypercharges(name):
    # anomaly-free in place of Y, anomalous alongside it (X Y^2 != 0)
    assert failing(Monopole(NAMED[name], 1, WITHOUT_Y)) == []
    assert failing(Monopole(NAMED[name])) == ["X", "Y6"]


@pytest.mark.parametrize("i,j", [(0, 1), (0, 2), (1, 2)])
def test_lepton_flavour_differences(i, j):
    mono = Monopole(lepton_flavour_difference(i, j), 3)
    assert failing(mono) == []


def test_mrw_dyon_from_reducer():
    mono = Monopole(NAMED["MRW"], 1, ("X", "T3c", "T8c"))
    red = mono.reduce({"X": 1})
    assert (red.n_in, red.n_out) == (3, 3)
    assert red.admits_symmetric_boundary()
    Q, Qbar = red.charge_rows()
    bc = BoundaryCondition(Q, Qbar)
    assert bc.R == dyon(3)
    assert bc.g == "√3"
