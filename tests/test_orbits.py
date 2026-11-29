"""The orbit-reduced completion search agrees with the unreduced one."""

import random
from fractions import Fraction as F

import pytest

from monobound import lattice_volume
from monobound import linalg as la
from monobound.completion import _candidates, minimal_completion
from monobound.flux import make_monopole, minimal_sectors, x_direction
from monobound.orbits import OrbitProblem, _orbit_size, sorted_candidates
from monobound.sm import NAMED

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")


def sectors(x, gens, max_N=6):
    """Charge rows of the minimal sectors with at most max_N movers."""
    mono = make_monopole(x, 1, gens)
    _, secs = minimal_sectors(mono, x_direction(mono))
    reds = [mono.reduce(f) for f in secs]
    return [r.charge_rows() for r in reds if r.n_in <= max_N]


CASES = [(NAMED["6Y"], None), (NAMED["6Y"], WITHOUT_Y), (NAMED["MRW"], WITHOUT_Y),
         ((1, 2, -4, -3, 6), WITHOUT_Y)]


@pytest.mark.parametrize("x,gens", CASES)
def test_same_minimum(x, gens):
    for Q, Qbar in sectors(x, gens):
        a = minimal_completion(Q, Qbar, orbits=False)
        b = minimal_completion(Q, Qbar, orbits=True)
        assert a.volume == b.volume and b.exact
        assert la.matmul(la.to_frac(Qbar), b.R) == la.to_frac(Q)
        assert lattice_volume(b.R) == b.volume


@pytest.mark.parametrize("x,gens", CASES[:3])
def test_representatives_cover_every_candidate(x, gens):
    for Q, Qbar in sectors(x, gens):
        prob = OrbitProblem(Q, Qbar)
        for D in (1, 2, 3):
            for c in prob.types:
                full = _candidates(Q, c, D)
                reps = sorted_candidates(Q, c, D, prob.root_cells)
                assert sum(_orbit_size(z, prob.root_cells) for z in reps) == len(full)


def test_below_bound_agrees():
    for Q, Qbar in sectors(NAMED["MRW"], WITHOUT_Y):
        a = minimal_completion(Q, Qbar, below=3, orbits=False)
        b = minimal_completion(Q, Qbar, below=3, orbits=True)
        assert (a.volume, a.lower_bound, a.complete) == (b.volume, b.lower_bound, b.complete)


@pytest.mark.parametrize("x,gens", CASES)
def test_streaming_same_minimum(x, gens):
    for Q, Qbar in sectors(x, gens):
        a = minimal_completion(Q, Qbar)
        b = minimal_completion(Q, Qbar, stream_depth=2)
        assert a.volume == b.volume and b.exact
        assert la.matmul(la.to_frac(Qbar), b.R) == la.to_frac(Q)


def test_streaming_below_bound_agrees():
    for Q, Qbar in sectors(NAMED["MRW"], WITHOUT_Y):
        a = minimal_completion(Q, Qbar, below=3)
        b = minimal_completion(Q, Qbar, below=3, stream_depth=2)
        assert (a.volume, a.lower_bound, a.complete) == (b.volume, b.lower_bound, b.complete)


def test_memory_error_falls_back_to_streaming(monkeypatch):
    import monobound.orbits as orbits

    def boom(self, D):
        raise MemoryError
    monkeypatch.setattr(orbits.OrbitProblem, "candidates", boom)
    Q, Qbar = sectors(NAMED["MRW"], WITHOUT_Y)[0]
    assert minimal_completion(Q, Qbar).volume == 3
