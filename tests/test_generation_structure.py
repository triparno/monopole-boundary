import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import delta2_boundaries
from generation_structure import (TIED, blocks, content, describe, flavour,
                                  g2_6_boundaries)
from monobound.completion import minimal_completion
from monobound.flux import make_monopole
from stage5_three_gen import SIXY3, WITHOUT_Y, sectors


def setup(sector):
    flux = sectors(SIXY3)[1][sector]
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    mono1 = make_monopole(SIXY3[:5], 1, WITHOUT_Y)
    Q1, Qb1 = mono1.reduce(flux).charge_rows()
    Q, Qbar = mono.reduce(flux).charge_rows()
    return Q, Qbar, Q1, Qb1


def test_one_generation_minimum_is_two():
    for sector in (0, 1):
        _, _, Q1, Qb1 = setup(sector)
        res = minimal_completion(Q1, Qb1)
        assert res.exact and res.volume == 2


def test_g8_boundary_is_three_one_generation_blocks():
    Q, Qbar, Q1, Qb1 = setup(0)
    gin, gout = content(Q1, range(4)), content(Qb1, range(4))
    (R,) = delta2_boundaries(Q, Qbar, 8)
    assert describe(R, Q, Qbar, gin, gout, 2) == [(4, 4, 1, 2)] * 3


def test_g6_boundaries_join_all_movers():
    Q, Qbar, _, _ = setup(0)
    b6 = g2_6_boundaries(Q, Qbar)
    assert len(b6) == 4
    for R in b6:
        assert len(blocks(R)) == 1


def test_flavour_groups():
    assert sorted(n for _, n in flavour(SIXY3)) == [3] * 5
    assert sorted(n for _, n in flavour(TIED)) == [1] * 6 + [3] * 3
