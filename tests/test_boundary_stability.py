import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import dual_vectors
from monobound.flux import make_monopole
from monobound.gap2 import gapping_le2
from stage5_three_gen import SIXY3, WITHOUT_Y, sectors


def test_one_generation_d4_dual():
    # R = 1 - J/2 on four movers: Lambda = D4, Lambda* = D4*, 8 + 16 vectors of norm 1
    R = [[Fraction(1, 2) if i == j else Fraction(-1, 2) for j in range(4)] for i in range(4)]
    mus, rank = dual_vectors(R, max_norm=1)
    assert rank == 1 and len(mus) == 24


def test_6y_core_has_no_relevant_symmetric_operator():
    _, secs = sectors(SIXY3)
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    for flux in secs:
        Q, Qbar = mono.reduce(flux).charge_rows()
        R = gapping_le2(Q, Qbar, minimise=True).R
        mus, _ = dual_vectors(R, max_norm=Fraction(3, 2))
        for mu in mus:
            assert any(sum(Q[a][i] * mu[i] for i in range(len(mu))) != 0 for a in range(len(Q)))


def test_6y_delta2_g8_unique_and_marginal_families():
    from boundary_stability import delta2_boundaries, root_components, spectrum
    _, secs = sectors(SIXY3)
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    for flux in secs:
        Q, Qbar = mono.reduce(flux).charge_rows()
        bounds = delta2_boundaries(Q, Qbar, 8)
        assert len(bounds) == 1
        _, _, relevant, fam = spectrum(Q, bounds[0])
        assert relevant == []
        for v in fam.values():
            closed, comps = root_components(v)
            assert closed and comps == [(6, 2)] * 4
