import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from boundary_stability import delta2_boundaries
from monobound.flux import make_monopole
from stability_g6 import cosets, spectrum
from stage5_three_gen import SIXY3, WITHOUT_Y, sectors


def test_general_dual_reproduces_the_core_spectrum():
    mono = make_monopole(SIXY3, 3, WITHOUT_Y)
    Q, Qbar = mono.reduce(sectors(SIXY3)[1][0]).charge_rows()
    (R,) = delta2_boundaries(Q, Qbar, 8)
    g2, counts, rel, marg = spectrum(Q, R)
    assert g2 == 8
    assert counts == {Fraction(1, 2): 72, Fraction(1): 1800}
    assert rel == [] and len(marg) == 72


def test_cosets_count_is_g2():
    R = [[Fraction(1, 2) if i == j else Fraction(-1, 2) for j in range(4)] for i in range(4)]
    assert len(cosets(R)) == 2
