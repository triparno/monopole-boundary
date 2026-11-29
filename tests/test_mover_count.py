import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from mover_count import F3, n_and_z
from stage5_three_gen import SIXY3


def test_6y_and_f3_mover_counts():
    assert n_and_z(SIXY3) == [(12, 0), (12, 0)]
    assert n_and_z(F3) == [(13, 1), (13, 1)]
