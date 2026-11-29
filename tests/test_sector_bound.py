import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_non_minimal_sector_bounded_for_all_w():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "sector_bound.py")],
                         capture_output=True, text=True, check=True).stdout
    assert "every non-minimal sector with nonzero X flux has N - z >= 13 for every W" in out
    assert "Brandt-Neri stable: [('0', '0', '0')]" in out
    assert "N = [12] over the 258 classes with |W_i| <= 2; 111 reach Delta = 2, g^2 = 8" in out
