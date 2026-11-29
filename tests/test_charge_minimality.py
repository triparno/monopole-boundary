import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from charge_minimality import competitors, SIZES
from monobound.atlas_sm import z6_family
from stage5_three_gen import SIXY3, relabel_class

TIED = (1, -4, -4, -9, 0, 1, -4, 2, -3, 6, 1, 2, 2, 3, 12)


def test_6y_unique_minimum():
    for name in SIZES:
        _, _, _, rows = competitors(name)
        assert [relabel_class(x) for _, x in rows] == [relabel_class(SIXY3)]


def test_box_search_matches_family_enumeration():
    # with the bound raised to 12 the box search finds the class tied with 6Y
    # on g, and every class of the |W| <= 2 enumeration with max|x| <= 12
    _, _, _, rows = competitors("max", bound=12)
    found = {relabel_class(x) for _, x in rows}
    assert relabel_class(TIED) in found
    family = {relabel_class(x) for x in z6_family(2) if max(map(abs, x)) <= 12}
    assert family <= found
