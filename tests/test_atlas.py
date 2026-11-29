"""Three-generation anomaly-free vectors and the survey runner."""

from monobound import anomaly
from monobound.survey import summarise


def test_summary_flags_open_sectors():
    rows = [
        ("a", 1, (1, 0), "Y", "X=1", 4, 2, 2, "exact"),
        ("a", 1, (1, 0), "Y", "X=1, Y6=1/2", 20, None, None, "skipped"),
        ("b", 1, (0, 1), "Y", "X=1", 1, 1, 1, "exact"),
        ("b", 1, (0, 1), "Y", "X=1, T3c=1/2", 30, None, None, "skipped"),
        ("c", 1, (1, 1), "Y", "X=1", 4, 3, 3, "exact"),
        ("c", 1, (1, 1), "Y", "X=1, Y6=1/2", 20, None, 3, "bound"),
    ]
    out = {r[2]: r for r in summarise(rows)}
    assert out["a"][4] == 2 and out["a"][7] is True     # could still go lower
    assert out["b"][4] == 1 and out["b"][7] is False    # 1 is the floor
    assert out["c"][4] == 3 and out["c"][7] is False    # bounded at its best


def test_sm_extension_count():
    from monobound.atlas_sm import extensions
    # Allanach, Davighi and Melville (arXiv:1812.04602), Standard Model fermions,
    # Q_max = 1: 8 solutions with zero.
    assert len(extensions(1)) + 1 == 8


def test_three_generation_z6_family_is_anomaly_free():
    from monobound.atlas_sm import z6_family
    fam = z6_family(1)
    assert (1, -4, 2, -3, 6) * 3 in fam
    for x in fam:
        c = anomaly.coefficients(x, 3)
        assert all(c[k] == 0 for k in ("X^3", "X grav", "X SU2^2", "X SU3^2"))
