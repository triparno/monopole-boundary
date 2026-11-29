"""The denominator-2 test for F_Delta <= 2 agrees with the direct gapping search."""

import csv
from fractions import Fraction as F
from pathlib import Path

import pytest

from monobound import linalg as la
from monobound.delta import minimal_gapping
from monobound.flux import make_monopole, minimal_sectors, x_direction
from monobound.gap2 import gapping_le2
from monobound.sm import NAMED

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")
ROOT = Path(__file__).resolve().parent.parent


def parse(f):
    d = {}
    if f != "0":
        for kv in f.split(", "):
            k, v = kv.split("=")
            d[k] = F(v)
    return d


def small_sectors(max_N=7):
    rows = csv.DictReader(open(ROOT / "results" / "stage3_sm.tsv"), delimiter="\t")
    out = []
    for r in rows:
        if r["status"] == "exact" and int(r["N"]) <= max_N:
            gens = None if r["Y"] == "Y" else WITHOUT_Y
            red = make_monopole(eval(r["x"]), 1, gens).reduce(parse(r["flux"]))
            out.append(red.charge_rows())
    return out


def check_found(res, Q, Qbar):
    R = res.R
    N = len(R)
    assert la.matmul(la.transpose(R), R) == la.identity(N, F(1))
    assert la.matmul(la.to_frac(Qbar), R) == la.to_frac(Q)
    # an explicit gapping basis of norm <= 2 exists for this R
    assert minimal_gapping(Q, Qbar, max_T=2).delta is not None


def test_simple_cases():
    assert gapping_le2([[1, 2]], [[2, 1]]).status == "found"      # vector pair, Delta 1
    assert gapping_le2([[3, 4]], [[5, 0]]).status == "none"       # 3-4-5-0, Delta 5


def test_hypercharge_and_mrw():
    mono = make_monopole(NAMED["6Y"], 1, None)
    _, secs = minimal_sectors(mono, x_direction(mono))
    for f in secs:
        Q, Qbar = mono.reduce(f).charge_rows()
        res = gapping_le2(Q, Qbar)
        assert res.status == "found"                              # Callan-Rubakov, Delta 2
        check_found(res, Q, Qbar)
    mono = make_monopole(NAMED["MRW"], 1, WITHOUT_Y)
    Q, Qbar = mono.reduce({"X": 1}).charge_rows()
    assert gapping_le2(Q, Qbar).status == "none"                  # three-flavour dyon, Delta 3


@pytest.mark.parametrize("k", range(len(small_sectors())))
def test_agrees_with_direct_search(k):
    Q, Qbar = small_sectors()[k]
    direct = minimal_gapping(Q, Qbar, max_T=2)
    res = gapping_le2(Q, Qbar)
    assert res.status == ("found" if direct.delta is not None else "none")
    if res.status == "found":
        check_found(res, Q, Qbar)


def test_minimise_hypercharge_one_generation():
    mono = make_monopole(NAMED["6Y"], 1, None)
    _, secs = minimal_sectors(mono, x_direction(mono))
    for f in secs:
        res = gapping_le2(*mono.reduce(f).charge_rows(), minimise=True)
        assert res.status == "found" and res.g2 == 2


@pytest.mark.parametrize("k", range(len(small_sectors())))
def test_minimise_matches_found(k):
    Q, Qbar = small_sectors()[k]
    a, b = gapping_le2(Q, Qbar), gapping_le2(Q, Qbar, minimise=True)
    assert a.status == b.status
    if b.status == "found":
        from monobound import lattice_volume
        assert lattice_volume(b.R) == b.g2 <= lattice_volume(a.R)


@pytest.mark.parametrize("k", range(len(small_sectors())))
def test_lower_bound_below_minimum(k):
    from monobound.gap2 import marginal_g2_lower_bound
    Q, Qbar = small_sectors()[k]
    res = gapping_le2(Q, Qbar, minimise=True)
    if res.status == "found":
        assert marginal_g2_lower_bound(Q, Qbar) <= res.g2


def test_general_proof_steps():
    import subprocess, sys
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "stage5_general_proof.py"),
                          "--wmax", "1", "--vmax", "21"], capture_output=True, text=True, timeout=600)
    assert "all checks passed" in out.stdout, out.stdout + out.stderr
