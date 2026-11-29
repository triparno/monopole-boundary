"""Summarise results/stage5_marginal_w<wmax>.tsv per relabelling class.

A class's value is the smallest g^2 among boundaries with Delta <= 2 over its
minimal Z6 sectors. Sectors that did not finish (memory, open, crashed) are
bounded below by monobound.gap2.marginal_g2_lower_bound, and their N - z is
printed; the bound is also
printed for found sectors, where it must not exceed the value found.

    python3 scripts/stage5_marginal_summary.py [--wmax 2]
"""

import argparse
import ast
import csv
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.flux import make_monopole
from monobound.gap2 import marginal_g2_lower_bound
from stage5_three_gen import WITHOUT_Y, relabel_class


def charge_rows(row):
    flux = {}
    for kv in row["flux"].split(", "):
        k, v = kv.split("=")
        flux[k] = Fraction(v)
    return make_monopole(ast.literal_eval(row["x"]), 3, WITHOUT_Y).reduce(flux).charge_rows()


def unpaired_count(Q, Qbar):
    """N - z: movers left after a maximum matching of opposite-charge pairs."""
    N, r = len(Q[0]), len(Q)
    ins, outs = {}, {}
    for i in range(N):
        c = tuple(Q[a][i] for a in range(r))
        ins[c] = ins.get(c, 0) + 1
    for j in range(N):
        c = tuple(Qbar[a][j] for a in range(r))
        outs[c] = outs.get(c, 0) + 1
    return N - sum(min(n, outs.get(tuple(-v for v in c), 0)) for c, n in ins.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmax", type=int, default=2)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "results" / f"stage5_marginal_w{a.wmax}.tsv"), delimiter="\t"))

    classes = {}
    for r in rows:
        x = ast.literal_eval(r["x"])
        c = classes.setdefault(relabel_class(x), {"found": [], "none": 0, "bounds": [], "nz": []})
        if r["status"] == "found":
            g2 = int(r["g2"])
            b = marginal_g2_lower_bound(*charge_rows(r))
            assert b <= g2, (r["task"], b, g2)
            c["found"].append(g2)
        elif r["status"] == "none":
            c["none"] += 1
        else:
            Q, Qbar = charge_rows(r)
            c["bounds"].append(marginal_g2_lower_bound(Q, Qbar))
            c["nz"].append(unpaired_count(Q, Qbar))

    print(f"{len(classes)} classes, {len(rows)} sectors")
    print("classes with Delta <= 2 (smallest g^2 there; bound on unfinished sectors):")
    for cls, c in sorted(classes.items(), key=lambda kv: min(kv[1]["found"]) if kv[1]["found"] else 10**9):
        if c["found"]:
            extra = f", unfinished >= {min(c['bounds'])}" if c["bounds"] else ""
            print(f"  g^2 = {min(c['found']):5d}{extra}  {cls}")
    print("classes with every sector Delta > 2:", sum(1 for c in classes.values() if not c["found"] and not c["bounds"]))
    print("classes not finished, bounded below:")
    for cls, c in classes.items():
        if not c["found"] and c["bounds"]:
            print(f"  g^2 >= {min(c['bounds']):5d} if Delta <= 2, N - z >= {min(c['nz'])}  "
                  f"({c['none']} sector(s) Delta > 2)  {cls}")


if __name__ == "__main__":
    main()
