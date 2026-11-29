"""F_g and F_Delta at the minimal X monopoles for one generation of Standard
Model fermions.

Candidates are every primitive vector (Q, u^c, d^c, L, e^c) with charges up to
--height that cancels the anomalies, in two settings: alongside Y (all mixed
anomalies with Y as well), and as the only abelian factor (X in place of Y).

    python3 scripts/stage3_sm.py [--height 6] [--max-N 12] [--max-nodes 500000] [--jobs N]

Rows go to results/stage3_sm.tsv as sectors finish.
"""

import argparse
import os
import sys
from itertools import product
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monobound import anomaly, survey
from monobound.reduce import DEFAULT_GENERATORS

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")
WITH_Y_TERMS = ("X^3", "X^2 Y", "X Y^2", "X grav", "X SU2^2", "X SU3^2")
ALONE_TERMS = ("X^3", "X grav", "X SU2^2", "X SU3^2")
LABELS = {(1, -4, 2, -3, 6): "6Y", (1, 2, -4, -3, 6): "6Y, u<->d",
          (0, 1, -1, 0, 0): "MRW"}


def candidates(height):
    """(label, x, generators) for anomaly-free primitive vectors, one per sign."""
    with_y, alone = [], []
    for v in product(range(-height, height + 1), repeat=5):
        if not any(v):
            continue
        g = 0
        for c in v:
            g = gcd(g, c)
        if g != 1 or next(c for c in v if c) < 0:
            continue
        x = tuple(v)
        c = anomaly.coefficients(x, 1)
        if all(c[k] == 0 for k in WITH_Y_TERMS):
            with_y.append((LABELS.get(x, ""), x, DEFAULT_GENERATORS))
        if all(c[k] == 0 for k in ALONE_TERMS):
            alone.append((LABELS.get(x, ""), x, WITHOUT_Y))
    return with_y + alone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=6)
    ap.add_argument("--max-D", type=int, default=10)
    ap.add_argument("--max-T", type=int, default=8)
    ap.add_argument("--max-nodes", type=int, default=500_000)
    ap.add_argument("--max-N", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()

    cands = candidates(a.height)
    for label, x, gens in cands:
        print(f"  {'with Y' if 'Y6' in gens else 'alone '} {label:10s} {x[:5]}")
    entries = [(label, x, 1, gens) for label, x, gens in cands]
    tasks = survey.sector_tasks(entries)
    print(f"{len(cands)} candidates, {len(tasks)} sectors", flush=True)
    out = ROOT / "results" / "stage3_sm.tsv"
    rows = survey.run(tasks, out, a.max_D, a.max_nodes, a.max_N, a.jobs, delta=True, max_T=a.max_T)
    survey.print_summary(rows)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
