"""Three generations of Standard Model fermions, flavour-dependent
charges: is the observed hypercharge the cheapest assignment locked to the Z6
centre?

A primitive X, the only abelian factor, is locked to Z6 exactly when
X = 6Y + 6W with W an integer vector; the anomaly conditions on W are solved
for |W| <= --wmax (monobound/atlas_sm.py). Classes are taken up to the
relabellings of X as the only U(1): permutations of the three copies of Q, of
L and of e^c, and of all six copies of u^c and d^c, which share the
representation (3bar, 1). For 6Y itself the minimal g^2 at its Z6 monopoles is
computed exactly; for every other class the search asks whether a completion
with g^2 <= that value exists (denominators up to that value), and records
`bound` when none does. Rows are appended to results/stage5_three_gen.tsv,
and sectors already there are skipped.

Sectors run smallest first. Each worker caps its memory (--mem-per-job, in
GB; default 90% of RAM shared among the workers); a sector that exceeds it is
recorded as `memory` and can be retried alone with more memory, e.g.
--jobs 1 --mem-per-job 48 after deleting its row.

    python3 scripts/stage5_three_gen.py [--wmax 1] [--max-nodes 2000000] [--jobs N]
                                        [--mem-per-job GB] [--fresh]
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monobound.atlas_sm import z6_family
from monobound.completion import minimal_completion
from monobound.flux import make_monopole, minimal_sectors
from monobound.pool import run_tasks
from monobound.survey import fmt_flux

WITHOUT_Y = ("X", "T3L", "T3c", "T8c")
SIXY3 = (1, -4, 2, -3, 6) * 3


def relabel_class(x):
    g = [x[5 * k:5 * k + 5] for k in range(3)]
    return (tuple(sorted(t[0] for t in g)),
            tuple(sorted([t[1] for t in g] + [t[2] for t in g])),
            tuple(sorted(t[3] for t in g)),
            tuple(sorted(t[4] for t in g)))


def sectors(x):
    mono = make_monopole(x, 3, WITHOUT_Y)
    _, secs = minimal_sectors(mono, "X")
    return mono, secs


def run(x, flux, below, max_nodes):
    mono = make_monopole(x, 3, WITHOUT_Y)
    red = mono.reduce(flux)
    Q, Qbar = red.charge_rows()
    t = time.time()
    if below is None:
        r = minimal_completion(Q, Qbar, max_D=12, max_nodes=max_nodes)
        res = (r.volume, r.lower_bound, "exact" if r.exact else "bracket")
    else:
        r = minimal_completion(Q, Qbar, max_D=below - 1, max_nodes=max_nodes, below=below)
        if r.volume is not None:
            res = (r.volume, r.lower_bound, "exact" if r.exact else "bracket")
        else:
            res = (None, r.lower_bound, "bound" if r.complete else "open")
    return x, fmt_flux(flux), red.n_in, res, time.time() - t


def task_size(task):
    x, f = task[0], task[1]
    mono = make_monopole(x, 3, WITHOUT_Y)
    return mono.reduce(f).n_in



def sector_tasks(wmax):
    """The minimal sectors of every locked class with |W| <= wmax other than 6Y,
    as (N, x as text, flux as text, x, flux), in a fixed order: by N, then x."""
    classes = {}
    for x in z6_family(wmax):
        classes.setdefault(relabel_class(x), x)
    out = []
    for c, x in classes.items():
        if c == relabel_class(SIXY3):
            continue
        for f in sectors(x)[1]:
            n = make_monopole(x, 3, WITHOUT_Y).reduce(f).n_in
            out.append((n, str(x), fmt_flux(f), x, f))
    out.sort(key=lambda t: t[:3])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmax", type=int, default=1)
    ap.add_argument("--max-nodes", type=int, default=2_000_000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--mem-per-job", type=float, default=None,
                    help="memory cap per worker in GB (default: 90%% of RAM / jobs)")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    mem = int(a.mem_per_job * 2**30) if a.mem_per_job else None

    out = ROOT / "results" / "stage5_three_gen.tsv"
    out.parent.mkdir(exist_ok=True)
    done = {}
    if out.exists() and not a.fresh:
        for line in open(out).read().splitlines()[1:]:
            f = line.split("\t")
            done[(f[0], f[2])] = f
    header = "x\theight\tflux\tN\tg2\tlower\tstatus\n"

    with open(out, "a" if done else "w") as fh:
        if not done:
            fh.write(header)

        def record(args, status, value):
            x, f = args[0], args[1]
            if status == "ok":
                x, flux, n, (vol, lb, st), dt = value
            else:
                flux, n, vol, lb, st, dt = fmt_flux(f), task_size(args), None, None, status, 0.0
            row = [str(x), str(max(map(abs, x))), flux, str(n), str(vol), str(lb), st]
            fh.write("\t".join(row) + "\n")
            fh.flush()
            done[(row[0], row[2])] = row
            print(f"{relabel_class(x)} N={n} g^2={vol} lower={lb} {st} ({dt:.1f}s)", flush=True)

        def go(tasks):
            todo = [(x, f, b, a.max_nodes) for x, f, b in tasks if (str(x), fmt_flux(f)) not in done]
            todo.sort(key=task_size)
            run_tasks(run, todo, a.jobs, mem, record)

        # the observed hypercharge first, exactly
        _, secs = sectors(SIXY3)
        go([(SIXY3, f, None) for f in secs])
        y_rows = [done[(str(SIXY3), fmt_flux(f))] for f in secs]
        y_best = min(int(r[4]) for r in y_rows if r[4] != "None")
        print(f"6Y on three generations: g^2 = {y_best}", flush=True)

        classes = {}
        for x in z6_family(a.wmax):
            classes.setdefault(relabel_class(x), x)
        others = [x for c, x in classes.items() if c != relabel_class(SIXY3)]
        print(f"{len(others)} other relabelling classes with |W| <= {a.wmax}", flush=True)
        tasks = []
        for x in others:
            _, secs = sectors(x)
            tasks += [(x, f, y_best + 1) for f in secs]
        go(tasks)

    print(f"\nA class is cheaper than or tied with 6Y only if a row shows g^2 <= its value;"
          f" `bound` rows have g^2 > {y_best}; `memory` rows ran out of memory and are open."
          f" Written to {out}")


if __name__ == "__main__":
    main()
