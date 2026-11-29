"""Marginally gapped monopole cores of the Z6-locked three-generation classes.

For every class X = 6Y + 6W locked to Z6 with |W| <= --wmax, and for 6Y
itself, at each minimal Z6 monopole: whether a symmetric gapping set with
Delta <= 2 exists (6Y's value), and the smallest g^2 among the boundaries that
have one. Both are exact, through completions of denominator 2
(monobound/gap2.py). Status `found` means F_Delta <= 2 and g2 is that smallest
g^2; `none` proves F_Delta > 2; `open` means the node budget ran out.

6Y's two sectors run first, as a check (both `found`, g2 = 8). The other tasks
are in the order of `sector_tasks` in scripts/stage5_three_gen.py for the same
--wmax, which --list prints. Rows
are appended to results/stage5_marginal_w<wmax>.tsv as tasks finish, and tasks
already there are skipped.

    python3 scripts/stage5_gap2.py [--wmax 1] [--list] [--only 0 1 ...] [--jobs N]
                                   [--max-nodes N] [--max-seen N] [--progress 60]

--only takes indices from --list (Y's sectors are always run
first unless already in the file). --progress prints a line per running task
every that many seconds.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.flux import make_monopole
from monobound.gap2 import gapping_le2
from monobound.pool import run_tasks
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, WITHOUT_Y, relabel_class, sector_tasks, sectors

HEADER = "task\tx\tflux\tN\tstatus\tg2\tframes\tnodes\tseconds\n"


def run(name, x, flux, max_nodes, max_seen, progress):
    red = make_monopole(x, 3, WITHOUT_Y).reduce(flux)
    Q, Qbar = red.charge_rows()
    t = time.time()
    res = gapping_le2(Q, Qbar, max_nodes=max_nodes, max_seen=max_seen,
                      progress_every=progress, label=f"{name} N={red.n_in}", minimise=True)
    return (name, x, fmt_flux(flux), red.n_in, res.status, res.g2, res.frames, res.nodes,
            time.time() - t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmax", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    ap.add_argument("--list", action="store_true", help="print the task indices and exit")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--max-nodes", type=int, default=10**9)
    ap.add_argument("--max-seen", type=int, default=5_000_000)
    ap.add_argument("--progress", type=float, default=60.0)
    a = ap.parse_args()

    if a.list:
        for i, (n, xs, fs, x, f) in enumerate(sector_tasks(a.wmax)):
            print(f"{i}\tN={n}\t{relabel_class(x)}\t[{fs}]")
        return

    todo = [(f"Y{k}", SIXY3, f) for k, f in enumerate(sectors(SIXY3)[1])]
    for i, (n, xs, fs, x, f) in enumerate(sector_tasks(a.wmax)):
        if a.only is None or i in a.only:
            todo.append((str(i), x, f))

    OUT = ROOT / "results" / f"stage5_marginal_w{a.wmax}.tsv"
    done = set()
    if OUT.exists():
        done = {line.split("\t")[0] for line in open(OUT).read().splitlines()[1:]}
    todo = [t for t in todo if t[0] not in done]
    OUT.parent.mkdir(exist_ok=True)
    print(f"{len(todo)} task(s) to run; results in {OUT}", flush=True)

    with open(OUT, "a" if done else "w") as fh:
        if not done:
            fh.write(HEADER)
            fh.flush()

        def record(args, status, value):
            if status == "ok":
                name, x, flux, n, st, g2, frames, nodes, dt = value
            else:
                name, x, f = args[0], args[1], args[2]
                flux, n, st, g2, frames, nodes, dt = fmt_flux(f), "?", status, None, 0, 0, 0.0
            fh.write("\t".join(str(v) for v in (name, x, flux, n, st, g2, frames, nodes,
                                                 round(dt))) + "\n")
            fh.flush()
            print(f"task {name}: N={n} {relabel_class(x)} [{flux}] -> {st}"
                  f"{f', g^2 = {g2}' if g2 else ''} ({frames} frames, {nodes} nodes, {dt:.0f}s)",
                  flush=True)

        run_tasks(run, [(name, x, f, a.max_nodes, a.max_seen, a.progress) for name, x, f in todo],
                  a.jobs, None, record)


if __name__ == "__main__":
    main()
