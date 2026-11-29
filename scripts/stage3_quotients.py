"""Y against the MRW hypercharge for each global form SU(3) x SU(2) x U(1) / Gamma,
one generation of Standard Model fermions.

For each quotient Gamma in Z6, Z3, Z2, 1 the minimal admitted monopoles of Y
(alongside Y) and of the MRW hypercharge (in place of Y) are computed: F_g
exactly, or, in sectors with more than --max-N movers, only whether a
completion with g^2 below MRW's value exists (--below). F_Delta likewise up to
--max-N. Rows go to results/stage3_quotients.tsv. Sectors already in that file
are skipped and new rows are appended, so a rerun computes only what is
missing; --fresh starts the file over.

    python3 scripts/stage3_quotients.py [--max-N 12] [--below 4] [--max-nodes 2000000]
                                        [--jobs N] [--fresh]
"""

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from monobound.completion import minimal_completion
from monobound.delta import minimal_gapping
from monobound.flux import make_monopole
from monobound.quotient import minimal_sectors
from monobound.survey import fmt_flux

CANDIDATES = [("6Y", (1, -4, 2, -3, 6, 0), None, "Y6"),
              ("MRW", (0, 1, -1, 0, 0, 0), ("X", "T3L", "T3c", "T8c"), "X")]


def run(label, x, gens, quotient, flux, max_N, below, max_nodes):
    mono = make_monopole(x, 1, gens)
    red = mono.reduce(flux)
    Q, Qbar = red.charge_rows()
    t = time.time()
    if red.n_in <= max_N:
        g = minimal_completion(Q, Qbar, max_nodes=max_nodes)
        d = minimal_gapping(Q, Qbar, max_nodes=max_nodes)
        gtxt = (g.volume, g.lower_bound, "exact" if g.exact else "bracket")
        dtxt = (d.delta, d.lower_bound, "exact" if d.exact else "bracket")
    else:
        g = minimal_completion(Q, Qbar, max_D=below - 1, max_nodes=max_nodes, below=below)
        if g.volume is not None:
            gtxt = (g.volume, g.lower_bound, "exact" if g.exact else "bracket")
        else:
            gtxt = (None, g.lower_bound, "bound" if g.complete else "open")
        dtxt = (None, None, "not run")
    return label, quotient, fmt_flux(flux), red.n_in, gtxt, dtxt, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-N", type=int, default=12)
    ap.add_argument("--below", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=2_000_000)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()

    tasks = []
    for label, x, gens, along in CANDIDATES:
        mono = make_monopole(x, 1, gens)
        for q in ("Z6", "Z3", "Z2", "1"):
            mu, secs = minimal_sectors(mono, along, q)
            tasks += [(label, x, gens, q, f) for f in secs]
    out = ROOT / "results" / "stage3_quotients.tsv"
    out.parent.mkdir(exist_ok=True)
    header = "label\tquotient\tflux\tN\tg2\tg2_lower\tg2_status\tdelta\tdelta_lower\tdelta_status\n"
    done = set()
    if out.exists() and not a.fresh:
        for line in open(out).read().splitlines()[1:]:
            label, q, flux = line.split("\t")[:3]
            done.add((label, q, flux))
    tasks = [t for t in tasks if (t[0], t[3], fmt_flux(t[4])) not in done]
    print(f"{len(done)} sectors already in {out.name}, {len(tasks)} to run", flush=True)
    mode = "a" if done else "w"
    with open(out, mode) as fh, ProcessPoolExecutor(max_workers=a.jobs) as ex:
        if mode == "w":
            fh.write(header)
        futs = [ex.submit(run, *t, a.max_N, a.below, a.max_nodes) for t in tasks]
        for f in as_completed(futs):
            label, q, flux, n, g, d, dt = f.result()
            fh.write("\t".join(str(v) for v in (label, q, flux, n, *g, *d)) + "\n")
            fh.flush()
            print(f"{label:4s} {q:3s} [{flux}] N={n} g^2={g[0]} (lower {g[1]}, {g[2]}) "
                  f"Delta={d[0]} ({d[2]}) {dt:.1f}s", flush=True)
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
