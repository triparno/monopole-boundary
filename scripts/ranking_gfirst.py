"""The other order: g first, then Delta, for 6Y and the class tied with it on g.

On g alone 6Y ties with 6Y + 6(L3 + e3 - L1 - e1): both have smallest
g^2 = 6 at their minimal Z6 monopoles (results/stage5_three_gen.tsv). Ranking
g first, the tie is broken by the smallest Delta among the boundaries with
g^2 = 6. This script computes that Delta for both classes in both sectors.

A boundary with g^2 = Vol Lambda[R] = 6 has 6 Z^N inside Lambda[R], so 6R is
integral. The boundaries are therefore the frames of denominator 6 with volume
6, enumerated by the orbit-reduced completion search with partial frames of
volume above 6 pruned (monobound/orbits.py). For each, Delta is computed
exactly (monobound/rdelta.py). Since 6 is not a power of 2, Delta >= 3, so a
sector stops as soon as a boundary with Delta = 3 turns up; otherwise only
Delta values below the best so far are tested.

The search below each minimal sector is split into subtrees at --split-depth
and run on --jobs cores; each task prints a line when it finishes, and the
summary goes to results/ranking_gfirst.tsv.

    python3 scripts/ranking_gfirst.py [--jobs 12] [--max-T 8] [--split-depth 1]
                                      [--max-nodes N] [--max-seen N] [--x "(...)"]
                                      [--only 6Y tied]

--x adds further classes (a 15-entry tuple, five charges per generation).
"""

import argparse
import ast
import multiprocessing as mp
import sys
import time
from itertools import zip_longest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.completion import frame_volume
from monobound.orbits import OrbitProblem, _split
from monobound.rdelta import delta_of_frame, short_vectors
from monobound.survey import fmt_flux
from stage5_three_gen import SIXY3, relabel_class, sectors

D = 6
VOL = 6
FLOOR = 3          # Delta >= 3 when the volume is not a power of 2
TIED = (1, -4, -4, -9, 0, 1, -4, 2, -3, 6, 1, 2, 2, 3, 12)

_W = {}


def keep_volume(_=None):
    # partial frames are pruned when their volume bound reaches this
    return VOL + 1


def child_for(prob, node, c, z):
    """The child of `node` that adds vector z for out-mover type c: the body of
    OrbitProblem.expand for one vector, so a worker can rebuild a subtree root
    from the vectors along its path without expanding every sibling."""
    chosen, live, need, cap = node
    N = prob.N
    remaining = [t for t in prob.types if need[t] > 0]
    cells = prob.cells_of(chosen)
    child = chosen + [(c, z)]
    new_cap = [cap[i] - z[i] * z[i] for i in range(N)]
    splits = []
    for cell in cells:
        runs = _split(cell, z)
        if len(runs) > 1:
            splits.append((cell, runs, [new_cap[run[0]] for run in runs]))
    new_live = {}
    for d in remaining:
        out = []
        for w in live[d]:
            for w2 in prob._expand(w, splits):
                if sum(a * b for a, b in zip(z, w2)) == 0 and \
                        all(w2[i] * w2[i] <= new_cap[i] for i in range(N)):
                    out.append(w2)
        new_live[d] = out
    new_need = dict(need)
    new_need[c] -= 1
    return (child, new_live, new_need, new_cap)


def sector_rows(x, flux):
    mono, _ = sectors(x)
    return mono.reduce(flux).charge_rows()


def _init(specs, best, lock, max_T):
    _W.update(specs=specs, best=best, lock=lock, max_T=max_T, cache={})


def _problem(sid):
    if sid not in _W["cache"]:
        x, flux = _W["specs"][sid]
        Q, Qbar = sector_rows(x, flux)
        prob = OrbitProblem(Q, Qbar)
        prob.candidates(D)
        _W["cache"] = {sid: (prob, short_vectors(prob.N, _W["max_T"]))}
    return _W["cache"][sid]


def subtree(sid, path, max_nodes, max_seen, basis_budget):
    t0 = time.time()
    prob, short = _problem(sid)
    prob.max_seen = max_seen
    best, lock = _W["best"], _W["lock"]
    st = {"nodes": 0, "frames": 0, "vol6": 0, "below": 0, "truncated": False, "bound": False,
          "deltas": {}}

    node = prob.root(D)
    for c, z in path:
        node = child_for(prob, node, c, z)

    seen = set()

    def rec(node):
        if best[sid] <= FLOOR or st["truncated"]:
            return
        chosen, _, need, _ = node
        if all(v == 0 for v in need.values()):
            st["frames"] += 1
            frame = prob.frame_from(chosen)
            vol = frame_volume(frame, D)
            if vol < VOL:
                st["below"] += 1
            if vol != VOL:
                return
            st["vol6"] += 1
            limit = min(_W["max_T"], best[sid] - 1)
            if limit < FLOOR:
                return
            d, status = delta_of_frame(frame, D, limit, [(n, v) for n, v in short if n <= limit],
                                       basis_budget, vol)
            if status == "bound":
                st["bound"] = True
            if d is not None:
                st["deltas"][d] = st["deltas"].get(d, 0) + 1
                with lock:
                    if d < best[sid]:
                        best[sid] = d
            return
        st["nodes"] += 1
        if st["nodes"] > max_nodes:
            st["truncated"] = True
            return
        for child in prob.expand(D, node, keep_volume, seen):
            rec(child)
            if best[sid] <= FLOOR or st["truncated"]:
                return

    rec(node)
    return sid, path, st, time.time() - t0


def _subtree_star(args):
    return subtree(*args)


def frontier(prob, depth):
    nodes = [((), prob.root(D))]
    if nodes[0][1] is None:
        return []
    for _ in range(depth):
        nxt = []
        for path, node in nodes:
            if all(v == 0 for v in node[2].values()):
                nxt.append((path, node))
                continue
            for child in prob.expand(D, node, keep_volume, set()):
                nxt.append((path + (child[0][-1],), child))
        nodes = nxt
    return [p for p, _ in nodes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--max-T", type=int, default=8)
    ap.add_argument("--split-depth", type=int, default=1)
    ap.add_argument("--max-nodes", type=int, default=10**9)
    ap.add_argument("--max-seen", type=int, default=2_000_000)
    ap.add_argument("--basis-budget", type=int, default=200_000)
    ap.add_argument("--x", action="append", default=[])
    ap.add_argument("--only", nargs="*", default=None, help="class names to run (6Y, tied, x0, ...)")
    a = ap.parse_args()

    classes = [("6Y", SIXY3), ("tied", TIED)] + [(f"x{k}", tuple(ast.literal_eval(s)))
                                                for k, s in enumerate(a.x)]
    if a.only:
        classes = [c for c in classes if c[0] in a.only]
    specs, labels = [], []
    for name, x in classes:
        _, secs = sectors(x)
        for f in secs:
            specs.append((x, f))
            labels.append((name, x, fmt_flux(f)))

    tasks = []
    for sid, (x, f) in enumerate(specs):
        Q, Qbar = sector_rows(x, f)
        prob = OrbitProblem(Q, Qbar)
        paths = frontier(prob, a.split_depth)
        print(f"sector {sid}: {labels[sid][0]} {relabel_class(x)} [{labels[sid][2]}] N={prob.N}: "
              f"{len(paths)} subtrees", flush=True)
        tasks += [(sid, p, a.max_nodes, a.max_seen, a.basis_budget) for p in paths]
    # interleave sectors so that every sector progresses
    by_sector = {}
    for t in tasks:
        by_sector.setdefault(t[0], []).append(t)
    tasks = [t for group in zip_longest(*by_sector.values()) for t in group if t is not None]

    best = mp.Array("i", [a.max_T + 1] * len(specs), lock=False)
    lock = mp.Lock()
    agg = [{"nodes": 0, "frames": 0, "vol6": 0, "below": 0, "truncated": 0, "bound": False,
            "deltas": {}, "done": 0, "total": 0} for _ in specs]
    for t in tasks:
        agg[t[0]]["total"] += 1

    t0 = time.time()
    with mp.Pool(a.jobs, initializer=_init, initargs=(specs, best, lock, a.max_T)) as pool:
        for sid, path, st, dt in pool.imap_unordered(_subtree_star, tasks):
            g = agg[sid]
            g["done"] += 1
            for k in ("nodes", "frames", "vol6", "below"):
                g[k] += st[k]
            g["truncated"] += st["truncated"]
            g["bound"] = g["bound"] or st["bound"]
            for d, n in st["deltas"].items():
                g["deltas"][d] = g["deltas"].get(d, 0) + n
            print(f"[{time.time() - t0:.0f}s] sector {sid}: {st['frames']} frames, "
                  f"{st['vol6']} with g^2 = 6, Delta found {st['deltas'] or '-'}, "
                  f"best Delta so far {best[sid] if best[sid] <= a.max_T else '>' + str(a.max_T)} "
                  f"({g['done']}/{g['total']}, {dt:.0f}s)", flush=True)

    OUT = ROOT / "results" / "ranking_gfirst.tsv"
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as fh:
        fh.write("class\tx\tflux\tframes_g2_6\tmin_delta\tstatus\tbelow_6\tnodes\n")
        for sid, g in enumerate(agg):
            name, x, flux = labels[sid]
            d = best[sid] if best[sid] <= a.max_T else None
            if d == FLOOR:
                status = "exact"              # the smallest value possible
            elif g["truncated"] or g["bound"]:
                status = "open"
            else:
                status = "exact" if d is not None else f"above_{a.max_T}"
            fh.write(f"{name}\t{x}\t{flux}\t{g['vol6']}\t{d}\t{status}\t{g['below']}\t{g['nodes']}\n")
    print(f"\nresults in {OUT}")
    for line in open(OUT).read().splitlines():
        print("  " + line)


if __name__ == "__main__":
    main()
