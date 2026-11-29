"""Three-generation assignments locked to only part of the centre.

X is the only abelian factor, three generations. A primitive
anomaly-free X is locked to

  * Z2 (the SU(2) centre) when X is odd on Q and L and even on u^c, d^c, e^c;
  * Z3 (the SU(3) centre) when, up to the sign of X, X = 1 mod 3 on Q,
    2 mod 3 on u^c and d^c, and 0 mod 3 on L and e^c;
  * Z6 when both hold, X = 6Y + 6W (scripts/stage5_gap2.py).

This script takes the classes locked to exactly Z2 or exactly Z3 with
|charges| <= --height, finds their minimal monopoles in the faithful group
SU(3) x SU(2) x U(1) / Gamma, and compares their cores with 6Y's (Delta = 2,
g^2 = 8). For every sector it records N, the number z of opposite-charge pairs,
the lower bound g^2 >= 2^ceil((N - z)/4) at Delta <= 2, and, when that bound
is at most --check-below, the exact result of the Delta <= 2 test with the
smallest g^2 (monobound/gap2.py). As for Z6, a class's cost is that of its
cheapest minimal sector, so a class ties or beats 6Y when one of its sectors
has Delta <= 2 with g^2 <= 8.

Rows go to results/locking_partial_<quotient>_h<height>.tsv.

    python3 scripts/locking_partial.py --quotient Z3 --height 9 [--jobs 12]
    python3 scripts/locking_partial.py --quotient Z2 --height 7 [--jobs 12]
"""

import argparse
import os
import sys
import time
from itertools import product
from math import gcd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from monobound.flux import make_monopole
from monobound.gap2 import gapping_le2, marginal_g2_lower_bound
from monobound.pool import run_tasks
from monobound.quotient import minimal_sectors
from monobound.survey import fmt_flux
from stage5_three_gen import WITHOUT_Y, relabel_class

# species order (Q, u^c, d^c, L, e^c); dimensions (colour, weak)
DIMS = [(3, 2), (3, 1), (3, 1), (1, 2), (1, 1)]


def terms(t):
    su3 = su2 = grav = cube = 0
    for (d3, d2), q in zip(DIMS, t):
        if d3 > 1:
            su3 += d2 * q
        if d2 > 1:
            su2 += d3 * q
        grav += d3 * d2 * q
        cube += d3 * d2 * q ** 3
    return (su3, su2, grav, cube)


def z2_locked(t):
    return all(q % 2 == 1 for q in (t[0], t[3])) and all(q % 2 == 0 for q in (t[1], t[2], t[4]))


def z3_locked(t, c=1):
    return (t[0] % 3 == c % 3 and t[1] % 3 == (-c) % 3 and t[2] % 3 == (-c) % 3
            and t[3] % 3 == 0 and t[4] % 3 == 0)


def species_values(quotient, h):
    r = range(-h, h + 1)
    if quotient == "Z2":
        odd = [q for q in r if q % 2]
        even = [q for q in r if q % 2 == 0]
        return [odd, even, even, odd, even]
    one = [q for q in r if q % 3 == 1]
    two = [q for q in r if q % 3 == 2]
    zero = [q for q in r if q % 3 == 0]
    return [one, two, two, zero, zero]


def flat(gens):
    out = []
    for t in gens:
        out += list(t)
    return tuple(out)


def canonical(x, signs):
    return min(relabel_class(tuple(s * c for c in x)) for s in signs)


_E = {}


def _enum_init(quotient, h):
    vals = species_values(quotient, h)
    tuples = list(product(*vals))
    tab = {t: terms(t) for t in tuples}
    by = {}
    for t, a in tab.items():
        by.setdefault(a, []).append(t)
    _E.update(quotient=quotient, tuples=tuples, tab=tab, by=by,
              signs=(1, -1) if quotient == "Z2" else (1,))


def _enum_chunk(bounds):
    """Classes from the triples t1 <= t2 <= t3 with t1 in tuples[lo:hi]."""
    lo, hi = bounds
    quotient, tuples, tab, by = _E["quotient"], _E["tuples"], _E["tab"], _E["by"]
    found = {}
    for i in range(lo, hi):
        t1 = tuples[i]
        a1 = tab[t1]
        for t2 in tuples[i:]:
            a2 = tab[t2]
            need = (-a1[0] - a2[0], -a1[1] - a2[1], -a1[2] - a2[2], -a1[3] - a2[3])
            hits = by.get(need)
            if not hits:
                continue
            for t3 in hits:
                if t3 < t2:
                    continue
                gens = (t1, t2, t3)
                x = flat(gens)
                g = 0
                for c in x:
                    g = gcd(g, c)
                if g != 1:
                    continue
                # exactly this quotient: not also locked to the other centre
                if quotient == "Z2" and any(all(z3_locked(t, c) for t in gens) for c in (1, -1)):
                    continue
                if quotient == "Z3" and all(z2_locked(t) for t in gens):
                    continue
                k = canonical(x, _E["signs"])
                found[k] = min(found.get(k, x), x)
    return found


def classes(quotient, h, jobs=1):
    """Meet-in-the-middle over generations, the first generation split across
    `jobs` processes."""
    _enum_init(quotient, h)
    n = len(_E["tuples"])
    # chunks of equal work: row i costs about n - i
    chunks, lo, target = [], 0, n * (n + 1) / 2 / max(1, 8 * jobs)
    while lo < n:
        hi, work = lo, 0
        while hi < n and work < target:
            work += n - hi
            hi += 1
        chunks.append((lo, hi))
        lo = hi
    found = {}
    if jobs <= 1:
        parts = map(_enum_chunk, chunks)
        for part in parts:
            for k, v in part.items():
                found[k] = min(found.get(k, v), v)
    else:
        import multiprocessing as mp
        with mp.Pool(jobs, initializer=_enum_init, initargs=(quotient, h)) as pool:
            for part in pool.imap_unordered(_enum_chunk, chunks):
                for k, v in part.items():
                    found[k] = min(found.get(k, v), v)
    return sorted(found.items(), key=lambda kv: (max(map(abs, kv[1])), kv[1]))


def run(x, quotient, check_below, max_nodes):
    mono = make_monopole(x, 3, WITHOUT_Y)
    mu, secs = minimal_sectors(mono, "X", quotient)
    rows = []
    for f in secs:
        Q, Qbar = mono.reduce(f).charge_rows()
        N = len(Q[0]) if Q and Q[0] else 0
        lb = marginal_g2_lower_bound(Q, Qbar)
        status, g2 = "skipped", None
        if lb <= check_below:
            r = gapping_le2(Q, Qbar, max_nodes=max_nodes, minimise=True)
            status, g2 = r.status, r.g2
        rows.append((fmt_flux(f), N, lb, status, g2))
    return x, str(mu), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quotient", choices=("Z2", "Z3"), required=True)
    ap.add_argument("--height", type=int, default=6)
    ap.add_argument("--check-below", type=int, default=8)
    ap.add_argument("--max-nodes", type=int, default=10**8)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()

    t0 = time.time()
    cls = classes(a.quotient, a.height, a.jobs)
    print(f"{len(cls)} classes locked to exactly {a.quotient} with |charges| <= {a.height} "
          f"({time.time() - t0:.0f}s)", flush=True)

    OUT = ROOT / "results" / f"locking_partial_{a.quotient}_h{a.height}.tsv"
    OUT.parent.mkdir(exist_ok=True)
    beat = []
    with open(OUT, "w") as fh:
        fh.write("class\tx\tmu\tflux\tN\tg2_lower_bound\tstatus\tg2\n")

        def record(args, status, value):
            if status != "ok":
                fh.write(f"?\t{args[0]}\t?\t?\t?\t?\t{status}\t\n")
                fh.flush()
                return
            x, mu, rows = value
            c = canonical(x, (1, -1) if a.quotient == "Z2" else (1,))
            for flux, N, lb, st, g2 in rows:
                fh.write(f"{c}\t{x}\t{mu}\t{flux}\t{N}\t{lb}\t{st}\t{g2}\n")
                if st == "open" or (st == "found" and g2 is not None and g2 <= a.check_below):
                    beat.append((c, flux, N, st, g2))
            fh.flush()

        run_tasks(run, [(x, a.quotient, a.check_below, a.max_nodes) for _, x in cls], a.jobs,
                  None, record)

    print(f"results in {OUT}")
    if beat:
        print("sectors with Delta <= 2 and g^2 <= {} (or undecided):".format(a.check_below))
        for row in beat:
            print("  ", row)
    else:
        print(f"no class locked to exactly {a.quotient} has a core with Delta <= 2 and "
              f"g^2 <= {a.check_below}")


if __name__ == "__main__":
    main()
