"""Run F_g over the minimal X monopoles of many U(1)s, in parallel.

A task is (label, x, ngen, generators, flux). Each sector is reduced, its mode
count N checked against max_N (larger sectors are recorded as skipped), and
the minimal g^2 over completions computed. Rows are appended to a TSV file as
they finish, so an interrupted run keeps what it has.
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from .completion import minimal_completion
from .delta import minimal_gapping
from .flux import make_monopole, minimal_sectors, x_direction

HEADER = "label\tngen\tx\tY\tflux\tN\tg2\tlower\tstatus"
DELTA_COLUMNS = "\tdelta\tdelta_lower\tdelta_status"


def fmt_flux(flux):
    return ", ".join(f"{k}={v}" for k, v in flux.items() if v) or "0"


def height(x):
    return max(abs(c) for c in x)


def sector_tasks(entries):
    """entries: (label, x, ngen, generators). Returns one task per minimal sector."""
    tasks = []
    for label, x, ngen, gens in entries:
        mono = make_monopole(x, ngen, gens)
        _, secs = minimal_sectors(mono, x_direction(mono))
        for flux in secs:
            tasks.append((label, tuple(x), ngen, gens, flux))
    return tasks


def run_sector(task, max_D, max_nodes, max_N, delta=False, max_T=8):
    """Returns (task, N, g2, lower, status, seconds, delta fields or None)."""
    label, x, ngen, gens, flux = task
    mono = make_monopole(x, ngen, gens)
    red = mono.reduce(flux)
    t = time.time()
    if not red.admits_symmetric_boundary():
        return task, red.n_in, None, None, "anomalous", 0.0, None
    if max_N is not None and red.n_in > max_N:
        return task, red.n_in, None, None, "skipped", 0.0, None
    Q, Qbar = red.charge_rows()
    res = minimal_completion(Q, Qbar, max_D=max_D, max_nodes=max_nodes)
    status = "exact" if res.exact else "bracket"
    dfields = None
    if delta:
        d = minimal_gapping(Q, Qbar, max_T=max_T, max_nodes=max_nodes)
        dfields = (d.delta, d.lower_bound, "exact" if d.exact else "bracket")
    return task, red.n_in, res.volume, res.lower_bound, status, time.time() - t, dfields


def run(tasks, out, max_D=10, max_nodes=500_000, max_N=None, jobs=None, delta=False, max_T=8):
    """Run every task; with delta=True also compute F_Delta per sector."""
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out, "w") as fh, ProcessPoolExecutor(max_workers=jobs) as ex:
        fh.write(HEADER + (DELTA_COLUMNS if delta else "") + "\n")
        fh.flush()
        futs = [ex.submit(run_sector, t, max_D, max_nodes, max_N, delta, max_T) for t in tasks]
        for f in as_completed(futs):
            (label, x, ngen, gens, flux), n, vol, lb, status, dt, dfields = f.result()
            y = "Y" if "Y6" in gens else "noY"
            row = (label or "-", ngen, x, y, fmt_flux(flux), n, vol, lb, status)
            rows.append(row + ((dfields or (None, None, status)),) if delta else row)
            extra = dfields or (None, None, status) if delta else ()
            fh.write("\t".join(str(v) for v in row + tuple(extra)) + "\n")
            fh.flush()
            dtxt = f" Delta={extra[0]} ({extra[2]})" if delta else ""
            print(f"{label or '-':14s} {str(x)} {y} [{fmt_flux(flux)}] N={n} "
                  f"g^2={vol} lb={lb} {status}{dtxt} ({dt:.1f}s)", flush=True)
    return rows


def summarise(rows):
    """Per U(1): smallest g^2 over its finished sectors, flagged partial when a
    sector that could still lower it is open: skipped, or bracketed or bounded
    below the best value."""
    per = {}
    for row in rows:
        label, ngen, x, y, flux, n, vol, lb, status = row[:9]
        d = per.setdefault((y, x, label), {"best": None, "floors": []})
        if status == "skipped":
            d["floors"].append(1)
        elif status in ("bracket", "bound"):
            d["floors"].append(int(lb))
        if status == "exact" and (d["best"] is None or vol < d["best"][0]):
            d["best"] = (vol, n, flux)
    out = []
    for (y, x, label), d in per.items():
        if d["best"] is None:
            out.append((y, height(x), label, x, None, None, None, True))
            continue
        vol, n, flux = d["best"]
        partial = any(f < vol for f in d["floors"])
        out.append((y, height(x), label, x, vol, n, flux, partial))
    out.sort(key=lambda r: (r[0], r[1], r[4] if r[4] is not None else 10**9, r[3]))
    return out


def print_summary(rows):
    print("\nPer U(1): smallest g^2 over its minimal sectors")
    for y, h, label, x, vol, n, flux, partial in summarise(rows):
        flag = " (partial)" if partial else ""
        print(f"  {y:3s} H={h} {label:14s} {str(x)} g^2={vol}{flag} N={n} [{flux}]")
