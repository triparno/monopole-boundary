"""Orbit-reduced frame search for the completion problem.

In-movers with identical charges can be permuted without changing Q, the
admissible frames or their volumes. The search uses this symmetry instead of
storing every permuted copy of a candidate:

* Cells. The in-coordinates start in cells of identical in-movers. After
  vectors z_1 .. z_k are chosen, the permutations that fix all of them are
  those within the refined cells, the maximal runs on which every z_j is
  constant. The cells are recomputed from the chosen vectors at each node.

* Cell-sorted candidates. A vector is cell-sorted when its values are
  non-increasing along every cell. Each orbit of the stabiliser of the chosen
  vectors contains exactly one cell-sorted vector, so the next vector is drawn
  from cell-sorted candidates only. At the root only one representative per
  orbit of the full symmetry is generated, which is where the memory goes.

* Expansion. When a chosen z splits a cell into runs, a live candidate that
  was sorted on the cell is redistributed over the runs in every way that
  keeps each run sorted. Redistribution within a cell preserves orthogonality
  to the earlier vectors and their capacity bounds, since those are constant
  on the cell, so only orthogonality to z and the capacity after z are checked.

Every admissible frame is equivalent to one reached this way: given a
completion, a permutation fixing the chosen vectors sorts any one of its
vectors of the branching type into the cells. So the minimum volume is the
same as for the unreduced search. The feasibility checks (enough candidates of
each type, every coordinate reachable) count each stored vector's whole orbit
within the current cells, since later vectors may be any rearrangement.
"""

from .completion import _Problem, canonical_state, partial_volume


def sorted_candidates(Q, target, D, cells):
    """All z with |z|^2 = D^2, Q z = D target, non-increasing along each cell."""
    r = len(Q)
    order = [i for cell in cells for i in cell]
    N = len(order)
    same_cell = []
    for cell in cells:
        same_cell += [False] + [True] * (len(cell) - 1)
    Qo = [[Q[a][i] for i in order] for a in range(r)]
    suffix = [[0] * (N + 1) for _ in range(r)]
    for a in range(r):
        for k in range(N - 1, -1, -1):
            suffix[a][k] = suffix[a][k + 1] + Qo[a][k] ** 2
    out = []
    zo = [0] * N

    def rec(k, budget, rem):
        for a in range(r):
            if rem[a] * rem[a] > budget * suffix[a][k]:
                return
        if k == N:
            if budget == 0 and not any(rem):
                z = [0] * N
                for pos, i in enumerate(order):
                    z[i] = zo[pos]
                out.append(tuple(z))
            return
        m = int(budget ** 0.5)
        while (m + 1) * (m + 1) <= budget:
            m += 1
        hi = min(m, zo[k - 1]) if same_cell[k] else m
        for v in range(hi, -m - 1, -1):
            zo[k] = v
            rec(k + 1, budget - v * v, [rem[a] - v * Qo[a][k] for a in range(r)])
        zo[k] = 0

    rec(0, D * D, [D * t for t in target])
    return out


def _submultisets(counts, size, cap):
    """Sub-multisets of `size` elements with v*v <= cap, from counts = [(value, n)]
    in decreasing value order. Yields (values in decreasing order, remaining counts)."""
    def rec(j, left, picked):
        if left == 0:
            rest = [(v, n - k) for (v, n), k in zip(counts, picked + [0] * (len(counts) - len(picked)))]
            vals = []
            for (v, _), k in zip(counts, picked):
                vals += [v] * k
            yield tuple(vals), [(v, n) for v, n in rest if n]
            return
        if j == len(counts):
            return
        v, n = counts[j]
        top = min(n, left) if v * v <= cap else 0
        for k in range(top, -1, -1):
            yield from rec(j + 1, left - k, picked + [k])

    yield from rec(0, size, [])


def _distribute(vals, runs, caps):
    """All ways to place the multiset vals on runs, each run non-increasing and
    within its capacity. Yields lists of per-run value tuples."""
    counts = []
    for v in vals:
        if counts and counts[-1][0] == v:
            counts[-1] = (v, counts[-1][1] + 1)
        else:
            counts.append((v, 1))
    counts.sort(key=lambda t: -t[0])

    def rec(t, counts):
        if t == len(runs):
            yield []
            return
        for part, rest in _submultisets(counts, len(runs[t]), caps[t]):
            for tail in rec(t + 1, rest):
                yield [part] + tail

    yield from rec(0, counts)


def _orbit_size(z, cells, cap=10**6):
    """Number of distinct rearrangements of z within the cells (capped)."""
    from math import factorial
    size = 1
    for cell in cells:
        if len(cell) == 1:
            continue
        counts = {}
        for i in cell:
            counts[z[i]] = counts.get(z[i], 0) + 1
        m = factorial(len(cell))
        for n in counts.values():
            m //= factorial(n)
        size *= m
        if size >= cap:
            return cap
    return size


def _split(cell, z):
    runs = [[cell[0]]]
    for i in cell[1:]:
        if z[i] == z[runs[-1][-1]]:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


class OrbitProblem(_Problem):
    """The completion search with candidates stored up to in-mover symmetry."""

    def __init__(self, Q, Qbar):
        super().__init__(Q, Qbar)
        r = len(Q)
        cells = {}
        for i in range(self.N):
            cells.setdefault(tuple(Q[a][i] for a in range(r)), []).append(i)
        self.root_cells = [cells[c] for c in sorted(cells)]

    def candidates(self, D):
        if D not in self._cand:
            self._cand = {D: {c: sorted_candidates(self.Q, c, D, self.root_cells)
                              for c in self.types}}
        return self._cand[D]

    def cells_of(self, chosen):
        cells = []
        for cell in self.root_cells:
            run = [cell[0]]
            for i in cell[1:]:
                if all(z[i] == z[run[-1]] for _, z in chosen):
                    run.append(i)
                else:
                    cells.append(run)
                    run = [i]
            cells.append(run)
        return cells

    def expand(self, D, node, get_best, seen):
        chosen, live, need, cap = node
        N = self.N
        remaining = [c for c in self.types if need[c] > 0]
        cells = self.cells_of(chosen)
        # live holds one vector per orbit of the stabiliser; the checks count orbits
        if any(sum(_orbit_size(z, cells) for z in live[c]) < need[c] for c in remaining):
            return []
        cell_of = {}
        for k, cell in enumerate(cells):
            for i in cell:
                cell_of[i] = k
        reach = [False] * len(cells)
        for c in remaining:
            for z in live[c]:
                for i, v in enumerate(z):
                    if v:
                        reach[cell_of[i]] = True
        if any(cap[i] and not reach[cell_of[i]] for i in range(N)):
            return []
        c = min(remaining, key=lambda t: len(live[t]) - need[t])
        children = []
        for z in live[c]:
            child = chosen + [(c, z)]
            key = canonical_state(child, self.in_groups, self.tindex)
            if key in seen:
                continue
            if self.max_seen is None or len(seen) < self.max_seen:
                seen.add(key)
            best = get_best()
            if best is not None and partial_volume([w for _, w in child], D, N) >= best:
                continue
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
                    for w2 in self._expand(w, splits):
                        if sum(a * b for a, b in zip(z, w2)) == 0 and \
                                all(w2[i] * w2[i] <= new_cap[i] for i in range(N)):
                            out.append(w2)
                new_live[d] = out
            new_need = dict(need)
            new_need[c] -= 1
            children.append((child, new_live, new_need, new_cap))
        return children

    @staticmethod
    def _expand(w, splits):
        if not splits:
            yield w
            return
        options = []
        for cell, runs, caps in splits:
            vals = [w[i] for i in cell]
            options.append((runs, list(_distribute(vals, runs, caps))))

        def rec(k, base):
            if k == len(options):
                yield tuple(base)
                return
            runs, dists = options[k]
            for dist in dists:
                b = list(base)
                for run, part in zip(runs, dist):
                    for i, v in zip(run, part):
                        b[i] = v
                yield from rec(k + 1, b)

        yield from rec(0, list(w))
