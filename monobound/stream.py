"""Streaming frame search: candidates generated on demand instead of stored.

The orbit search (orbits.py) builds, for every out-mover type, the full list of
cell-sorted candidates at a denominator D before searching. At large D and many
movers these lists do not fit in memory. Here the first `stream_depth` choices
are drawn one at a time from a generator, and nothing is listed until the
search is that deep.

Each generator call solves the same constraints the stored lists are filtered
by, imposed directly:

    |z|^2 = D^2,  Q z = D Qbar[:, j],  z . z_k = 0 for every chosen z_k,
    z_i^2 <= cap_i (the capacity of coordinate i), z non-increasing on each cell,

with the cells refined by the chosen vectors as in orbits.py. Orthogonality to
the chosen vectors is a linear condition like the charge constraints, so it
prunes the enumeration in the same way. At the handover depth the remaining
lists are generated under all these constraints, which is exactly the state the
orbit search keeps, and the orbit search continues from there.

Streaming levels branch on the out-mover types in a fixed order. The
completeness argument of orbits.py holds for any branching type, so the
minimum is the same; the search is slower, since candidates are regenerated per
branch, and its memory is bounded by the lists below the handover depth.
"""

from math import isqrt

from .completion import canonical_state, frame_volume, partial_volume
from .orbits import OrbitProblem


def constrained_sorted(A, targets, budget, caps, cells):
    """Yield every z with |z|^2 = budget, A z = targets, z_i^2 <= caps[i], and z
    non-increasing along each cell (a list of coordinate lists covering 0..N-1)."""
    r = len(A)
    order = [i for cell in cells for i in cell]
    N = len(order)
    same = []
    for cell in cells:
        same += [False] + [True] * (len(cell) - 1)
    Ao = [[row[i] for i in order] for row in A]
    capo = [caps[i] for i in order]
    suffix = [[0] * (N + 1) for _ in range(r)]
    for a in range(r):
        for k in range(N - 1, -1, -1):
            suffix[a][k] = suffix[a][k + 1] + Ao[a][k] ** 2
    capsum = [0] * (N + 1)
    for k in range(N - 1, -1, -1):
        capsum[k] = capsum[k + 1] + capo[k]
    zo = [0] * N

    def rec(k, b, rem):
        if b > capsum[k]:
            return
        for a in range(r):
            if rem[a] * rem[a] > b * suffix[a][k]:
                return
        if k == N:
            if b == 0 and not any(rem):
                z = [0] * N
                for pos, i in enumerate(order):
                    z[i] = zo[pos]
                yield tuple(z)
            return
        m = isqrt(min(b, capo[k]))
        hi = min(m, zo[k - 1]) if same[k] else m
        for v in range(hi, -m - 1, -1):
            zo[k] = v
            yield from rec(k + 1, b - v * v, [rem[a] - v * Ao[a][k] for a in range(r)])
        zo[k] = 0

    yield from rec(0, budget, list(targets))


class StreamProblem(OrbitProblem):
    """The orbit search with its first stream_depth levels streamed."""

    def __init__(self, Q, Qbar, stream_depth=2):
        super().__init__(Q, Qbar)
        self.stream_depth = stream_depth
        # identical out-movers first, so that equivalent choices merge early
        self.stream_order = sorted(self.types, key=lambda c: (-len(self.movers[c]), c))

    def generate(self, c, D, chosen, cap, cells):
        A = list(self.Q) + [list(z) for _, z in chosen]
        targets = [D * t for t in c] + [0] * len(chosen)
        return constrained_sorted(A, targets, D * D, cap, cells)

    def root(self, D):
        need = {c: len(self.movers[c]) for c in self.types}
        return ([], None, need, [D * D] * self.N)

    def run(self, D, node, budget, first_only, get_best, offer):
        st = {"nodes": 0, "stop": False, "truncated": False, "frames": 0}
        seen = set()

        def complete(chosen):
            st["frames"] += 1
            frame = self.frame_from(chosen)
            vol = frame_volume(frame, D)
            offer(vol, frame, D)
            if first_only or vol <= D:
                st["stop"] = True

        def tick():
            st["nodes"] += 1
            if st["nodes"] > budget:
                st["stop"] = st["truncated"] = True
                return False
            best = get_best()
            if not first_only and best is not None and best <= D:
                st["stop"] = True
                return False
            return True

        def remember(key):
            if key in seen:
                return False
            if self.max_seen is None or len(seen) < self.max_seen:
                seen.add(key)
            return True

        def rec_live(node):
            if st["stop"]:
                return
            chosen, _, need, _ = node
            if all(v == 0 for v in need.values()):
                complete(chosen)
                return
            if not tick():
                return
            for child in self.expand(D, node, get_best, seen):
                rec_live(child)
                if st["stop"]:
                    return

        def rec_stream(chosen, need, cap, depth):
            if st["stop"]:
                return
            if all(v == 0 for v in need.values()):
                complete(chosen)
                return
            cells = self.cells_of(chosen)
            if depth >= self.stream_depth:
                live = {d: list(self.generate(d, D, chosen, cap, cells))
                        for d in self.types if need[d] > 0}
                rec_live((chosen, live, need, cap))
                return
            if not tick():
                return
            c = next(t for t in self.stream_order if need[t] > 0)
            for z in self.generate(c, D, chosen, cap, cells):
                child = chosen + [(c, z)]
                if not remember(canonical_state(child, self.in_groups, self.tindex)):
                    continue
                best = get_best()
                if best is not None and partial_volume([w for _, w in child], D, self.N) >= best:
                    continue
                new_need = dict(need)
                new_need[c] -= 1
                rec_stream(child, new_need, [cap[i] - z[i] * z[i] for i in range(self.N)], depth + 1)
                if st["stop"]:
                    return

        chosen, _, need, cap = node
        rec_stream(chosen, need, cap, 0)
        return not st["truncated"], st["frames"]
