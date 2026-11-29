"""Exact test for F_Delta <= 2 through completions of denominator 2.

A symmetric gapping set with every |lambda|^2 <= 2 exists for a boundary R
exactly when Lambda[R] is spanned by its vectors of norm 1 and 2, the vectors
+-e_i and +-e_i +- e_j. A full-rank sublattice of Z^N spanned by such vectors
is Z^S + (sum over blocks B) D_B, and every such lattice contains 2 Z^N. Since
R maps Lambda[R] into Z^N, it maps 2 Z^N into Z^N, so 2R is integral. Hence

    F_Delta <= 2  iff  some admissible R with 2R integral has Lambda[R]
                       spanned by its norm-1 and norm-2 vectors.

For 2R = Z integral, write P = Z mod 2 (rows: out-movers, columns: in-movers).
Then e_i is in Lambda[R] iff column i of P is zero, and e_i +- e_j iff columns
i and j are equal. The span of these vectors is Z^(zero columns) plus D_C for
each class C of equal nonzero columns, of index 2^(number of classes), and it
is all of Z^N only if no nonzero column is unique. Lambda[R] = ker P has index
2^rank(P). So R qualifies iff no nonzero column of P is unique and the number
of distinct nonzero columns equals rank_GF(2) P.

The completions with D = 2 are enumerated with the orbit-reduced frame search.
Column classes only refine as frame vectors are added, so a partial frame with
a unique nonzero column is discarded at once.
"""

import time
from dataclasses import dataclass
from fractions import Fraction

from .completion import _check, frame_volume
from .orbits import OrbitProblem


@dataclass
class Gap2Result:
    status: str        # "found": F_Delta <= 2; "none": F_Delta > 2; "open": budget ran out
    R: list | None     # a boundary with Delta <= 2, when found
    frames: int        # complete D = 2 frames examined
    nodes: int
    g2: int | None = None   # with minimise: the smallest g^2 among boundaries with Delta <= 2


class _Found(Exception):
    def __init__(self, frame):
        self.frame = frame


class _Budget(Exception):
    pass


def _columns(vectors, N):
    """Parity columns of the rows `vectors`, as integers (bit k = row k)."""
    cols = [0] * N
    for k, z in enumerate(vectors):
        for i in range(N):
            if z[i] & 1:
                cols[i] |= 1 << k
    return cols


def has_unique_nonzero_column(vectors, N):
    cols = _columns(vectors, N)
    counts = {}
    for c in cols:
        counts[c] = counts.get(c, 0) + 1
    return any(c and n == 1 for c, n in counts.items())


def _gf2_rank(rows):
    basis = []
    for r in rows:
        for b in basis:
            r = min(r, r ^ b)
        if r:
            basis.append(r)
    return len(basis)


def spanned_by_short_vectors(frame, N):
    """frame: the N vectors z_j = 2 R^T e_j. True when Lambda[R] is spanned by
    its vectors of norm <= 2."""
    cols = _columns(frame, N)
    counts = {}
    for c in cols:
        counts[c] = counts.get(c, 0) + 1
    if any(c and n == 1 for c, n in counts.items()):
        return False
    classes = sum(1 for c in counts if c)
    rows = []
    for z in frame:
        r = 0
        for i in range(N):
            if z[i] & 1:
                r |= 1 << i
        rows.append(r)
    return classes == _gf2_rank(rows)


def gapping_le2(Q, Qbar, max_nodes=10**9, max_seen=None, progress_every=None, label="",
                minimise=False):
    """Decide whether F_Delta <= 2 for in-charges Q and out-charges Qbar.

    With minimise, the enumeration continues past the first qualifying boundary
    and returns the smallest g^2 = Vol Lambda[R] among all boundaries with
    Delta <= 2 (a power of 2), pruning partial frames whose lattice index
    already reaches the best found."""
    Q, Qbar, N = _check(Q, Qbar)
    if N == 0:
        return Gap2Result("found", [], 0, 0)
    prob = OrbitProblem(Q, Qbar)
    prob.max_seen = max_seen
    node = prob.root(2)
    if node is None:
        return Gap2Result("none", None, 0, 0)
    st = {"nodes": 0, "frames": 0, "t0": time.time(), "last": time.time()}
    best = {"vol": None, "frame": None}
    seen = set()

    def rec(node):
        chosen, _, need, _ = node
        if all(v == 0 for v in need.values()):
            st["frames"] += 1
            frame = prob.frame_from(chosen)
            if spanned_by_short_vectors(frame, N):
                if not minimise:
                    raise _Found(frame)
                vol = frame_volume(frame, 2)
                if best["vol"] is None or vol < best["vol"]:
                    best.update(vol=vol, frame=frame)
            return
        st["nodes"] += 1
        if st["nodes"] > max_nodes:
            raise _Budget
        if progress_every and time.time() - st["last"] > progress_every:
            st["last"] = time.time()
            print(f"  [{label}] {st['nodes']} nodes, {st['frames']} frames, depth {len(chosen)}/{N}, "
                  f"{time.time() - st['t0']:.0f}s", flush=True)
        for child in prob.expand(2, node, lambda: best["vol"], seen):
            if has_unique_nonzero_column([z for _, z in child[0]], N):
                continue
            rec(child)

    try:
        rec(node)
    except _Found as f:
        R = [[Fraction(f.frame[j][i], 2) for i in range(N)] for j in range(N)]
        return Gap2Result("found", R, st["frames"], st["nodes"])
    except _Budget:
        if best["vol"] is not None:
            R = [[Fraction(best["frame"][j][i], 2) for i in range(N)] for j in range(N)]
            return Gap2Result("found", R, st["frames"], st["nodes"], None)
        return Gap2Result("open", None, st["frames"], st["nodes"])
    if best["vol"] is not None:
        R = [[Fraction(best["frame"][j][i], 2) for i in range(N)] for j in range(N)]
        return Gap2Result("found", R, st["frames"], st["nodes"], best["vol"])
    return Gap2Result("none", None, st["frames"], st["nodes"])


def marginal_g2_lower_bound(Q, Qbar):
    """A lower bound on g^2 over all boundaries with Delta <= 2.

    For such a boundary Lambda[R] = Z^S + (sum of D_B), with every block of size
    4: the rows and columns of 2R have norm 4, so a nonzero row of 2R mod 2
    covers one block of four or two blocks of two, and blocks of two would make
    the columns of 2R mod 2 dependent, contradicting the index of Lambda[R]. So
    g^2 = 2^(number of blocks) and the blocks cover the N - |S| coordinates
    outside S. A coordinate i in S has R e_i = +-e_j,
    which needs in-mover i and out-mover j with opposite charges. With z the
    largest number of such disjoint pairs, g^2 >= 2^ceil((N - z) / 4).
    """
    Q, Qbar, N = _check(Q, Qbar)
    r = len(Q)
    ins, outs = {}, {}
    for i in range(N):
        c = tuple(Q[a][i] for a in range(r))
        ins[c] = ins.get(c, 0) + 1
    for j in range(N):
        c = tuple(Qbar[a][j] for a in range(r))
        outs[c] = outs.get(c, 0) + 1
    z = sum(min(n, outs.get(tuple(-v for v in c), 0)) for c, n in ins.items())
    return 2 ** (-(-(N - z) // 4))

