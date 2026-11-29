"""Minimal boundary entropy over full-rank completions of a set of preserved U(1)s.

N in-movers carry charges Q (r x N) and N out-movers carry Qbar (r x N) under r
preserved U(1)s, with Q Q^T = Qbar Qbar^T. A completion to a full-rank
anomaly-free U(1)^N is the same thing as a rational orthogonal R with

    Qbar R = Q,

and F_g = min over such R of Vol Lambda[R] (= g^2).

Search. Write O = R^T and f_j = O e_j for out-mover j. The f_j form an
orthonormal frame of Q^N with <f_j, q_alpha> = Qbar[alpha][j]; conversely any
such frame gives an admissible R. If every f_j lies in (1/D) Z^N then
Vol Lambda[R] >= D, because Z^N / Lambda[R] contains an element of order equal
to the largest denominator of a column of O. So frames are enumerated for
D = 1, 2, 3, ... with f_j = z_j / D, z_j in Z^N, |z_j|^2 = D^2 and
Q z_j = D Qbar[:, j]; once D reaches the smallest volume found, that volume is
the exact minimum.
"""

from dataclasses import dataclass
from fractions import Fraction

from . import linalg as la


@dataclass
class CompletionResult:
    volume: int | None          # smallest Vol Lambda[R] found (g^2), None if none
    lower_bound: int            # proven lower bound on the minimum
    R: list | None              # a minimising R
    searched_D: int             # largest denominator searched
    complete: bool              # every D searched was enumerated in full
    frames: int = 0             # frames examined

    @property
    def exact(self):
        return self.volume is not None and self.lower_bound >= self.volume

    @property
    def g(self):
        return None if self.volume is None else la.format_sqrt(self.volume)


def _candidates(Q, target, D):
    """All z in Z^N with |z|^2 = D^2 and Q z = D * target."""
    r = len(Q)
    N = len(Q[0]) if r else 0
    goal = [D * t for t in target]
    # suffix sums of q_alpha_k^2 for Cauchy-Schwarz pruning
    suffix = [[0] * (N + 1) for _ in range(r)]
    for a in range(r):
        for k in range(N - 1, -1, -1):
            suffix[a][k] = suffix[a][k + 1] + Q[a][k] ** 2
    out = []
    z = [0] * N

    def rec(k, budget, rem):
        if k == N:
            if budget == 0 and all(v == 0 for v in rem):
                out.append(tuple(z))
            return
        for a in range(r):
            if rem[a] * rem[a] > budget * suffix[a][k]:
                return
        if budget == 0:
            if all(v == 0 for v in rem):
                for i in range(k, N):
                    z[i] = 0
                out.append(tuple(z))
            return
        m = int(budget ** 0.5)
        while (m + 1) * (m + 1) <= budget:
            m += 1
        for v in range(-m, m + 1):
            z[k] = v
            rec(k + 1, budget - v * v, [rem[a] - v * Q[a][k] for a in range(r)])
        z[k] = 0

    rec(0, D * D, goal)
    return out


def canonical_state(chosen, in_groups, tindex):
    """A permuted copy of a partial frame, identical in-coordinates sorted.

    Permuting in-movers with identical charges maps admissible frames to
    admissible frames of the same volume, and the out-movers of one type are
    interchangeable. The returned key is the state itself under such a
    permutation, so equal keys mean equivalent states; equivalent states may
    still get different keys, which only costs pruning.
    """
    vecs = [(tindex[c], tuple(z)) for c, z in chosen]
    for _ in range(4):
        vecs.sort()
        changed = False
        for g in in_groups:
            colsg = sorted(((tuple(v[1][i] for v in vecs), i) for i in g), reverse=True)
            order = [i for _, i in colsg]
            if order != g:
                changed = True
                vecs = [(t, _permute(z, g, order)) for t, z in vecs]
        if not changed:
            break
    vecs.sort()
    return tuple(vecs)


def _permute(z, g, order):
    z = list(z)
    vals = [z[i] for i in order]
    for i, v in zip(g, vals):
        z[i] = v
    return tuple(z)


def partial_volume(Z, D, N):
    """[Z^k : Lambda_S] for a partial frame Z (k vectors in Z^N) with denominator D.

    Lambda_S = {lambda in Z^k : sum_j lambda_j Z[j] = 0 mod D}. Since
    Z^S / Lambda_S injects into Z^N / Lambda, this bounds the volume of every
    completion of the partial frame from below.
    """
    gens = [[z[i] for z in Z] + [D * int(i == k) for k in range(N)] for i in range(N)]
    H = la.lattice_basis(gens)
    det = 1
    for i in range(N):
        det *= H[i][i]
    return D ** N // abs(det)


def frame_volume(Z, D):
    """Vol Lambda for O with columns Z[j] / D.

    Lambda = {lambda : Z lambda = 0 mod D}, so Vol = |Z Z^N + D Z^N| / |D Z^N|
    inside Z^N / D Z^N, i.e. D^N / det(Z Z^N + D Z^N).
    """
    N = len(Z)
    gens = [[Z[j][i] for j in range(N)] + [D * int(i == k) for k in range(N)] for i in range(N)]
    H = la.lattice_basis(gens)
    det = 1
    for i in range(N):
        det *= H[i][i]
    return D ** N // abs(det)


class _Problem:
    """Admissible frames for (Q, Qbar), searched one denominator at a time."""

    def __init__(self, Q, Qbar):
        self.Q, self.Qbar = Q, Qbar
        r = len(Q)
        N = self.N = len(Q[0]) if r else 0
        cols = [tuple(Qbar[a][j] for a in range(r)) for j in range(N)]
        in_cols = [tuple(Q[a][i] for a in range(r)) for i in range(N)]
        groups = [[i for i in range(N) if in_cols[i] == c] for c in sorted(set(in_cols))]
        self.in_groups = [g for g in groups if len(g) > 1]
        self.types = sorted(set(cols))
        self.tindex = {c: k for k, c in enumerate(self.types)}
        self.movers = {c: [j for j in range(N) if cols[j] == c] for c in self.types}
        self._cand = {}
        self.max_seen = None

    def candidates(self, D):
        """Candidate vectors per out-mover type at denominator D. Only the most
        recent D is kept, since the lists grow quickly with D."""
        if D not in self._cand:
            self._cand = {D: {c: _candidates(self.Q, c, D) for c in self.types}}
        return self._cand[D]

    def root(self, D):
        """Initial search state at denominator D, or None if some type has no candidate."""
        cand = self.candidates(D)
        if any(not v for v in cand.values()):
            return None
        need = {c: len(self.movers[c]) for c in self.types}
        return ([], {c: cand[c] for c in self.types}, need, [D * D] * self.N)

    def frame_from(self, chosen):
        frame = [None] * self.N
        slots = {c: list(self.movers[c]) for c in self.types}
        for c, z in chosen:
            frame[slots[c].pop()] = z
        return frame

    def expand(self, D, node, get_best, seen):
        """Children of a node, after the feasibility checks and pruning."""
        chosen, live, need, cap = node
        N = self.N
        remaining = [c for c in self.types if need[c] > 0]
        if any(len(live[c]) < need[c] for c in remaining):
            return []
        # each in-coordinate with spare capacity must be reachable
        reach = [False] * N
        for c in remaining:
            for z in live[c]:
                for i, v in enumerate(z):
                    if v:
                        reach[i] = True
        if any(cap[i] and not reach[i] for i in range(N)):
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
            new_live = {
                d: [w for w in live[d]
                    if sum(a * b for a, b in zip(z, w)) == 0
                    and all(w[i] * w[i] <= new_cap[i] for i in range(N))]
                for d in remaining
            }
            new_need = dict(need)
            new_need[c] -= 1
            children.append((child, new_live, new_need, new_cap))
        return children

    def run(self, D, node, budget, first_only, get_best, offer):
        """Depth-first search below one node.

        offer(vol, frame) records a complete frame. Returns (finished, frames):
        finished is False when the node budget ran out.
        """
        st = {"nodes": 0, "frames": 0, "stop": False, "truncated": False}
        seen = set()

        def rec(node):
            if st["stop"]:
                return
            chosen, _, need, _ = node
            if all(v == 0 for v in need.values()):
                st["frames"] += 1
                frame = self.frame_from(chosen)
                vol = frame_volume(frame, D)
                offer(vol, frame, D)
                if first_only or vol <= D:
                    st["stop"] = True
                return
            st["nodes"] += 1
            if st["nodes"] > budget:
                st["stop"] = st["truncated"] = True
                return
            # a frame with Vol <= D (found here or by another worker) settles this D
            best = get_best()
            if not first_only and best is not None and best <= D:
                st["stop"] = True
                return
            for child in self.expand(D, node, get_best, seen):
                rec(child)
                if st["stop"]:
                    return

        rec(node)
        return not st["truncated"], st["frames"]


def _check(Q, Qbar):
    Q = [list(map(int, row)) for row in Q]
    Qbar = [list(map(int, row)) for row in Qbar]
    r = len(Q)
    N = len(Q[0]) if r else 0
    if len(Qbar[0] if r else []) != N:
        raise ValueError("in- and out-mover counts differ")
    if la.matmul(Q, la.transpose(Q)) != la.matmul(Qbar, la.transpose(Qbar)):
        raise ValueError("anomalous: Q Q^T != Qbar Qbar^T")
    return Q, Qbar, N


def _result(best_vol, best_frame, best_D, max_D, truncated_Ds, frames):
    vol = best_vol
    if vol is None:
        lower = max_D + 1
        searched = max_D
    else:
        lower = vol if vol <= max_D + 1 else max_D + 1
        searched = min(max_D, vol - 1)
    bad = [D for D in truncated_Ds if vol is None or D < vol]
    if bad:
        lower = min(lower, min(bad))
    R = None
    if best_frame is not None:
        N = len(best_frame)
        R = la.transpose([[Fraction(z[i], best_D) for z in best_frame] for i in range(N)])
    return CompletionResult(vol, lower, R, searched, not bad, frames)


def minimal_completion(Q, Qbar, max_D=12, max_nodes=200000, probe_nodes=20000, workers=1,
                       below=None, orbits=True, max_seen=None, stream_depth=None,
                       stream_above=None, stream_on_memory=True):
    """Smallest g^2 over rational orthogonal R with Qbar R = Q.

    With orbits=True (the default) the serial search stores candidates up to
    the permutations of identical in-movers (orbits.py); orbits=False stores
    every candidate. Both return the same minimum.

    stream_depth streams the first levels of the search instead of storing the
    candidate lists (stream.py). Streaming uses far less memory and much more
    time, and returns the same minimum. It is used when stream_depth is given,
    when there are more than stream_above movers, or, with stream_on_memory
    (the default), as a retry at depth 2 when the stored-list search raises
    MemoryError, as it does under a per-process memory cap (pool.py).

    max_seen caps the record of visited states used to merge equivalent ones;
    a cap saves memory at the cost of time and never changes the result.

    With below = b, only completions with Vol < b are sought: partial frames
    are pruned from the start against b, and when none exists the result has
    volume None and lower bound b (the minimum is at least b).

    Phase 1 looks for any admissible frame, D = 1, 2, ..., with a small node
    budget per D, to get an upper bound. Phase 2 searches every D below the
    best volume in full, pruning partial frames whose volume already reaches
    the best found. A D whose search exceeds max_nodes is recorded, and the
    result is then a bracket rather than an exact minimum.

    With workers > 1, phase 2 runs every (D, first choice) subtree as a
    separate task on a process pool, sharing the best volume for pruning;
    max_nodes then applies per subtree.
    """
    if stream_on_memory and stream_depth is None and workers == 1:
        args = dict(max_D=max_D, max_nodes=max_nodes, probe_nodes=probe_nodes, below=below,
                    orbits=orbits, max_seen=max_seen, stream_above=stream_above)
        try:
            return minimal_completion(Q, Qbar, stream_on_memory=False, **args)
        except MemoryError:
            return minimal_completion(Q, Qbar, stream_on_memory=False, stream_depth=2, **args)
    Q, Qbar, N = _check(Q, Qbar)
    if N == 0:
        return CompletionResult(1, 1, [], 0, True)
    if workers > 1:
        if below is not None:
            raise ValueError("below is supported by the serial search only")
        return _parallel(Q, Qbar, max_D, max_nodes, probe_nodes, workers)

    if stream_depth is None and stream_above is not None and orbits and N > stream_above:
        stream_depth = 2
    if stream_depth is not None:
        from .stream import StreamProblem
        prob = StreamProblem(Q, Qbar, stream_depth)
    elif orbits:
        from .orbits import OrbitProblem
        prob = OrbitProblem(Q, Qbar)
    else:
        prob = _Problem(Q, Qbar)
    prob.max_seen = max_seen
    best = {"vol": None, "frame": None, "D": None}

    def offer(vol, frame, D):
        if (best["vol"] is None or vol < best["vol"]) and (below is None or vol < below):
            best.update(vol=vol, frame=frame, D=D)

    def get_best():
        if below is None:
            return best["vol"]
        return below if best["vol"] is None else min(best["vol"], below)

    frames = 0
    for D in range(1, max_D + 1):
        node = prob.root(D)
        if node is not None:
            frames += prob.run(D, node, probe_nodes, True, get_best, offer)[1]
        if best["vol"] is not None:
            break
    truncated = []
    for D in range(1, max_D + 1):
        if get_best() is not None and D >= get_best():
            break
        node = prob.root(D)
        if node is None:
            continue
        done, f = prob.run(D, node, max_nodes, False, get_best, offer)
        frames += f
        if not done:
            truncated.append(D)
    if below is not None and best["vol"] is None:
        bad = [D for D in truncated if D < below]
        lower = min([below] + bad) if max_D >= below - 1 else min([max_D + 1] + bad)
        return CompletionResult(None, lower, None, min(max_D, below - 1), not bad, frames)
    return _result(best["vol"], best["frame"], best["D"], max_D, truncated, frames)


# --- process pool -------------------------------------------------------

_W = {}


def _init_worker(Q, Qbar, shared):
    _W["prob"] = _Problem(Q, Qbar)
    _W["best"] = shared


def _shared_best():
    v = _W["best"].value
    return v if v > 0 else None


def _task(args):
    """Search one subtree. Returns (D, finished, frames, vol, frame)."""
    D, path, budget, first_only = args
    best = _shared_best()
    if not first_only and best is not None and D >= best:
        return D, True, 0, None, None
    prob = _W["prob"]
    node = prob.root(D)
    if node is None:
        return D, True, 0, None, None
    # walk down to the subtree root along the recorded child indices
    # unpruned and with a fresh seen set, so the order matches the master's
    for k in path:
        children = prob.expand(D, node, lambda: None, set())
        if k >= len(children):
            return D, True, 0, None, None
        node = children[k]
    found = {"vol": None, "frame": None}

    def offer(vol, frame, D_):
        shared = _W["best"]
        with shared.get_lock():
            if shared.value == 0 or vol < shared.value:
                shared.value = vol
        if found["vol"] is None or vol < found["vol"]:
            found.update(vol=vol, frame=frame)

    done, frames = prob.run(D, node, budget, first_only, _shared_best, offer)
    return D, done, frames, found["vol"], found["frame"]


def _parallel(Q, Qbar, max_D, max_nodes, probe_nodes, workers):
    import multiprocessing as mp

    shared = mp.Value("q", 0)
    prob = _Problem(Q, Qbar)
    best = {"vol": None, "frame": None, "D": None}
    frames = 0
    truncated = []

    def take(res):
        nonlocal frames
        D, done, f, vol, frame = res
        frames += f
        if vol is not None and (best["vol"] is None or vol < best["vol"]):
            best.update(vol=vol, frame=frame, D=D)
        return D, done

    with mp.Pool(workers, initializer=_init_worker, initargs=(Q, Qbar, shared)) as pool:
        # phase 1: probe D in batches of `workers` until a frame turns up
        for start in range(1, max_D + 1, workers):
            batch = range(start, min(start + workers, max_D + 1))
            for res in pool.imap_unordered(_task, [(D, (), probe_nodes, True) for D in batch]):
                take(res)
            if best["vol"] is not None:
                break
        # phase 2: one D at a time, one task per first-level subtree
        for D in range(1, max_D + 1):
            if best["vol"] is not None and D >= best["vol"]:
                break
            node = prob.root(D)
            if node is None:
                continue
            n = len(prob.expand(D, node, lambda: None, set()))
            tasks = [(D, (k,), max_nodes, False) for k in range(n)]
            for res in pool.imap_unordered(_task, tasks):
                if not take(res)[1]:
                    truncated.append(D)
    return _result(best["vol"], best["frame"], best["D"], max_D, truncated, frames)
