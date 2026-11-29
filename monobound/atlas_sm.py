"""Three-generation Standard Model fermions: anomaly-free U(1) charges.

Two problems, both by meet-in-the-middle over generations:

* extensions(height): U(1)_X alongside Y, with |charges| <= height
  (conditions X SU(3)^2, X SU(2)^2, X Y^2, X^2 Y, X^3, X-gravity);
* z6_family(wmax): X = 6Y + 6W as the only abelian factor, the assignments
  locked to the Z6 centre, with |W| <= wmax (conditions X SU(3)^2, X SU(2)^2,
  X-gravity, X^3, which for 6Y + 6W read: W SU(3)^2, W SU(2)^2, W-gravity and
  sum 3 y^2 w + 3 y w^2 + w^3 = 0, with y = 6Y / 6 absorbed into integers).

Vectors are length 15 (5 slots per generation) and are
reported once per class under per-species permutations and overall sign.
"""

from itertools import product
from math import gcd

from .sm import MULTIPLETS, REPS

SPECIES = MULTIPLETS
DIM = {"1": 1, "2": 2, "3": 3, "3bar": 3}
Y6 = {name: REPS[name][2] for name in SPECIES}


def _dims(name):
    r3, r2, _ = REPS[name]
    return DIM[r3], DIM[r2]


def extension_terms(x):
    su3 = su2 = yy = xxy = cube = grav = 0
    for name, q in zip(SPECIES, x):
        d3, d2 = _dims(name)
        y = Y6[name]
        if d3 > 1:
            su3 += d2 * q
        if d2 > 1:
            su2 += d3 * q
        yy += d3 * d2 * q * y * y
        xxy += d3 * d2 * q * q * y
        cube += d3 * d2 * q ** 3
        grav += d3 * d2 * q
    return (su3, su2, yy, xxy, cube, grav)


def family_terms(w):
    """Anomaly terms of 6Y + 6W beyond those of 6Y, divided by 6 or 216."""
    su3 = su2 = grav = cube = 0
    for name, v in zip(SPECIES, w):
        d3, d2 = _dims(name)
        y = Y6[name]
        if d3 > 1:
            su3 += d2 * v
        if d2 > 1:
            su2 += d3 * v
        grav += d3 * d2 * v
        # (y + 6v)^3 - y^3 = 18 y^2 v + 108 y v^2 + 216 v^3 ; divide by 18
        cube += d3 * d2 * (y * y * v + 6 * y * v * v + 12 * v ** 3)
    return (su3, su2, grav, cube)


def _canonical(gens, signs=(1, -1)):
    best = None
    for sign in signs:
        species = [sorted(sign * t[s] for t in gens) for s in range(5)]
        key = tuple(tuple(species[s][k] for s in range(5)) for k in range(len(gens)))
        if best is None or key < best:
            best = key
    return best


def _search(values, terms, signs):
    tuples = list(product(values, repeat=5))
    tab = {t: terms(t) for t in tuples}
    by = {}
    for t, a in tab.items():
        by.setdefault(a, []).append(t)
    found = set()
    for i, t1 in enumerate(tuples):
        a1 = tab[t1]
        for t2 in tuples[i:]:
            a2 = tab[t2]
            need = tuple(-(u + v) for u, v in zip(a1, a2))
            for t3 in by.get(need, ()):
                if t3 >= t2:
                    found.add(_canonical((t1, t2, t3), signs))
    return found


def _flat(gens):
    out = []
    for t in gens:
        out += list(t)
    return tuple(out)


def extensions(height):
    """Primitive nonzero U(1)_X alongside Y, |charges| <= height, one per class."""
    out = []
    for gens in _search(range(-height, height + 1), extension_terms, (1, -1)):
        flat = [c for t in gens for c in t]
        if not any(flat):
            continue
        g = 0
        for c in flat:
            g = gcd(g, c)
        if g == 1:
            out.append(_flat(gens))
    return sorted(out)


def z6_family(wmax):
    """X = 6Y + 6W anomaly-free with |W| <= wmax, primitive, one per class.

    W is taken up to per-species permutations only; the overall sign is fixed
    by the +6Y."""
    out = set()
    for gens in _search(range(-wmax, wmax + 1), family_terms, (1,)):
        x = []
        for t in gens:
            x += [Y6[s] + 6 * v for s, v in zip(SPECIES, t)]
        g = 0
        for c in x:
            g = gcd(g, c)
        if g == 1:
            out.add(tuple(x))
    return sorted(out, key=lambda v: (max(map(abs, v)), v))
