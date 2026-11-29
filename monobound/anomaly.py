"""4d anomaly polynomial of U(1)_X x U(1)_Y x SU(2) x SU(3) from representation data.

Computed from dimensions, Dynkin indices T(R) and cubic indices A(R) of each
multiplet, without reference to Cartan weights, and then restricted to the
Cartan torus in the normalisation of sm.py. This is the reference the monopole
reduction is checked against.
"""

from fractions import Fraction
from itertools import permutations, product

from . import sm

DIM = {"1": 1, "2": 2, "3": 3, "3bar": 3}
DYNKIN = {"1": Fraction(0), "2": Fraction(1, 2), "3": Fraction(1, 2), "3bar": Fraction(1, 2)}
CUBIC = {"1": 0, "3": 1, "3bar": -1}

# Sum over a representation's weights of (scaled Cartan)^2 = NORM2 * T(R):
#   T3L = 2 T^3:            4 T(R)
#   T3c = 2 T^3:            4 T(R)
#   T8c = 2 sqrt3 T^8:     12 T(R)
NORM2 = {"T3L": 4, "T3c": 4, "T8c": 12}
# Sum over weights of (T3c)^2 T8c and (T8c)^3 = coefficient * A(R).
CUBIC_CARTAN = {("T3c", "T3c", "T8c"): 2, ("T8c", "T8c", "T8c"): -6}


def coefficients(x, ngen=1):
    """Named 4d anomaly coefficients, with X and 6Y as the abelian charges."""
    xv = sm.expand(x, ngen)
    c = {k: Fraction(0) for k in (
        "X^3", "X^2 Y", "X Y^2", "Y^3", "X grav", "Y grav",
        "X SU2^2", "Y SU2^2", "X SU3^2", "Y SU3^2", "SU3^3",
    )}
    for g in range(ngen):
        for k, name in enumerate(sm.MULTIPLETS):
            r3, r2, y = sm.REPS[name]
            X = xv[sm.SLOTS * g + k]
            d = DIM[r3] * DIM[r2]
            c["X^3"] += d * X ** 3
            c["X^2 Y"] += d * X * X * y
            c["X Y^2"] += d * X * y * y
            c["Y^3"] += d * y ** 3
            c["X grav"] += d * X
            c["Y grav"] += d * y
            c["X SU2^2"] += DIM[r3] * DYNKIN[r2] * X
            c["Y SU2^2"] += DIM[r3] * DYNKIN[r2] * y
            c["X SU3^2"] += DIM[r2] * DYNKIN[r3] * X
            c["Y SU3^2"] += DIM[r2] * DYNKIN[r3] * y
            c["SU3^3"] += DIM[r2] * CUBIC[r3]
    return c


def cartan_tensor(x, generators, ngen=1):
    """T_cab on the preserved torus, built from the anomaly coefficients."""
    c = coefficients(x, ngen)
    abelian = {"X": "X", "Y6": "Y"}
    T = {k: Fraction(0) for k in product(generators, repeat=3)}

    def put(key, value):
        for p in set(permutations(key)):
            if all(g in generators for g in p):
                T[p] = value

    for a, b, d in product(abelian, repeat=3):
        if a in generators and b in generators and d in generators:
            nx = [abelian[a], abelian[b], abelian[d]].count("X")
            name = {3: "X^3", 2: "X^2 Y", 1: "X Y^2", 0: "Y^3"}[nx]
            T[(a, b, d)] = c[name]
    for u in abelian:
        for h in ("T3L",):
            put((u, h, h), NORM2[h] * c[f"{abelian[u]} SU2^2"])
        for h in ("T3c", "T8c"):
            put((u, h, h), NORM2[h] * c[f"{abelian[u]} SU3^2"])
    for key, coef in CUBIC_CARTAN.items():
        put(key, coef * c["SU3^3"])
    return T


def gravitational(x, generators, ngen=1):
    c = coefficients(x, ngen)
    names = {"X": "X grav", "Y6": "Y grav"}
    return {g: (c[names[g]] if g in names else Fraction(0)) for g in generators}
