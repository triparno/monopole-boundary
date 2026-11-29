"""Standard Model fermions as left-handed Weyl components with Cartan weights.

Each generation is Q, u^c, d^c, L, e^c. Every multiplet is split into
its Weyl components, labelled by colour and weak-isospin index. Abelian
generators are integer-normalised:

    Y6   = 6Y                  Q: 1, u^c: -4, d^c: 2, L: -3, e^c: 6
    T3L  = 2 T^3 of SU(2)      doublet weights (+1, -1)
    T3c  = 2 T^3 of SU(3)      triplet weights (1, -1, 0)
    T8c  = 2 sqrt3 T^8 of SU(3) triplet weights (1, 1, -2)

Anti-triplets carry the negated colour weights. A candidate U(1)_X is an
integer vector constant on each multiplet: length 5 (applied to every
generation) or length 5 * ngen.
"""

from dataclasses import dataclass

MULTIPLETS = ("Q", "u^c", "d^c", "L", "e^c")
SLOTS = len(MULTIPLETS)

# name: (SU(3) rep, SU(2) rep, 6Y)
REPS = {
    "Q": ("3", "2", 1),
    "u^c": ("3bar", "1", -4),
    "d^c": ("3bar", "1", 2),
    "L": ("1", "2", -3),
    "e^c": ("1", "1", 6),
}

COLOUR_WEIGHTS = {
    "3": [(1, 1), (-1, 1), (0, -2)],
    "3bar": [(-1, -1), (1, -1), (0, 2)],
    "1": [(0, 0)],
}
ISOSPIN_WEIGHTS = {"2": [1, -1], "1": [0]}

CARTANS = ("Y6", "T3L", "T3c", "T8c")


@dataclass(frozen=True)
class Component:
    gen: int
    multiplet: str
    colour: int
    isospin: int
    Y6: int
    T3L: int
    T3c: int
    T8c: int

    @property
    def slot(self):
        """Index of this component's multiplet in a length-5*ngen charge vector."""
        return SLOTS * self.gen + MULTIPLETS.index(self.multiplet)


def components(ngen=1):
    """Weyl components of ngen generations."""
    out = []
    for g in range(ngen):
        for name in MULTIPLETS:
            c3, c2, y6 = REPS[name]
            for ci, (t3c, t8c) in enumerate(COLOUR_WEIGHTS[c3]):
                for ii, t3l in enumerate(ISOSPIN_WEIGHTS[c2]):
                    out.append(Component(g, name, ci, ii, y6, t3l, t3c, t8c))
    return out


def expand(x, ngen):
    """A length-5 or length-5*ngen multiplet vector as a length-5*ngen vector."""
    x = list(x)
    if len(x) == SLOTS:
        return x * ngen
    if len(x) == SLOTS * ngen:
        return x
    raise ValueError(f"charge vector must have length {SLOTS} or {SLOTS * ngen}")


def generator_charges(name, comps, x=None, ngen=1):
    """Charge of each component under a named generator or under X = x."""
    if name == "X":
        xv = expand(x, ngen)
        return [xv[c.slot] for c in comps]
    return [getattr(c, name) for c in comps]


def flavour_vector(ngen, gen, values):
    """Length-5*ngen vector equal to `values` (length 5) on one generation."""
    v = [0] * (SLOTS * ngen)
    v[SLOTS * gen: SLOTS * gen + SLOTS] = list(values)
    return v


# Named U(1)s on one generation, integer-normalised and primitive.
NAMED = {
    "6Y": (1, -4, 2, -3, 6),
    "3B": (1, -1, -1, 0, 0),
    "L": (0, 0, 0, 1, -1),
    "MRW": (0, 1, -1, 0, 0),
    "T3R quark": (0, -1, 1, 0, 0),
}


def lepton_flavour_difference(i, j, ngen=3):
    """L_i - L_j on ngen generations."""
    lep = NAMED["L"]
    v = [0] * (SLOTS * ngen)
    for k in range(SLOTS):
        v[SLOTS * i + k] += lep[k]
        v[SLOTS * j + k] -= lep[k]
    return v
