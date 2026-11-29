"""Dirac-allowed monopole fluxes and the minimal sectors carrying X flux.

A flux sector assigns a rational flux m_c to each preserved generator c. It is
allowed when every charged field sees an integer effective charge
sum_c m_c c_i: every fermion component, every W boson (T3L = +-2) and every
gluon (colour roots). The Higgs is not imposed, since its X charge is not
fixed by X alone.

With integer-normalised generators the allowed fluxes form the lattice dual
to the lattice spanned by the fields' charge vectors. The minimal X monopoles
are the allowed sectors with the smallest positive X flux and every other flux
in (-1/2, 1/2]: the fractional fluxes the X flux drags along, without extra
integer flux.
"""

from fractions import Fraction
from itertools import product
from math import gcd, lcm

from . import linalg as la
from .reduce import Monopole

# Gauge bosons charged under the Cartan torus: (T3L, T3c, T8c).
W_ROOTS = [(2, 0, 0), (-2, 0, 0)]
GLUON_ROOTS = [(0, 2, 0), (0, -2, 0), (0, 1, 3), (0, -1, -3), (0, -1, 3), (0, 1, -3)]


def charge_rows(mono):
    """Charge vectors (one entry per preserved generator) of all charged fields."""
    G = mono.generators
    rows = [tuple(mono.charges[g][i] for g in G) for i in range(len(mono.comps))]
    for t3l, t3c, t8c in W_ROOTS + GLUON_ROOTS:
        vals = {"T3L": t3l, "T3c": t3c, "T8c": t8c}
        row = tuple(vals.get(g, 0) for g in G)
        if any(row):
            rows.append(row)
    return rows


def independent_generators(mono):
    """Drop X when its charges duplicate a Standard Model generator (X = 6Y)."""
    G = mono.generators
    if "X" in G and any(mono.charges["X"] == mono.charges[g] for g in G if g != "X"):
        return tuple(g for g in G if g != "X")
    return G


def x_direction(mono):
    """The generator carrying X: X itself, or the SM generator it duplicates."""
    if "X" in mono.generators:
        return "X"
    x = _x_charges(mono)
    for g in mono.generators:
        if mono.charges[g] == x:
            return g
    raise ValueError("X is not among the preserved generators")


def _x_charges(mono):
    from .sm import generator_charges
    return generator_charges("X", mono.comps, mono.x, mono.ngen)


def allowed_basis(mono):
    """Columns of a basis of the allowed flux lattice (dual of the charge lattice)."""
    rows = charge_rows(mono)
    k = len(mono.generators)
    B = la.lattice_basis(la.transpose([list(r) for r in rows]))  # k x k, columns
    if len(B[0]) != k:
        raise ValueError("charge lattice is not full rank: drop dependent generators")
    return la.transpose(la.inverse(B))  # columns of B^{-T}


def is_allowed(mono, flux):
    G = mono.generators
    return all(
        sum(Fraction(flux.get(g, 0)) * r[a] for a, g in enumerate(G)).denominator == 1
        for r in charge_rows(mono)
    )


def minimal_x_flux(mono, along="X"):
    """Smallest positive flux along one generator in the allowed lattice."""
    a = mono.generators.index(along)
    vals = [Fraction(v) for v in allowed_basis(mono)[a] if v != 0]
    num = 0
    den = 1
    for v in vals:
        den = lcm(den, v.denominator)
    for v in vals:
        num = gcd(num, int(v * den))
    return Fraction(num, den)


def minimal_sectors(mono, along="X"):
    """All allowed sectors with the minimal positive flux along `along` and
    every other flux in (-1/2, 1/2]."""
    G = mono.generators
    mu = minimal_x_flux(mono, along)
    basis = allowed_basis(mono)
    den = 1
    for row in basis:
        for v in row:
            den = lcm(den, Fraction(v).denominator)
    steps = [Fraction(n, den) for n in range(-den // 2 + 1, den // 2 + 1)]
    others = [g for g in G if g != along]
    out = []
    for vals in product(steps, repeat=len(others)):
        flux = dict(zip(others, vals))
        flux[along] = mu
        if is_allowed(mono, flux):
            out.append({g: flux[g] for g in G})
    return mu, out


def make_monopole(x, ngen=1, generators=None):
    """A Monopole with duplicate generators removed, so its flux lattice is full rank."""
    from .reduce import DEFAULT_GENERATORS
    mono = Monopole(x, ngen, generators or DEFAULT_GENERATORS)
    keep = independent_generators(mono)
    if keep != mono.generators:
        mono = Monopole(x, ngen, keep)
    return mono
