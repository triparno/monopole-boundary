"""Flux sectors of SU(3) x SU(2) x U(1)_Y / Gamma for Gamma in Z6, Z3, Z2, 1.

A sector of the matter-allowed flux lattice (flux.py) has an SU(2) centre
class (the T3L flux is half-integral) and an SU(3) centre class (the colour
flux gives a fundamental non-integer charges). The global form with quotient
Gamma admits exactly the sectors whose classes lie in Gamma: Z6 admits all,
Z3 only trivial SU(2) class, Z2 only trivial SU(3) class, and the trivial
quotient neither.

A sector is stable in the sense of Brandt and Neri (Nucl. Phys. B161 (1979)
253) when every W boson and gluon has effective charge |q| <= 1: the root
charges are 2 m(T3L) for SU(2) and m(T3c) a + m(T8c) b for the SU(3) roots
(a, b) = (2, 0), (1, 3), (-1, 3). A sector with some |q| >= 2 has an unstable
mode, and each topological class keeps only its stable representatives.
"""

from fractions import Fraction
from itertools import product

from .flux import is_allowed

QUOTIENTS = {"Z6": (True, True), "Z3": (False, True), "Z2": (True, False), "1": (False, False)}
FUNDAMENTAL = [(1, 1), (-1, 1), (0, -2)]


def su2_class(flux):
    return Fraction(flux.get("T3L", 0)).denominator != 1


def su3_class(flux):
    m3, m8 = Fraction(flux.get("T3c", 0)), Fraction(flux.get("T8c", 0))
    return any((m3 * a + m8 * b).denominator != 1 for a, b in FUNDAMENTAL)


ROOTS3 = [(2, 0), (1, 3), (-1, 3)]


def brandt_neri_stable(flux):
    m2 = Fraction(flux.get("T3L", 0))
    m3, m8 = Fraction(flux.get("T3c", 0)), Fraction(flux.get("T8c", 0))
    return abs(2 * m2) <= 1 and all(abs(m3 * a + m8 * b) <= 1 for a, b in ROOTS3)


def admitted(flux, quotient):
    allow2, allow3 = QUOTIENTS[quotient]
    return (allow2 or not su2_class(flux)) and (allow3 or not su3_class(flux))


def minimal_sectors(mono, along, quotient, den=6, stable=False):
    """Sectors admitted by the quotient with the smallest positive flux along
    `along` and every other flux in (-1/2, 1/2]; with `stable`, only the
    Brandt-Neri stable ones."""
    G = mono.generators
    steps = [Fraction(n, den) for n in range(-den // 2 + 1, den // 2 + 1)]
    others = [g for g in G if g != along]
    for k in range(1, den * 4 + 1):
        mu = Fraction(k, den)
        found = []
        for vals in product(steps, repeat=len(others)):
            flux = dict(zip(others, vals))
            flux[along] = mu
            if is_allowed(mono, flux) and admitted(flux, quotient) and \
                    (not stable or brandt_neri_stable(flux)):
                found.append({g: flux[g] for g in G})
        if found:
            return mu, found
    return None, []
