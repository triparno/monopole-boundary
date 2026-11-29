"""Reduction of 4d Weyl fermions on a Cartan monopole to 2d chiral fermions.

A background monopole has flux m_c along each preserved abelian generator c.
A Weyl component i sees the effective charge

    q_i(m) = sum_c m_c c_i,

and its lowest partial wave gives |q_i| two-dimensional chiral fermions,
in-moving for q_i > 0 and out-moving for q_i < 0, each carrying the 4d charges
of component i. A symmetric boundary condition at the core needs the 2d
anomalies of every preserved generator to vanish:

    A_ab(m) = sum_i q_i(m) a_i b_i = 0   for all preserved a, b,
    sum_i q_i(m) = 0.

Expanding in the fluxes, A_ab(m) = sum_c m_c T_cab with T_cab = sum_i c_i a_i b_i
the cubic anomaly tensor of the preserved torus, and sum_i q_i = sum_c m_c grav_c.
"""

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product

from . import sm

DEFAULT_GENERATORS = ("X", "Y6", "T3L", "T3c", "T8c")


@dataclass
class Monopole:
    """Matter, preserved generators and the U(1)_X charge vector."""

    x: tuple
    ngen: int = 1
    generators: tuple = DEFAULT_GENERATORS
    comps: list = field(init=False)
    charges: dict = field(init=False)

    def __post_init__(self):
        self.comps = sm.components(self.ngen)
        self.charges = {
            g: sm.generator_charges(g, self.comps, self.x, self.ngen)
            for g in self.generators
        }

    # 4d data -----------------------------------------------------------

    def anomaly_tensor(self):
        """T[(c, a, b)] = sum_i c_i a_i b_i over preserved generators."""
        G = self.generators
        ch = self.charges
        return {
            (c, a, b): sum(ci * ai * bi for ci, ai, bi in zip(ch[c], ch[a], ch[b]))
            for c, a, b in product(G, repeat=3)
        }

    def gravitational(self):
        return {c: sum(self.charges[c]) for c in self.generators}

    # flux sectors ------------------------------------------------------

    def effective_charges(self, flux):
        """q_i(m); raises if some q_i is not an integer (Dirac quantisation)."""
        flux = self._flux(flux)
        q = []
        for i in range(len(self.comps)):
            v = sum(Fraction(m) * self.charges[g][i] for g, m in flux.items())
            if v.denominator != 1:
                raise ValueError(f"flux {flux} is not Dirac-quantised for {self.comps[i]}")
            q.append(int(v))
        return q

    def is_quantised(self, flux):
        try:
            self.effective_charges(flux)
            return True
        except ValueError:
            return False

    def reduce(self, flux):
        return Reduced(self, self._flux(flux), self.effective_charges(flux))

    def _flux(self, flux):
        if isinstance(flux, dict):
            unknown = set(flux) - set(self.generators)
            if unknown:
                raise ValueError(f"flux along unpreserved generators {unknown}")
            return {g: Fraction(flux.get(g, 0)) for g in self.generators}
        flux = list(flux)
        if len(flux) != len(self.generators):
            raise ValueError("flux needs one entry per generator")
        return {g: Fraction(m) for g, m in zip(self.generators, flux)}


@dataclass
class Reduced:
    """The 2d chiral theory on the monopole core for one flux sector."""

    monopole: Monopole
    flux: dict
    q: list

    @property
    def n_in(self):
        return sum(v for v in self.q if v > 0)

    @property
    def n_out(self):
        return sum(-v for v in self.q if v < 0)

    def modes(self):
        """(direction, component) for each 2d fermion; direction +1 in, -1 out."""
        out = []
        for c, v in zip(self.monopole.comps, self.q):
            out.extend([(1 if v > 0 else -1, c)] * abs(v))
        return out

    def charge_rows(self):
        """(Q, Qbar): rows per preserved generator, columns per in / out mover."""
        ch = self.monopole.charges
        G = self.monopole.generators
        ins = [i for i, v in enumerate(self.q) for _ in range(max(v, 0))]
        outs = [i for i, v in enumerate(self.q) for _ in range(max(-v, 0))]
        Q = [[ch[g][i] for i in ins] for g in G]
        Qbar = [[ch[g][i] for i in outs] for g in G]
        return Q, Qbar

    def anomaly_matrix(self):
        """A_ab = sum_i q_i a_i b_i: the 2d mixed anomalies, in minus out."""
        ch = self.monopole.charges
        G = self.monopole.generators
        return {
            (a, b): sum(qi * ai * bi for qi, ai, bi in zip(self.q, ch[a], ch[b]))
            for a, b in product(G, repeat=2)
        }

    def gravitational(self):
        return sum(self.q)

    def failures(self):
        """Non-vanishing 2d anomalies, as {(a, b): value} plus 'grav'."""
        bad = {k: v for k, v in self.anomaly_matrix().items() if v != 0 and k[0] <= k[1]}
        if self.gravitational() != 0:
            bad["grav"] = self.gravitational()
        return bad

    def admits_symmetric_boundary(self):
        """True when every perturbative 2d anomaly of the preserved torus vanishes."""
        return not self.failures()


def unit_fluxes(monopole):
    """Unit flux along each preserved generator."""
    G = monopole.generators
    return {g: {h: int(h == g) for h in G} for g in G}
