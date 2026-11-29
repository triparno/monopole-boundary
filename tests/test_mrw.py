"""Gate for stage 1: the Minahan-Ramond-Warner hypercharge at unit flux.

X = (Q, u^c, d^c, L, e^c) -> (0, 1, -1, 0, 0). A unit monopole of X
alone leaves the three colours of u^c (q = +1) moving one way and the three
colours of d^c (q = -1) the other. Preserving X and both colour Cartans makes
the 2d charges full rank, and the boundary is the N = 3 dyon with g = sqrt 3.
"""

from monobound import BoundaryCondition, dyon


def colour_rows(basis):
    # u^c and d^c are both anti-triplets, so they carry identical Cartan weights.
    return [list(r) for r in basis]


def mrw_bc(colour_basis):
    cart = colour_rows(colour_basis)
    Q = [[1, 1, 1]] + cart        # u^c, X = +1
    Qbar = [[-1, -1, -1]] + cart  # d^c, X = -1
    return BoundaryCondition(Q, Qbar)


def test_mrw_unit_flux_is_dyon():
    bc = mrw_bc([(1, -1, 0), (1, 1, -2)])
    assert bc.R == dyon(3)
    assert bc.volume == 3
    assert bc.g == "√3"


def test_mrw_independent_of_cartan_basis():
    for basis in ([(1, -1, 0), (0, 1, -1)], [(2, -1, -1), (0, 1, -1)], [(-1, 1, 0), (1, 1, -2)]):
        assert mrw_bc(basis).g == "√3"
