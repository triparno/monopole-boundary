"""Boundary states for chiral U(1)^N symmetries of 2d Weyl fermions.

Implements the construction of Boyle Smith and Tong, arXiv:1912.01602.

N left-moving Weyl fermions carry charges Q[alpha][i] and N right-moving Weyl
fermions carry charges Qbar[alpha][i] under U(1)^N, alpha = 1..N. A boundary
preserving all N U(1)s exists when the mixed anomalies vanish,

    Q Q^T = Qbar Qbar^T,

and it is labelled by the rational orthogonal matrix R = Qbar^{-1} Q. The
boundary state is a sum over the lattice

    Lambda[R] = { lambda in Z^N : R lambda in Z^N },

and its Affleck-Ludwig boundary entropy is

    g_R = sqrt(Vol Lambda[R]).

On an interval with boundaries R and R' the ground-state degeneracy is

    G[R, R'] = sqrt(Vol Lambda[R] Vol Lambda[R']) / Vol Lambda[R, R']
               * sqrt(det'(1 - R^T R')),

with Lambda[R, R'] = { lambda in Z^N : R lambda = R' lambda in Z^N } and det'
the product of non-zero eigenvalues.

All quantities are exact: volumes are integers or square roots of integers,
and squared quantities are returned as fractions.Fraction.
"""

from dataclasses import dataclass, field
from fractions import Fraction

from . import linalg as la


def anomaly_matrices(Q, Qbar):
    """Return (Q Q^T, Qbar Qbar^T)."""
    return la.matmul(Q, la.transpose(Q)), la.matmul(Qbar, la.transpose(Qbar))


def is_anomaly_free(Q, Qbar):
    A, B = anomaly_matrices(la.to_frac(Q), la.to_frac(Qbar))
    return A == B


def r_matrix(Q, Qbar):
    """R = Qbar^{-1} Q, checked to be orthogonal."""
    Q, Qbar = la.to_frac(Q), la.to_frac(Qbar)
    n, m = la.shape(Q)
    if n != m or la.shape(Qbar) != (n, m):
        raise ValueError("Q and Qbar must both be N x N")
    if not is_anomaly_free(Q, Qbar):
        raise ValueError("charges are anomalous: Q Q^T != Qbar Qbar^T")
    R = la.matmul(la.inverse(Qbar), Q)
    check_orthogonal(R)
    return R


def check_orthogonal(R):
    N = len(R)
    if la.matmul(la.transpose(R), R) != la.identity(N, Fraction(1)):
        raise ValueError("R is not orthogonal")


def lattice(R):
    """Z-basis of Lambda[R] as the columns of an integer N x N matrix.

    Lambda[R] = Z^N ∩ R^T Z^N is the dual of Z^N + R^T Z^N, since both Z^N and
    R^T Z^N are self-dual for orthogonal R.
    """
    R = la.to_frac(R)
    N = len(R)
    D = la.common_denominator(R)
    gens = la.to_int(la.scale(la.hstack(la.identity(N, Fraction(1)), la.transpose(R)), D))
    S = la.lattice_basis(gens)  # columns span D (Z^N + R^T Z^N)
    if len(S[0]) != N:
        raise ValueError("sum lattice is not full rank")
    # dual basis of S/D is D * S^{-T}
    B = la.scale(la.transpose(la.inverse(S)), D)
    return la.to_int(B)


def lattice_volume(R):
    """Vol Lambda[R] = [Z^N : Lambda[R]], an integer."""
    v = abs(la.det(lattice(R)))
    assert v.denominator == 1
    return int(v)


def g_squared(R):
    return Fraction(lattice_volume(R))


def g_value(R):
    """Boundary entropy g_R as a string like '√5'."""
    return la.format_sqrt(g_squared(R))


def intersection_lattice(R, Rp):
    """Z-basis of Lambda[R, R'] as columns of an N x k integer matrix."""
    R, Rp = la.to_frac(R), la.to_frac(Rp)
    N = len(R)
    B = lattice(R)
    Dm = la.matsub(R, Rp)
    D = la.common_denominator(Dm)
    A = la.to_int(la.scale(la.matmul(Dm, B), D))
    K = la.integer_kernel(A)
    k = len(K[0]) if K and K[0] else 0
    if k == 0:
        return [[] for _ in range(N)]
    return la.matmul(B, K)


def intersection_volume_squared(R, Rp):
    """(Vol Lambda[R, R'])^2 = det of the Gram matrix; 1 for the zero lattice."""
    L = intersection_lattice(R, Rp)
    if not L or not L[0]:
        return Fraction(1)
    gram = la.matmul(la.transpose(L), L)
    return la.det(gram)


def det_prime(M):
    """Product of non-zero eigenvalues of a normal rational matrix M.

    Uses det(M + P) with P the orthogonal projector onto ker M, which equals
    det' M because M preserves ker(M)^perp.
    """
    M = la.to_frac(M)
    K = la.rational_nullspace(M)
    if not K:
        return la.det(M)
    Kc = la.from_columns(K, len(M))
    P = la.matmul(la.matmul(Kc, la.inverse(la.matmul(la.transpose(Kc), Kc))), la.transpose(Kc))
    return la.det(la.matadd(M, P))


def plus_one_multiplicity(R, Rp):
    """n_+ : number of +1 eigenvalues of R^T R' (dimension of ker(R - R'))."""
    return len(la.rational_nullspace(la.matsub(la.to_frac(R), la.to_frac(Rp))))


def degeneracy_squared(R, Rp):
    """G[R, R']^2 as an exact fraction."""
    R, Rp = la.to_frac(R), la.to_frac(Rp)
    N = len(R)
    M = la.matsub(la.identity(N, Fraction(1)), la.matmul(la.transpose(R), Rp))
    return (g_squared(R) * g_squared(Rp) * det_prime(M)
            / intersection_volume_squared(R, Rp))


def degeneracy(R, Rp):
    """G[R, R'] as a string like '3√2'."""
    return la.format_sqrt(degeneracy_squared(R, Rp))


def same_class(R, Rp):
    """True when G[R, R'] is an integer (no unpaired Majorana zero mode)."""
    _, b = la.sqrt_rational(degeneracy_squared(R, Rp))
    if b not in (1, 2):
        raise ValueError(f"G^2 = {degeneracy_squared(R, Rp)} is outside Z ∪ √2 Z")
    return b == 1


@dataclass
class BoundaryCondition:
    """A symmetric boundary condition fixed by full-rank charges (Q, Qbar)."""

    Q: list
    Qbar: list
    R: list = field(init=False)

    def __post_init__(self):
        self.R = r_matrix(self.Q, self.Qbar)

    @property
    def volume(self):
        return lattice_volume(self.R)

    @property
    def g(self):
        return g_value(self.R)

    @property
    def ln_g(self):
        from math import log
        return 0.5 * log(self.volume)


# Standard boundary conditions of Boyle Smith-Tong section 4.1.

def vector(N):
    return la.identity(N, Fraction(1))


def axial(N):
    return la.scale(la.identity(N, Fraction(1)), -1)


def dyon(N):
    """R_ij = delta_ij - 2/N."""
    return [[Fraction(int(i == j)) - Fraction(2, N) for j in range(N)] for i in range(N)]
