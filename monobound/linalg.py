"""Exact linear algebra over Q and Z on lists of lists.

Matrices are lists of rows. Rational entries are fractions.Fraction; integer
entries are int. Everything is exact so that lattice indices and boundary
entropies come out as exact rationals.
"""

from fractions import Fraction
from math import lcm


def to_frac(A):
    return [[Fraction(x) for x in row] for row in A]


def shape(A):
    return len(A), (len(A[0]) if A else 0)


def identity(n, one=1):
    return [[one if i == j else 0 * one for j in range(n)] for i in range(n)]


def transpose(A):
    return [list(col) for col in zip(*A)]


def matmul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def matsub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def matadd(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def scale(A, c):
    return [[c * a for a in row] for row in A]


def hstack(A, B):
    return [ra + rb for ra, rb in zip(A, B)]


def column(A, j):
    return [row[j] for row in A]


def from_columns(cols, nrows):
    if not cols:
        return [[] for _ in range(nrows)]
    return [list(r) for r in zip(*cols)]


def det(A):
    """Determinant by fraction-exact Gaussian elimination."""
    M = to_frac(A)
    n = len(M)
    d = Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            M[c], M[p] = M[p], M[c]
            d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return d


def inverse(A):
    n = len(A)
    M = [row + e for row, e in zip(to_frac(A), identity(n, Fraction(1)))]
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            raise ValueError("matrix is singular")
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [a / piv for a in M[c]]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return [row[n:] for row in M]


def rational_nullspace(A):
    """Basis (list of column vectors) of the right kernel of A over Q."""
    M = to_frac(A)
    m, n = shape(M)
    pivots = []
    r = 0
    for c in range(n):
        p = next((i for i in range(r, m) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        piv = M[r][c]
        M[r] = [a / piv for a in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        v = [Fraction(0)] * n
        v[f] = Fraction(1)
        for i, pc in enumerate(pivots):
            v[pc] = -M[i][f]
        basis.append(v)
    return basis


def common_denominator(A):
    d = 1
    for row in A:
        for x in row:
            d = lcm(d, Fraction(x).denominator)
    return d


def to_int(A):
    out = []
    for row in A:
        r = []
        for x in row:
            x = Fraction(x)
            if x.denominator != 1:
                raise ValueError(f"non-integer entry {x}")
            r.append(int(x))
        out.append(r)
    return out


def column_hnf(A):
    """Column-style echelon form of an integer matrix with its transform.

    Returns (H, U, rank) with U unimodular and A U = H. The first `rank`
    columns of H are linearly independent and generate the column lattice of
    A; the remaining columns of H are zero, so the matching columns of U form
    a Z-basis of the integer kernel of A.
    """
    m, n = shape(A)
    H = [list(map(int, row)) for row in A]
    U = identity(n)

    def colop(i, j, a, b, c, d):
        # (col_i, col_j) <- (a col_i + b col_j, c col_i + d col_j); ad - bc = +-1
        for M in (H, U):
            for row in M:
                x, y = row[i], row[j]
                row[i], row[j] = a * x + b * y, c * x + d * y

    p = 0
    for r in range(m):
        if p == n:
            break
        for j in range(p + 1, n):
            x, y = H[r][p], H[r][j]
            if y == 0:
                continue
            # extended Euclid: s x + t y = g
            g, s, t = _egcd(x, y)
            colop(p, j, s, t, -y // g, x // g)
        if H[r][p] != 0:
            if H[r][p] < 0:
                for M in (H, U):
                    for row in M:
                        row[p] = -row[p]
            p += 1
    return H, U, p


def _egcd(a, b):
    if b == 0:
        return (abs(a), 1 if a >= 0 else -1, 0)
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def integer_kernel(A):
    """Z-basis of {c in Z^n : A c = 0} for an integer matrix A, as columns."""
    m, n = shape(A)
    if m == 0:
        return identity(n)
    _, U, rank = column_hnf(A)
    return [row[rank:] for row in U]


def lattice_basis(generators):
    """Z-basis (as columns of an N x k matrix) of the lattice spanned by the
    columns of an integer matrix."""
    H, _, rank = column_hnf(generators)
    return [row[:rank] for row in H]


def isqrt_exact(n):
    """Return (a, b) with sqrt(n) = a * sqrt(b) and b squarefree, for int n >= 0."""
    a, b = 1, 1
    k = 2
    rem = n
    while k * k <= rem:
        e = 0
        while rem % k == 0:
            rem //= k
            e += 1
        a *= k ** (e // 2)
        b *= k ** (e % 2)
        k += 1
    b *= rem
    return a, b


def sqrt_rational(q):
    """Return (a, b) with sqrt(q) = a * sqrt(b), a rational, b squarefree int."""
    q = Fraction(q)
    if q < 0:
        raise ValueError("negative")
    num = q.numerator * q.denominator
    a, b = isqrt_exact(num)
    return Fraction(a, q.denominator), b


def format_sqrt(q):
    a, b = sqrt_rational(q)
    if b == 1:
        return str(a)
    if a == 1:
        return f"√{b}"
    return f"{a}√{b}"

