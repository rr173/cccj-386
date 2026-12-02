"""Exact polynomials over the rationals and exact real roots of degree <= 2.

Every constraint in this project is at most cubic in time, so its extrema are
at most quadratic; consequently root finding only ever needs the quadratic
formula -- but it is applied *exactly*:

* a rational root is returned as an exact ``Fraction``;
* an irrational root is represented as ``t = (-p + side*sqrt(D)) / 2`` with
  ``D`` a positive non-square rational, plus the side of the vertex it lies on;
* the sign of any expression ``m*t + n`` at such a root is decided by exact
  rational comparisons (see :func:`sign_at`), never by approximating ``t``.

A polynomial is a tuple of Fractions in ascending degree; the zero polynomial
is the empty tuple.  ``roots_of`` raises above degree 2 on purpose: the code
never builds a higher-degree constraint, and a numeric fallback would quietly
turn the exact semantics into an approximate one.
"""

from fractions import Fraction
from math import gcd, isqrt

ZERO = ()


# ------------------------------------------------------------ polynomial


def norm(p):
    p = [c if type(c) is Fraction else Fraction(c) for c in p]
    while p and p[-1] == 0:
        p.pop()
    return tuple(p)


def const(c):
    c = Fraction(c)
    return (c,) if c != 0 else ZERO


def add(a, b):
    n = max(len(a), len(b))
    return norm([(a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)
                 for i in range(n)])


def neg(a):
    return norm([-c for c in a])


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    if not a or not b:
        return ZERO
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    out[i + j] += ai * bj
    return norm(out)


def smul(a, s):
    return norm([Fraction(s) * c for c in a])


def degree(a):
    return len(norm(a)) - 1


def deriv(a):
    a = norm(a)
    return norm([i * a[i] for i in range(1, len(a))])


def evaluate(a, x):
    """Exact Horner evaluation at a rational ``x``.

    Done with integer arithmetic on a common denominator.  With
    ``x = xn/xd`` and coefficients ``a_i = num_i/den_i``:

        p(x) = (1 / (xd**n * L)) * sum_i (num_i * L/den_i) * xn**i * xd**(n-i)

    where ``L`` is the lcm of the coefficient denominators.  This is the hot
    path of every sign test, so it avoids per-operation ``Fraction``
    normalisation while staying exact.
    """
    a = norm(a)
    if not a:
        return Fraction(0)
    if type(x) is not Fraction:
        x = Fraction(x)
    xn, xd = x.numerator, x.denominator
    n = len(a)
    L = 1
    for c in a:
        d = c.denominator
        L = L // gcd(L, d) * d
    acc = 0
    for i in range(n - 1, -1, -1):
        acc = acc * xn + (a[i].numerator * (L // a[i].denominator)) * xd ** (
            n - 1 - i)
    return Fraction(acc, L * xd ** (n - 1))


def is_zero(a):
    return len(norm(a)) == 0


def first_difference(a, b):
    """None when ``a`` and ``b`` are the same polynomial, else a description
    of the first differing coefficient.  Used for exact curve equality."""
    a, b = norm(a), norm(b)
    n = max(len(a), len(b))
    for i in range(n):
        ca = a[i] if i < len(a) else Fraction(0)
        cb = b[i] if i < len(b) else Fraction(0)
        if ca != cb:
            return {"term": i, "a": ca, "b": cb}
    return None


# ---------------------------------------------------------------- roots


class Root:
    """A real root of a rational polynomial.

    Rational roots carry ``exact``.  Irrational roots carry the coefficients of
    the monic quadratic ``t**2 + p*t + q`` they solve, the ``D`` and ``side``
    such that ``t = (-p + side*sqrt(D)) / 2``, and a rational bracket
    ``lo < t < hi`` that contains no other root.  The bracket is for
    reporting/diagnostics only -- every decision uses the exact form.
    """

    __slots__ = ("exact", "p", "q", "D", "side", "lo", "hi")

    def __init__(self, exact=None, p=None, q=None, D=None, side=0, lo=None, hi=None):
        self.exact = exact
        self.p = p
        self.q = q
        self.D = D
        self.side = side
        self.lo = lo
        self.hi = hi

    @property
    def rational(self):
        return self.exact is not None

    def lower(self):
        return self.exact if self.rational else self.lo

    def upper(self):
        return self.exact if self.rational else self.hi

    def __repr__(self):
        if self.rational:
            return f"Root({self.exact})"
        if self.D is None:
            return f"Root(~[{self.lo},{self.hi}])"
        return f"Root({-self.p}/{2} {self.side:+d} sqrt({self.D})/2)"


def _surd_sign(X, Y, D):
    """Exact sign of ``X + Y*sqrt(D)`` for rational X, Y and D > 0."""
    if Y == 0:
        return (X > 0) - (X < 0)
    if X == 0:
        return (Y > 0) - (Y < 0)
    sx = (X > 0) - (X < 0)
    sy = (Y > 0) - (Y < 0)
    if sx == sy:
        return sx
    # opposite signs: compare |X| with |Y|*sqrt(D)
    lhs, rhs = X * X, Y * Y * D
    if lhs > rhs:
        return sx
    if lhs < rhs:
        return sy
    return 0


def sign_at(root, m, n):
    """Sign of ``m*t + n`` at the root ``t`` (exact, no approximation)."""
    m, n = Fraction(m), Fraction(n)
    if root.rational:
        v = m * root.exact + n
        return (v > 0) - (v < 0)
    if m == 0:
        return (n > 0) - (n < 0)
    # t = (-p + side*sqrt(D))/2  ->  m*t+n = (2n - m*p + m*side*sqrt(D))/2
    X = 2 * n - m * root.p
    Y = m * root.side
    return _surd_sign(X, Y, root.D)


def compare_to(root, x):
    """Sign of ``root - x``."""
    return sign_at(root, 1, -Fraction(x))


def in_open_interval(root, lo, hi):
    return compare_to(root, lo) > 0 and compare_to(root, hi) < 0


def _bracket(p, lo, hi):
    """Narrow a sign-change bracket just enough to contain one root and to be
    far narrower than any rational in the source data.

    2**-48 is far below the smallest rational any authored control value can
    produce, and keeping the bracket coarse makes every later exact sign test
    cheap: no decision in this codebase depends on the bracket width, only on
    the exact surd form, so this is purely a reporting/splitting convenience.
    """
    flo = evaluate(p, lo)
    target = Fraction(1, 2 ** 16)
    while hi - lo > target:
        m = (lo + hi) / 2
        fm = evaluate(p, m)
        if fm == 0:
            return m, m
        if (fm > 0) == (flo > 0):
            lo, flo = m, fm
        else:
            hi = m
    return lo, hi


def roots_of(p):
    """All real roots of a rational polynomial of degree <= 2, ascending."""
    p = norm(p)
    d = len(p) - 1
    if d <= 0:
        return []
    if d == 1:
        return [Root(exact=-p[0] / p[1])]
    if d > 2:
        raise ValueError(f"quadratic solver asked for degree {d}")
    a, b, c = p[2], p[1], p[0]
    if a < 0:
        a, b, c = -a, -b, -c
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    vertex = -b / (2 * a)
    if disc == 0:
        return [Root(exact=vertex)]
    # monic normal form t^2 + P t + Q
    P, Q = b / a, c / a
    rn, rd = isqrt(disc.numerator), isqrt(disc.denominator)
    if rn * rn == disc.numerator and rd * rd == disc.denominator:
        s = Fraction(rn, rd)
        r1 = (-b - s) / (2 * a)
        r2 = (-b + s) / (2 * a)
        return [Root(exact=r1), Root(exact=r2)]
    out = []
    for side in (-1, 1):
        # the polynomial is monotone on each side of the vertex, so a sign
        # change found there brackets exactly one root
        far = Fraction(1)
        inner = vertex
        sign_inner = evaluate(p, inner)
        while True:
            outer = vertex + side * far
            if (evaluate(p, outer) > 0) != (sign_inner > 0):
                lo, hi = (outer, inner) if side < 0 else (inner, outer)
                lo, hi = _bracket(p, lo, hi)
                out.append(Root(p=P, q=Q, D=disc / (a * a), side=side,
                                lo=lo, hi=hi))
                break
            far *= 2
            if far > 2 ** 40:
                raise AssertionError("failed to bracket an irrational root")
    out.sort(key=lambda r: r.lower())
    return out


def root_in_open_interval(root, lo, hi):
    return in_open_interval(root, Fraction(lo), Fraction(hi))


def sign_constant_on(p, lo, hi):
    """True when ``p`` has no root in the open interval and is not zero."""
    p = norm(p)
    if not p:
        return False
    if hi <= lo:
        return True
    return not any(in_open_interval(r, Fraction(lo), Fraction(hi))
                   for r in roots_of(p))


def sign_at_point(p, x):
    v = evaluate(p, x)
    return (v > 0) - (v < 0)


def nonnegative_on(p, lo, hi):
    """Exact test of ``p(t) >= 0`` for every t in the closed interval.

    A cubic attains its minimum on a closed interval at an endpoint or at an
    interior critical point that is a local minimum.  Endpoint values are
    rational; at an irrational critical point the sign is decided exactly by
    :func:`sign_at`.
    """
    p = norm(p)
    lo, hi = Fraction(lo), Fraction(hi)
    if hi < lo:
        return True
    if not p:
        return True
    if sign_at_point(p, lo) < 0 or sign_at_point(p, hi) < 0:
        return False
    dp = deriv(p)
    ddp = deriv(dp)
    for r in roots_of(dp):
        if not in_open_interval(r, lo, hi):
            continue
        if sign_at(r, ddp[1] if len(ddp) > 1 else 0,
                   ddp[0] if ddp else 0) <= 0:
            continue  # local maximum or inflection: not a minimum
        # local minimum: p(r) must be >= 0
        if _sign_at_root(p, r) < 0:
            return False
    return True


def _sign_at_root(p, root):
    """Sign of an arbitrary (degree <= 3) polynomial at a quadratic root."""
    if root.rational:
        v = evaluate(p, root.exact)
        return (v > 0) - (v < 0)
    # reduce p modulo the monic quadratic t^2 + p_ * t + q_
    coeffs = list(norm(p))
    while len(coeffs) >= 3:
        lead = coeffs[-1]
        shift = len(coeffs) - 3
        # subtract lead * t^shift * (t^2 + P t + Q)
        coeffs[shift + 2] -= lead
        coeffs[shift + 1] -= lead * root.p
        coeffs[shift] -= lead * root.q
        coeffs = list(norm(coeffs))
    m = coeffs[1] if len(coeffs) > 1 else Fraction(0)
    n = coeffs[0] if len(coeffs) > 0 else Fraction(0)
    return sign_at(root, m, n)


def interval_of_roots(p, lo, hi):
    """Sorted exact roots in the open interval ``(lo, hi)``."""
    return [r for r in roots_of(p) if in_open_interval(r, Fraction(lo), Fraction(hi))]
