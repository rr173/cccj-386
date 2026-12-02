"""Exact containment of a screen curve inside an axis-aligned rectangle.

A prop requires that a joint's *screen* position stay inside
``[xmin,xmax] x [ymin,ymax]`` for the whole of a closed shot-time interval; the
endpoints count.  The screen curve is piecewise cubic, so on every piece the
question is four closed-interval polynomial inequalities:

    x(t) - xmin >= 0,  xmax - x(t) >= 0,  y(t) - ymin >= 0,  ymax - y(t) >= 0.

Each is decided exactly by :func:`polyexact.nonnegative_on`, which examines the
rational endpoints and every interior critical point (roots of the derivative,
a quadratic, in exact rational-or-surd form).  No sampling is performed and the
check is exhaustive.

The *decision* is always exact.  For reporting, a violating interval is located
by an exact bisection that only ever asks the exact decision predicate, so the
reported witness is a rational point that genuinely violates the box, and the
reported period is the exact rational intersection of the piece with the prop's
required interval (never an approximation dressed up as a boundary).
"""

from fractions import Fraction

from . import polyexact as P


def violates_on(q, bound, a, b):
    """Exact: does ``q`` violate ``bound`` somewhere in ``[a, b]``?

    ``bound == "min"`` requires ``q >= 0``; ``"max"`` requires ``q <= 0``.
    """
    p = q if bound == "min" else P.neg(q)
    return not P.nonnegative_on(p, Fraction(a), Fraction(b))


def _sign(q, t):
    v = P.evaluate(q, t)
    return (v > 0) - (v < 0)


def _violates(q, bound, t):
    s = _sign(q, t)
    return s < 0 if bound == "min" else s > 0


def _witness(q, bound, a, b):
    """A rational time that genuinely violates the bound.

    ``violates_on(q, bound, a, b)`` has already made the exact decision that a
    violation exists.  Any violating point lies in ``[a, b]``, so at least one
    half of any midpoint split violates (as a closed interval, so a violation
    at the midpoint itself counts).  Bisecting into a violating half therefore
    always makes progress and converges onto a rational point that really
    violates -- which is what the report quotes.  A strict violation always has
    positive-length neighbourhood (a polynomial with a negative value at one
    point is negative on an interval around it), so the loop terminates.
    """
    a, b = Fraction(a), Fraction(b)
    for _ in range(64):
        m = (a + b) / 2
        if _violates(q, bound, m):
            return m
        if violates_on(q, bound, a, m):
            b = m
        else:
            a = m
    raise AssertionError("violation reported but no violating rational found")


def check_piece(piece, xmin, xmax, ymin, ymax):
    """All box violations of one shot-time piece.

    Returns ``[(axis, bound, witness)]``; empty when the piece stays inside for
    its whole closed domain.
    """
    out = []
    for axis, poly, lo_b, hi_b in (("x", piece.x, xmin, xmax),
                                   ("y", piece.y, ymin, ymax)):
        for bound, target in (("min", lo_b), ("max", hi_b)):
            q = P.sub(poly, (Fraction(target),))
            if violates_on(q, bound, piece.t0, piece.t1):
                out.append((axis, bound,
                            _witness(q, bound, piece.t0, piece.t1)))
    return out


def contained(pieces, xmin, xmax, ymin, ymax):
    return all(not check_piece(p, xmin, xmax, ymin, ymax) for p in pieces)
