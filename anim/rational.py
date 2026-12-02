"""Exact arithmetic helpers.

All time, retiming and geometry values are exact rationals.  Float -> Fraction
conversion uses ``Fraction(str(x))`` so that a decimal literal such as ``1.15``
is read as 23/20 (never as the nearest binary double), while an integral float
such as ``0.0`` stays exact.
"""

from fractions import Fraction


def to_frac(x, what="value"):
    """Convert a JSON scalar to an exact Fraction.

    Accepted: ``int``, finite ``float`` (via its decimal spelling), and
    strings in any form ``Fraction`` accepts (``"3"``, ``"1/3"``, ``"1.25"``,
    ``"-2/7"``).  Booleans and non-finite floats are rejected rather than
    coerced -- silently turning ``true`` into 1 or NaN into a fraction would
    hide a malformed request.
    """
    if isinstance(x, bool):
        raise ValueError(f"{what}: booleans are not numbers")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError(f"{what}: non-finite number {x!r}")
        return Fraction(str(x))
    if isinstance(x, str):
        try:
            return Fraction(x)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(
                f"{what}: not an exact rational literal: {x!r}") from exc
    raise ValueError(
        f"{what}: expected number or rational string, got "
        f"{type(x).__name__}")


def fmt(q):
    """Human readable exact form, ``p/q`` (or ``p`` when the denominator is 1)."""
    q = Fraction(q)
    return (f"{q.numerator}/{q.denominator}" if q.denominator != 1
            else str(q.numerator))


def json_num(q):
    """Serialise a Fraction for output without losing exactness.

    Integers stay JSON integers; everything else is the exact ``"p/q"``
    string, so no consumer can accidentally read a rounded float.
    """
    q = Fraction(q)
    return (q.numerator if q.denominator == 1
            else f"{q.numerator}/{q.denominator}")
