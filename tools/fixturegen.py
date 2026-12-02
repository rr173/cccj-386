"""Turn exact polynomial definitions into Bézier source material.

Used by the test fixtures so that curves which must join can be written as
polynomial coefficients (exact rationals) and still be emitted in the authored
Bézier form.  For a cubic ``p`` on ``[a, b]``:

    c0 = p(a)
    c1 = p(a) + (b-a)/3 * p'(a)
    c2 = p(b) - (b-a)/3 * p'(b)
    c3 = p(b)
"""

import json
from fractions import Fraction
from math import comb

from anim.rational import json_num, to_frac


def bezier_from_power(poly, t0, t1):
    """``poly`` ascending coefficients -> 4 Bézier control values (scalars)."""
    a, b = Fraction(t0), Fraction(t1)
    h = b - a

    def ev(t):
        return sum(Fraction(c) * t ** i for i, c in enumerate(poly))

    def dv(t):
        return sum(i * Fraction(c) * t ** (i - 1)
                   for i, c in enumerate(poly) if i >= 1)

    return [ev(a), ev(a) + h * dv(a) / 3, ev(b) - h * dv(b) / 3, ev(b)]


def segment_spec(seg_id, joint, t0, t1, xpoly, ypoly):
    xs = bezier_from_power(xpoly, t0, t1)
    ys = bezier_from_power(ypoly, t0, t1)
    return {
        "id": seg_id, "joint": joint,
        "t0": json_num(to_frac(t0)), "t1": json_num(to_frac(t1)),
        "control": [[json_num(x), json_num(y)] for x, y in zip(xs, ys)],
    }


def clip_spec(clip_id, start, end, joints, segments, props=None):
    return {
        "clip_id": clip_id,
        "start": json_num(to_frac(start)), "end": json_num(to_frac(end)),
        "joints": [{"name": n, "parent": p} for n, p in joints],
        "segments": segments,
        "props": props or [],
    }


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")
