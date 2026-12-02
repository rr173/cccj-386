"""Shared test helpers: path setup and exact-math references.

The tests deliberately use an independent, brute-force numeric *reference* to
cross-check decisions (never to make them): a fine rational sampling of a
polynomial, used only to confirm that an exact sign/containment decision is at
least consistent with the sampled values.  Any disagreement is a real bug.
"""

import os
import sys

TESTS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(TESTS)
sys.path.insert(0, ROOT)

from fractions import Fraction  # noqa: E402

from anim import material  # noqa: E402
from anim import polyexact as P  # noqa: E402


def sample_values(poly, a, b, n=257):
    """Sign pattern of ``poly`` at n rational samples of [a, b]."""
    a, b = Fraction(a), Fraction(b)
    out = []
    for i in range(n):
        t = a + (b - a) * Fraction(i, n - 1)
        v = P.evaluate(poly, t)
        out.append((t, (v > 0) - (v < 0)))
    return out


def sampled_min_max(poly, a, b, n=2001):
    a, b = Fraction(a), Fraction(b)
    vals = [P.evaluate(poly, a + (b - a) * Fraction(i, n - 1))
            for i in range(n)]
    return min(vals), max(vals)


def clip_from_powers(clip_id, start, end, powers, joints, props=None):
    """Build a clip from exact power-basis definitions.

    ``powers`` maps joint -> ``{segment_index: (xcoeffs, ycoeffs)}`` where the
    coefficients are ascending and the segment covers that joint's share of
    the axis.  A joint with a single entry covers ``[start, end]``; a joint
    with ``n`` entries splits the axis evenly.  Segment ids are
    ``f"{clip_id}-{joint}-{index}"``.
    """
    from anim.rational import json_num

    axis_len = end - start
    segments = []
    for joint, by_index in powers.items():
        n = len(by_index)
        for idx in sorted(by_index):
            t0 = start + axis_len * Fraction(idx, n)
            t1 = start + axis_len * Fraction(idx + 1, n)
            xs, ys = by_index[idx]
            xs = [Fraction(str(c)) for c in xs]
            ys = [Fraction(str(c)) for c in ys]
            segments.append(_bezier_segment(
                f"{clip_id}-{joint}-{idx}", joint, t0, t1, xs, ys))
    spec = {
        "clip_id": clip_id,
        "start": json_num(Fraction(start)), "end": json_num(Fraction(end)),
        "joints": [{"name": n, "parent": p} for n, p in joints],
        "segments": segments,
        "props": props or [],
    }
    return material.load_clip(spec)


def _bezier_segment(seg_id, joint, t0, t1, xs, ys):
    from anim.rational import json_num

    def ev(poly, t):
        return sum(c * t ** i for i, c in enumerate(poly))

    def dv(poly, t):
        return sum(i * c * t ** (i - 1) for i, c in enumerate(poly) if i)

    h = t1 - t0
    xb = [ev(xs, t0), ev(xs, t0) + h * dv(xs, t0) / 3,
          ev(xs, t1) - h * dv(xs, t1) / 3, ev(xs, t1)]
    yb = [ev(ys, t0), ev(ys, t0) + h * dv(ys, t0) / 3,
          ev(ys, t1) - h * dv(ys, t1) / 3, ev(ys, t1)]
    return {"id": seg_id, "joint": joint,
            "t0": json_num(t0), "t1": json_num(t1),
            "control": [[json_num(x), json_num(y)]
                        for x, y in zip(xb, yb)]}
