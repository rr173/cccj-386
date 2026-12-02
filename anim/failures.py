"""Structured failures: what makes a stitch illegal, and where.

Every failure names

* a *category* (the constraint class that was violated),
* a *joint* (or ``None`` for whole-clip problems), and
* a *period* -- an exact closed shot-time interval.

Categories
----------
``position``        screen position is discontinuous at the handover
``velocity``        screen velocity is discontinuous at the handover
``retime_domain``   a chosen retiming leaves the clip's own time axis
``coverage``        a joint has no authored segment over a required interval
``prop``            a joint leaves its prop rectangle (``axis``/``bound``)
``overlap_output``  two adjacent candidates disagree on a shared overlap
``hierarchy``       the two clips of a candidate name different joint trees
``no_junction``     the overlap of two placements has no candidate at all
``replacement``     a replacement cannot stand in for the target segment

Selection order (least preferred first)
---------------------------------------
The solver reports the failure of the single best-scoring illegal plan, and
when a whole *class* of plans fails for the same reason it reports one
representative failure per ``(category, joint, period)`` in timeline order.
"""

from fractions import Fraction

from .rational import json_num


class Failure:
    __slots__ = ("category", "joint", "period", "detail")

    def __init__(self, category, joint, period, detail=None):
        self.category = category
        self.joint = joint
        lo, hi = period
        self.period = (Fraction(lo), Fraction(hi))
        self.detail = detail or {}

    def sort_key(self):
        return (self.period[0], self.period[1], self.joint or "",
                self.category)

    def to_json(self):
        return {
            "category": self.category,
            "joint": self.joint,
            "period": [json_num(self.period[0]), json_num(self.period[1])],
            "detail": _jsonable(self.detail),
        }

    def __repr__(self):
        return (f"Failure({self.category}, joint={self.joint!r}, "
                f"period=[{self.period[0]},{self.period[1]}])")


def _jsonable(v):
    if isinstance(v, Fraction):
        return json_num(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


class PlanError(Exception):
    """Structural problem: the request itself is not well formed."""
