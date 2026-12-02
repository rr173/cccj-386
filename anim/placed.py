"""Placements: which clip drives which interval of the shot timeline.

A *placement* is one stretch of the shot timeline owned by one authored clip.
A clip may be placed more than once (the same material can be reused), so a
placement is identified by an index, not by the clip id.  Along the shot
timeline placements do not have to be contiguous: the gaps between them are
exactly the *overlaps* in which two neighbours meet, and each gap must usually
be covered by a candidate.

A :class:`Retime` maps placement-local time to shot time linearly.
"""

from fractions import Fraction

from .material import MaterialError


class Retime:
    """``local(t) = offset + stretch * t`` on the shot axis.

    ``stretch`` is the retiming's linear scale: ``stretch == 1`` plays the
    material at its authored speed and costs nothing, ``0 < stretch < 1``
    stretches it, ``stretch > 1`` compresses it.  ``offset`` shifts the
    material along the shot axis.  The cost of a retiming is
    ``|stretch - 1|``.

    The two-parameter form is used everywhere so that a candidate's offered
    ``stretch``/``offset``, a placement's spec, and the composed screen curves
    all mean the same thing.
    """

    __slots__ = ("offset", "stretch", "junction")

    def __init__(self, offset, stretch, junction=Fraction(0)):
        self.offset = Fraction(offset)
        self.stretch = Fraction(stretch)
        self.junction = Fraction(junction)
        if self.stretch <= 0:
            raise MaterialError("retiming stretch must be finite and positive")

    # ``anchor`` is kept as the local-time image of the junction, which is the
    # form reports and signatures quote.
    @property
    def anchor(self):
        return self.offset + self.stretch * self.junction

    def to_local(self, t):
        return self.offset + self.stretch * Fraction(t)

    def to_shot(self, u):
        return (Fraction(u) - self.offset) / self.stretch

    def cost(self):
        return abs(self.stretch - 1)

    def to_json(self):
        from .rational import json_num
        return {"offset": json_num(self.offset),
                "stretch": json_num(self.stretch),
                "anchor": json_num(self.anchor),
                "junction": json_num(self.junction)}

    def __repr__(self):
        return f"Retime(offset={self.offset}, stretch={self.stretch})"


class Placement:
    """One clip driving a shot interval under a single retiming."""

    __slots__ = ("index", "clip", "start", "end", "offset", "stretch",
                 "junction")

    def __init__(self, index, clip, start, end, offset, stretch, junction):
        self.index = index
        self.clip = clip
        self.start = Fraction(start)
        self.end = Fraction(end)
        self.offset = Fraction(offset)
        self.stretch = Fraction(stretch)
        self.junction = Fraction(junction)
        if self.end <= self.start:
            raise MaterialError(f"placement {index} is empty")

    @property
    def retime(self):
        return Retime(self.offset, self.stretch, self.junction)

    def local_window(self):
        r = self.retime
        a, b = r.to_local(self.start), r.to_local(self.end)
        return min(a, b), max(a, b)

    def to_json(self):
        from .rational import json_num
        return {"placement": self.index, "clip": self.clip.clip_id,
                "start": json_num(self.start), "end": json_num(self.end),
                "retime": self.retime.to_json()}

    def __repr__(self):
        return (f"Placement({self.index}, {self.clip.clip_id}, "
                f"[{self.start},{self.end}])")
