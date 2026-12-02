"""Source material: clips, segments, joints, props.

A *clip* is one authored fragment.  It carries its own time axis and, for every
joint it animates, a contiguous list of :class:`Segment` objects.  A segment has
a local time domain and a cubic curve for that joint in the clip's local frame.

Joints form a forest.  A joint's *screen* curve is the sum of its own curve and
every ancestor's curve (``screen = local + parent.screen``).

A *prop* is an axis-aligned rectangle that must contain a named joint, in
screen coordinates, for the whole of a required time interval.

A *signature* records a screened/approved screen curve for one joint over a
signed time range, together with the exact source segment ids that produced it
(see ``signing``).
"""

from fractions import Fraction

from . import curve as C
from . import polyexact as P
from .rational import to_frac


class MaterialError(ValueError):
    pass


class Segment:
    """One authored cubic for one joint on its clip's local time axis."""

    __slots__ = ("seg_id", "joint", "clip", "t0", "t1", "curve")

    def __init__(self, seg_id, joint, clip, t0, t1, curve):
        self.seg_id = seg_id
        self.joint = joint
        self.clip = clip
        self.t0 = Fraction(t0)
        self.t1 = Fraction(t1)
        self.curve = curve  # Curve2D with a single piece on [t0, t1]

    def __repr__(self):
        return f"Segment({self.seg_id!r}, {self.joint}, [{self.t0},{self.t1}])"


class Joint:
    __slots__ = ("name", "parent")

    def __init__(self, name, parent):
        self.name = name
        self.parent = parent

    def __repr__(self):
        return f"Joint({self.name!r}, parent={self.parent!r})"


class Prop:
    """An axis-aligned rectangle that a joint must stay inside."""

    __slots__ = ("prop_id", "joint", "xmin", "xmax", "ymin", "ymax", "t0", "t1")

    def __init__(self, prop_id, joint, xmin, xmax, ymin, ymax, t0, t1):
        self.prop_id = prop_id
        self.joint = joint
        self.xmin, self.xmax = Fraction(xmin), Fraction(xmax)
        self.ymin, self.ymax = Fraction(ymin), Fraction(ymax)
        self.t0, self.t1 = Fraction(t0), Fraction(t1)
        if self.xmin > self.xmax or self.ymin > self.ymax or self.t0 > self.t1:
            raise MaterialError(f"prop {prop_id!r} has an empty box or range")

    def __repr__(self):
        return f"Prop({self.prop_id!r}, {self.joint}, [{self.t0},{self.t1}])"


class Clip:
    """One authored fragment with its own time axis."""

    def __init__(self, clip_id, start, end, segments, joints, props=()):
        self.clip_id = clip_id
        self.start = Fraction(start)
        self.end = Fraction(end)
        if self.end <= self.start:
            raise MaterialError(f"clip {clip_id!r} has an empty axis")
        self.joints = joints          # dict name -> Joint
        self.props = list(props)
        self.segments = list(segments)  # Segment objects (a segment may also
        # have been replaced; that is recorded in the shot, not here)
        self._validate()

    def _validate(self):
        by_joint = {}
        for s in self.segments:
            if s.joint not in self.joints:
                raise MaterialError(
                    f"segment {s.seg_id!r} refers to unknown joint {s.joint!r}")
            if s.t1 <= s.t0:
                raise MaterialError(f"segment {s.seg_id!r} has an empty domain")
            if s.t0 < self.start or s.t1 > self.end:
                raise MaterialError(
                    f"segment {s.seg_id!r} is outside the clip axis")
            by_joint.setdefault(s.joint, []).append(s)
        for joint, segs in by_joint.items():
            segs.sort(key=lambda s: s.t0)
            for a, b in zip(segs, segs[1:]):
                if a.t1 > b.t0:
                    raise MaterialError(
                        f"segments of {joint!r} overlap at {b.t0}")
                if a.t1 < b.t0:
                    raise MaterialError(
                        f"gap in {joint!r} between {a.t1} and {b.t0}")
        self.by_joint = by_joint

    # ------------------------------------------------------------ helpers
    def segments_of(self, joint):
        return list(self.by_joint.get(joint, ()))

    def segment_at(self, joint, t):
        t = Fraction(t)
        for s in self.by_joint.get(joint, ()):
            if s.t0 <= t < s.t1:
                return s
        segs = self.by_joint.get(joint, ())
        if segs and t == segs[-1].t1:
            return segs[-1]
        raise MaterialError(f"clip {self.clip_id!r}: no {joint!r} segment at {t}")

    def joints_in_order(self):
        """Deterministic depth-first order (depth, then name)."""
        def depth(j):
            d, cur = 0, self.joints[j].parent
            while cur is not None:
                d += 1
                cur = self.joints[cur].parent
            return d
        return sorted(self.joints, key=lambda j: (depth(j), j))

    def ancestors(self, joint):
        """[joint, parent, grandparent, ...] root last."""
        if joint not in self.joints:
            raise MaterialError(f"unknown joint {joint!r}")
        chain = []
        cur = joint
        while cur is not None:
            chain.append(cur)
            cur = self.joints[cur].parent
        return chain


def _bezier_piece(joint_seg, clip):
    t0 = to_frac(joint_seg["t0"], "segment.t0")
    t1 = to_frac(joint_seg["t1"], "segment.t1")
    ctrl = []
    for pt in joint_seg["control"]:
        if len(pt) != 2:
            raise MaterialError("control points must be [x, y]")
        ctrl.append((to_frac(pt[0], "control.x"), to_frac(pt[1], "control.y")))
    return C.Piece(t0, t1,
                   C._poly_from_bezier(*[p[0] for p in ctrl], t0, t1),
                   C._poly_from_bezier(*[p[1] for p in ctrl], t0, t1))


def load_clip(spec):
    """Build a :class:`Clip` from JSON-shaped data."""
    cid = spec["clip_id"]
    start = to_frac(spec["start"], "clip.start")
    end = to_frac(spec["end"], "clip.end")
    joints = {}
    for j in spec["joints"]:
        name = j["name"]
        if name in joints:
            raise MaterialError(f"clip {cid!r}: duplicate joint {name!r}")
        joints[name] = Joint(name, j.get("parent"))
    for j in joints.values():
        if j.parent is not None and j.parent not in joints:
            raise MaterialError(
                f"clip {cid!r}: joint {j.name!r} has unknown parent {j.parent!r}")
    # reject cycles
    for name in joints:
        seen, cur = set(), name
        while cur is not None:
            if cur in seen:
                raise MaterialError(f"clip {cid!r}: joint hierarchy has a cycle")
            seen.add(cur)
            cur = joints[cur].parent

    segments = []
    seen_ids = set()
    for s in spec.get("segments", []):
        sid = s["id"]
        if sid in seen_ids:
            raise MaterialError(f"clip {cid!r}: duplicate segment id {sid!r}")
        seen_ids.add(sid)
        piece = _bezier_piece(s, spec)
        segments.append(Segment(sid, s["joint"], cid, piece.t0, piece.t1,
                                C.Curve2D([piece])))

    props = []
    for p in spec.get("props", []):
        props.append(Prop(p["id"], p["joint"],
                          to_frac(p["xmin"], "prop.xmin"),
                          to_frac(p["xmax"], "prop.xmax"),
                          to_frac(p["ymin"], "prop.ymin"),
                          to_frac(p["ymax"], "prop.ymax"),
                          to_frac(p["t0"], "prop.t0"),
                          to_frac(p["t1"], "prop.t1")))
    return Clip(cid, start, end, segments, joints, props)


def load_clips(specs):
    clips = {}
    for spec in specs:
        c = load_clip(spec)
        if c.clip_id in clips:
            raise MaterialError(f"duplicate clip id {c.clip_id!r}")
        clips[c.clip_id] = c
    return clips


def bezier_piece_from_spec(spec):
    """A single cubic piece from ``{t0, t1, control: [[x,y],...]}``."""
    if len(spec["control"]) != 4:
        raise MaterialError("a cubic piece needs 4 control points")
    return _bezier_piece(spec, None)


def load_replacement(spec):
    """Convenience: a single replacement from its JSON spec."""
    from .candidates import load_replacement as _lr
    return _lr(spec)
