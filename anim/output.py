"""Exact output of a solved plan, plus overlap-agreement verification.

The plan fixes a junction chain and the spec of every placement.  Output is
assembled once, and every candidate's own view of the shared placement is
compared on the overlap intersection:

* candidate ``k-1`` (as the *incoming* side) drives ``P_k`` over ``[j_{k-1}, o1]``;
* candidate ``k`` (as the *outgoing* side) drives ``P_k`` over ``[o0, j_k]``.

On the intersection they must be *mathematically identical* for every joint --
the brief's "adjacent stitches may not give the same joint different output
over the same overlap period".  Comparison is exact polynomial equality after
refining both curves at all breakpoints (see ``curve.Curve2D.same_as``).

The assembled output also carries the source lineage of every piece so that
sign-off reuse can be decided without re-deriving geometry.
"""

from fractions import Fraction

from . import candidates as K
from . import curve as C
from . import polyexact as P
from .failures import Failure
from .rational import json_num


class OutputPiece:
    """A shot-time screen piece of the deliverable with source lineage."""
    __slots__ = ("piece", "sources")

    def __init__(self, piece, sources):
        self.piece = piece
        self.sources = sources

    def __repr__(self):
        return f"OutputPiece([{self.piece.t0},{self.piece.t1}], {self.sources})"


class Output:
    def __init__(self, shot):
        self.shot = shot
        self.joints = {}      # joint -> [OutputPiece]
        self.failures = []

    def curve(self, joint):
        pieces = self.joints.get(joint)
        if not pieces:
            return None
        return C.Curve2D([p.piece for p in pieces])

    def window(self, joint, lo, hi):
        c = self.curve(joint)
        if c is None:
            return None
        return c.window(lo, hi)

    def pieces_on(self, joint, lo, hi):
        out = []
        for op in self.joints.get(joint, ()):
            a, b = max(op.piece.t0, Fraction(lo)), min(op.piece.t1, Fraction(hi))
            if b <= a:
                continue
            out.append(OutputPiece(C.Piece(a, b, op.piece.x, op.piece.y),
                                   dict(op.sources)))
        return out

    def value_at(self, joint, t):
        """Exact ``(position, velocity)`` of the output at shot time ``t``.

        Raises ``KeyError`` when no output piece covers ``t`` -- never a
        silent zero, which would make a missing joint look motionless.
        """
        t = Fraction(t)
        for op in self.joints.get(joint, ()):
            if op.piece.t0 <= t <= op.piece.t1:
                return op.piece.evaluate(t), op.piece.velocity(t)
        raise KeyError(t)

    def lineage(self, joint, lo, hi):
        """Per-piece lineage over a window: [(t0, t1, {joint: source})]."""
        return [(op.piece.t0, op.piece.t1, dict(op.sources))
                for op in self.pieces_on(joint, lo, hi)]

    def to_json(self, joints=None):
        req = []
        for joint in (joints or sorted(self.joints)):
            pieces = self.joints.get(joint, [])
            req.append({
                "joint": joint,
                "pieces": [
                    {"from": json_num(p.piece.t0),
                     "to": json_num(p.piece.t1),
                     "x": [json_num(c) for c in p.piece.x],
                     "y": [json_num(c) for c in p.piece.y],
                     "sources": dict(sorted(p.sources.items()))}
                    for p in pieces
                ],
            })
        return {"joints": req}


def assemble(plan, shot):
    """Build the output curves of ``plan`` (assumes the plan is legal)."""
    out = Output(shot)
    joints = None
    for clip, spec, anchor, lo, hi in plan.placements(shot):
        if joints is None:
            joints = clip.joints_in_order()
        # the spec was encoded relative to the junction that defined it
        junction = anchor
        reps = _reps(clip, spec, shot.replacements)
        for joint in joints:
            if joint not in clip.joints:
                out.failures.append(Failure(
                    "hierarchy", joint, (lo, hi),
                    {"missing_in": clip.clip_id}))
                continue
            pieces, gaps = K.screen_pieces(clip, joint, spec.retime(junction),
                                           reps, lo, hi)
            if gaps:
                out.failures.append(Failure(
                    "coverage", joint, (lo, hi),
                    {"clip": clip.clip_id, "gaps": [[str(x) for x in g]
                                                    if isinstance(g, tuple)
                                                    else str(g)
                                                    for g in gaps]}))
                continue
            bucket = out.joints.setdefault(joint, [])
            for sp in pieces:
                bucket.append(OutputPiece(sp.piece, sp.sources))
    for joint, pieces in out.joints.items():
        pieces.sort(key=lambda op: op.piece.t0)
    _merge_duplicates(out)
    return out


def _reps(clip, spec, replacements):
    return {j: replacements[rid] for j, rid in spec.reps.items()
            if j in clip.joints}


def _merge_duplicates(out):
    """Adjacent pieces with identical polynomials are merged."""
    for joint, pieces in out.joints.items():
        merged = []
        for op in pieces:
            if merged:
                prev = merged[-1]
                if (prev.piece.t1 == op.piece.t0
                        and prev.sources == op.sources
                        and P.first_difference(prev.piece.x, op.piece.x) is None
                        and P.first_difference(prev.piece.y, op.piece.y) is None):
                    merged[-1] = OutputPiece(
                        C.Piece(prev.piece.t0, op.piece.t1,
                                prev.piece.x, prev.piece.y), prev.sources)
                    continue
            merged.append(op)
        out.joints[joint] = merged


# -------------------------------------------------------------- verification


def verify_overlaps(plan, shot):
    """Exact overlap-agreement check across adjacent candidates.

    For each neighbouring pair (cand ``p``, cand ``q``) whose shared placement
    is ``p.in_clip``, both candidates are asked for that placement's screen
    curve over their respective overlap extents, and the curves are compared
    exactly on the intersection.
    """
    failures = []
    steps = plan.steps
    for i in range(len(steps) - 1):
        p, q = steps[i], steps[i + 1]
        if p.cand.in_clip.clip_id != q.cand.out_clip.clip_id:
            failures.append(Failure(
                "overlap_output", None, (q.cand.o0, q.cand.o1),
                {"reason": "shared placement names a different clip",
                 "expected": p.cand.in_clip.clip_id,
                 "found": q.cand.out_clip.clip_id}))
            continue
        lo = max(p.cand.o0, q.cand.o0)
        hi = min(p.cand.o1, q.cand.o1)
        if hi <= lo:
            continue
        clip = p.cand.in_clip
        for joint in clip.joints_in_order():
            # candidate p (incoming side) over [lo, hi]
            a = _curve_for(clip, p.in_spec, p.cand.junction, shot, lo, hi, joint)
            # candidate q (outgoing side) over [lo, hi]
            b = _curve_for(clip, q.out_spec, q.cand.junction, shot, lo, hi, joint)
            if a is None or b is None:
                failures.append(Failure(
                    "overlap_output", joint, (lo, hi),
                    {"reason": "one side cannot cover the overlap",
                     "clip": clip.clip_id}))
                continue
            if not a.same_as(b):
                rep = a.difference_report(b) or {}
                failures.append(Failure(
                    "overlap_output", joint, (lo, hi),
                    {"clip": clip.clip_id, "difference": rep}))
    return failures


def _curve_for(clip, spec, junction, shot, lo, hi, joint):
    reps = _reps(clip, spec, shot.replacements)
    pieces, gaps = K.screen_pieces(clip, joint, spec.retime(junction), reps,
                                   lo, hi)
    if gaps or not pieces:
        return None
    return C.Curve2D([sp.piece for sp in pieces])


def verify_continuity(plan, shot, output):
    """Independent end-to-end check of the assembled screen curves.

    Checks, for every joint and every junction, that the assembled output has
    no jump in position or velocity -- read back from the output pieces, not
    from the candidates' own values.
    """
    failures = []
    for step in plan.steps:
        j = step.cand.junction
        for joint in step.cand.out_clip.joints_in_order():
            try:
                left = _value_left(output, joint, j)
                right = _value_right(output, joint, j)
            except KeyError:
                continue
            if left[0] != right[0]:
                failures.append(Failure(
                    "position", joint, (j, j),
                    {"position_left": [json_num(left[0][0]),
                                       json_num(left[0][1])],
                     "position_right": [json_num(right[0][0]),
                                        json_num(right[0][1])],
                     "source": "assembled output"}))
            if left[1] != right[1]:
                failures.append(Failure(
                    "velocity", joint, (j, j),
                    {"velocity_left": [json_num(left[1][0]),
                                       json_num(left[1][1])],
                     "velocity_right": [json_num(right[1][0]),
                                        json_num(right[1][1])],
                     "source": "assembled output"}))
    return failures


def _value_left(output, joint, j):
    for op in reversed(output.joints[joint]):
        if op.piece.t0 <= j <= op.piece.t1:
            return op.piece.evaluate(j), op.piece.velocity(j)
    raise KeyError


def _value_right(output, joint, j):
    for op in output.joints[joint]:
        if op.piece.t0 <= j <= op.piece.t1:
            return op.piece.evaluate(j), op.piece.velocity(j)
    raise KeyError

