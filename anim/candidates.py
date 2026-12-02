"""Candidates, replacements and exact screen-space composition.

Screen space
------------
``screen(J) = local(J) + screen(parent(J))``, so the screen curve of a joint is
the sum of the local curves of the joint and every ancestor, all evaluated
under the same retiming.  Because each local curve is a cubic and the retiming
is affine, the composed screen curve is again piecewise cubic and can be
compared exactly.

Lineage
-------
Every composed piece carries, for each joint in the ancestor chain, the id of
the authored segment (or the replacement id) that produced it.  Sign-offs are
keyed on both the exact curve and this lineage, so the two are produced
together and can never drift apart.

Retiming
--------
A placement uses one affine retiming, ``local(t) = anchor + (t - junction)/lam``.
A candidate supplies the anchor and the set of allowed ``lam`` for each side;
the solver chooses one.  ``lam > 0``.
"""

from fractions import Fraction

from . import curve as C
from . import polyexact as P
from .material import MaterialError, bezier_piece_from_spec
from .placed import Retime
from .rational import to_frac


class Replacement:
    """An alternative cubic that may stand in for a joint's segment.

    ``target`` optionally names the exact segment id being replaced; when it
    is absent the replacement stands in for every segment of that joint.  The
    replacement's *shape* is conformed onto the replaced segment's domain, so
    a replacement may be authored on any time axis.
    """

    __slots__ = ("rep_id", "joint", "target", "t0", "t1", "piece")

    def __init__(self, rep_id, joint, t0, t1, piece, target=None):
        self.rep_id = rep_id
        self.joint = joint
        self.target = target
        self.t0 = Fraction(t0)
        self.t1 = Fraction(t1)
        self.piece = piece

    def applies_to(self, segment):
        return self.target is None or self.target == segment.seg_id

    def conform(self, target_piece):
        """Same shape, re-parameterised onto the target segment's domain."""
        return C.piece_from(self.piece, target_piece.t0, target_piece.t1)

    def __repr__(self):
        return f"Replacement({self.rep_id!r}, {self.joint})"


def load_replacement(spec):
    piece = bezier_piece_from_spec(spec)
    return Replacement(spec["id"], spec["joint"], piece.t0, piece.t1, piece,
                       spec.get("target"))


class Candidate:
    """One offered junction between an outgoing and an incoming clip."""

    __slots__ = ("number", "out_clip", "in_clip", "o0", "o1", "junction",
                 "out_anchor", "in_anchor", "out_lams", "in_lams",
                 "replacements")

    def __init__(self, number, out_clip, in_clip, o0, o1, junction,
                 out_anchor, in_anchor, out_lams, in_lams, replacements):
        self.number = number
        self.out_clip = out_clip
        self.in_clip = in_clip
        self.o0 = Fraction(o0)
        self.o1 = Fraction(o1)
        self.junction = Fraction(junction)
        if not (self.o0 <= self.junction <= self.o1):
            raise MaterialError(f"candidate {number}: junction outside overlap")
        self.out_anchor = Fraction(out_anchor)
        self.in_anchor = Fraction(in_anchor)
        self.out_lams = [Fraction(x) for x in out_lams]
        self.in_lams = [Fraction(x) for x in in_lams]
        if not self.out_lams or not self.in_lams:
            raise MaterialError(f"candidate {number}: empty retiming set")
        for lam in self.out_lams + self.in_lams:
            if lam <= 0:
                raise MaterialError(
                    f"candidate {number}: retiming stretch must be positive")
        self.replacements = replacements

    def clip(self, side):
        return self.out_clip if side == "out" else self.in_clip

    def anchor(self, side):
        return self.out_anchor if side == "out" else self.in_anchor

    def lams(self, side):
        return self.out_lams if side == "out" else self.in_lams

    def retime(self, side, lam):
        return Retime(self.anchor(side), lam, self.junction)

    def rep_options(self, side, joint):
        """[None] + the replacements offered for this joint/side."""
        opts = [None]
        for rep in self.replacements.get(joint, ()):
            if rep.target is not None:
                clip = self.clip(side)
                if not any(rep.applies_to(s) for s in clip.segments_of(joint)):
                    continue
            opts.append(rep)
        return opts

    def __repr__(self):
        return (f"Candidate({self.number}: {self.out_clip.clip_id}"
                f"->{self.in_clip.clip_id})")


def load_candidate(spec, clips, replacements):
    number = spec["candidate"]
    try:
        out_clip = clips[spec["out"]["clip"]]
        in_clip = clips[spec["in"]["clip"]]
    except KeyError as exc:
        raise MaterialError(
            f"candidate {number}: unknown clip {exc.args[0]!r}") from None
    reps = {}
    for joint, ids in (spec.get("replacements") or {}).items():
        reps[joint] = []
        for rid in ids:
            if rid not in replacements:
                raise MaterialError(
                    f"candidate {number}: unknown replacement {rid!r}")
            rep = replacements[rid]
            if rep.joint != joint:
                raise MaterialError(
                    f"candidate {number}: replacement {rid!r} belongs to "
                    f"{rep.joint!r}, not {joint!r}")
            reps[joint].append(rep)
    return Candidate(
        number, out_clip, in_clip,
        to_frac(spec["overlap"][0], "overlap"),
        to_frac(spec["overlap"][1], "overlap"),
        to_frac(spec["junction"], "junction"),
        to_frac(spec["out"]["anchor"], "out.anchor"),
        to_frac(spec["in"]["anchor"], "in.anchor"),
        [to_frac(x, "out.lams") for x in spec["out"]["lams"]],
        [to_frac(x, "in.lams") for x in spec["in"]["lams"]],
        reps)


def load_candidates(specs, clips, replacements):
    out = {}
    for spec in specs:
        cand = load_candidate(spec, clips, replacements)
        if cand.number in out:
            raise MaterialError(f"duplicate candidate {cand.number}")
        out[cand.number] = cand
    return out


# --------------------------------------------------------------- hierarchy


def hierarchy_difference(a, b):
    """None when two clips name the same joints with the same parents."""
    if set(a.joints) != set(b.joints):
        return {"only_in_outgoing": sorted(set(a.joints) - set(b.joints)),
                "only_in_incoming": sorted(set(b.joints) - set(a.joints))}
    for name in sorted(a.joints):
        if a.joints[name].parent != b.joints[name].parent:
            return {"joint": name,
                    "parent_out": a.joints[name].parent,
                    "parent_in": b.joints[name].parent}
    return None


# ------------------------------------------------------- composed pieces


class ScreenPiece:
    """A shot-time screen-space piece plus per-joint source lineage."""

    __slots__ = ("piece", "sources")

    def __init__(self, piece, sources):
        self.piece = piece
        self.sources = sources  # dict joint -> segment id or replacement id

    def __repr__(self):
        return f"ScreenPiece([{self.piece.t0},{self.piece.t1}], {self.sources})"


def compose_piece(piece, retime):
    """Place a local-time piece ``p(u)`` into shot time.

    ``u = offset + stretch * t``, so ``p(offset + stretch*t)`` is the shot-time
    polynomial and the piece's shot domain is the exact image of its local
    domain.  Both are computed exactly (an affine substitution of a cubic).
    """
    t0 = retime.to_shot(piece.t0)
    t1 = retime.to_shot(piece.t1)
    if t1 < t0:
        t0, t1 = t1, t0
    return C.Piece(t0, t1,
                   C._subst_affine(piece.x, retime.stretch, retime.offset),
                   C._subst_affine(piece.y, retime.stretch, retime.offset))


def _local_sources(clip, joint, reps):
    """``[(piece on its own local domain, source id)]`` for one joint.

    ``reps`` maps joint -> :class:`Replacement` (or a bare replacement id, for
    callers that hold only ids; the id is resolved through the clip's world).
    """
    out = []
    rep = reps.get(joint)
    if isinstance(rep, str):
        raise MaterialError(
            f"replacement {rep!r} was given by id where a decoded replacement "
            "object is required")
    for seg in sorted(clip.segments_of(joint), key=lambda s: s.t0):
        piece = seg.curve.pieces[0]
        if rep is not None and rep.applies_to(seg):
            use = rep.conform(piece)
            source = rep.rep_id
        else:
            use = piece
            source = seg.seg_id
        out.append((use, source))
    return out


def _check_window(clip, joint, retime, lo, hi):
    a, b = retime.to_local(lo), retime.to_local(hi)
    la, lb = min(a, b), max(a, b)
    if la < clip.start or lb > clip.end:
        raise MaterialError(
            f"retiming of {clip.clip_id!r} leaves its axis: local "
            f"[{la},{lb}] vs [{clip.start},{clip.end}]")
    return la, lb


def screen_pieces(clip, joint, retime, reps, lo, hi):
    """Composed screen pieces of ``joint`` on shot ``[lo, hi]``.

    ``reps`` maps joint -> Replacement (or absent).  Returns
    ``(screen_pieces, gaps)``; a gap is a local interval where some joint of
    the ancestor chain has no segment.
    """
    lo, hi = Fraction(lo), Fraction(hi)
    if hi < lo:
        raise MaterialError("empty shot window")
    la, lb = _check_window(clip, joint, retime, lo, hi)
    chain = list(reversed(clip.ancestors(joint)))  # root first
    per_joint = []
    gaps = []
    for name in chain:
        rows = []
        cursor = la
        for piece, source in _local_sources(clip, name, reps):
            a, b = max(piece.t0, la), min(piece.t1, lb)
            if b <= a:
                continue
            if a > cursor:
                gaps.append((name, cursor, a))
            sub = C.Piece(a, b, piece.x, piece.y)
            shot = compose_piece(sub, retime)
            rows.append((shot.t0, shot.t1, shot, source))
            cursor = b
        if cursor < lb:
            gaps.append((name, cursor, lb))
        per_joint.append((name, rows))
    if any(not rows for _, rows in per_joint):
        return [], gaps
    cuts = sorted({r[0] for _, rows in per_joint for r in rows}
                  | {r[1] for _, rows in per_joint for r in rows})
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        x = P.ZERO
        y = P.ZERO
        sources = {}
        ok = True
        for name, rows in per_joint:
            row = None
            for r in rows:
                if r[0] <= a and b <= r[1]:
                    row = r
                    break
            if row is None:
                ok = False
                break
            x = P.add(x, row[2].x)
            y = P.add(y, row[2].y)
            sources[name] = row[3]
        if not ok:
            gaps.append(("internal", a, b))
            continue
        out.append(ScreenPiece(C.Piece(a, b, x, y), sources))
    return out, gaps


def screen_curve(clip, joint, retime, reps, lo, hi):
    pieces, gaps = screen_pieces(clip, joint, retime, reps, lo, hi)
    if not pieces:
        return None, gaps
    if gaps:
        return None, gaps
    return C.Curve2D([sp.piece for sp in pieces]), []


def screen_point(clip, joint, retime, reps, t):
    """(position, velocity) of a joint's screen curve at shot time ``t``.

    Raises MaterialError when some ancestor has no segment at that time.
    """
    t = Fraction(t)
    u = retime.to_local(t)
    pos_x = pos_y = Fraction(0)
    vel_x = vel_y = Fraction(0)
    scale = retime.stretch  # d/dt = stretch * d/du
    for name in clip.ancestors(joint):
        seg = None
        for s in clip.segments_of(name):
            if s.t0 <= u < s.t1 or (u == s.t1 and s is clip.segments_of(name)[-1]):
                seg = s
                break
        if seg is None:
            raise MaterialError(
                f"{clip.clip_id!r}: no {name!r} segment at local {u}")
        piece = seg.curve.pieces[0]
        rep = reps.get(name)
        if rep is not None and rep.applies_to(seg):
            piece = rep.conform(piece)
        pos_x += P.evaluate(piece.x, u)
        pos_y += P.evaluate(piece.y, u)
        vel_x += scale * P.evaluate(P.deriv(piece.x), u)
        vel_y += scale * P.evaluate(P.deriv(piece.y), u)
    return (pos_x, pos_y), (vel_x, vel_y)
