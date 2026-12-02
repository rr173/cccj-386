"""Sign-offs, re-signing, and concurrent review.

What is signed
--------------
A *sign-off* approves one joint's **screen-space** curve over one signed
shot-time interval.  Because ``screen(J) = local(J) + screen(parent(J))``, the
signature must record the source of **every** segment that fed that screen
curve: the joint itself and each ancestor, for the signed period, ordered by
joint depth and then by segment start time.  That is why a change to a parent's
source forces the child to be re-signed even when the child's own local curve
is untouched -- the child's screen curve and its recorded source list both
change.

The signature therefore stores two derived views of the same data:

* ``pieces``: the exact screen polynomial on each sub-interval together with
  the per-joint source map for that sub-interval (used for exact reuse);
* ``segments``: the flat ordered list of
  ``(depth, joint, segment_start, segment_end, source_id)`` over the signed
  period (the human/reviewer-facing record).

Reuse rule
----------
A signature may be reused for a new shot **iff**, over the whole signed
period, the new output's screen curve is piecewise mathematically identical
(exact rational polynomial equality after refining both sides at all
breakpoints) *and* the source-id sequence is identical, piece for piece.  Any
difference -- geometry or lineage -- means re-sign.

Concurrency rule
----------------
A review session is bound to a shot *revision*.  ``confirm`` accepts a
signature only when the session's revision is still the current revision and
the signed curve is still equivalent in the current output.  A signature made
against an older revision is never silently accepted; it is reported as stale
and must be re-confirmed against what is actually there now.  A reviewer can
only confirm what they reviewed: the signature must cover the exact interval
and lineage that was checked.
"""

from fractions import Fraction

from . import polyexact as P
from .curve import CurveError
from .rational import json_num, to_frac


class SignatureError(ValueError):
    pass


class SignOff:
    """An approval of one joint's screen curve over one interval."""

    __slots__ = ("sig_id", "joint", "t0", "t1", "reviewer", "revision",
                 "pieces", "note")

    def __init__(self, sig_id, joint, t0, t1, reviewer, revision, pieces,
                 note=None):
        """``pieces``: [(t0, t1, xpoly, ypoly, {joint: source_id})] ascending,
        contiguous, covering exactly ``[t0, t1]``."""
        self.sig_id = sig_id
        self.joint = joint
        self.t0 = Fraction(t0)
        self.t1 = Fraction(t1)
        if self.t1 <= self.t0:
            raise SignatureError(f"sign-off {sig_id!r} has an empty period")
        self.reviewer = reviewer
        self.revision = revision
        self.pieces = [(Fraction(a), Fraction(b), tuple(x), tuple(y),
                        dict(src)) for (a, b, x, y, src) in pieces]
        self.note = note
        self._validate()

    def _validate(self):
        cur = self.t0
        depth_cache = {}
        for (a, b, x, y, src) in self.pieces:
            if a != cur:
                raise SignatureError(
                    f"sign-off {self.sig_id!r}: pieces are not contiguous at "
                    f"{a}")
            if b <= a:
                raise SignatureError(
                    f"sign-off {self.sig_id!r}: empty piece at {a}")
            if self.joint not in src:
                raise SignatureError(
                    f"sign-off {self.sig_id!r}: piece [{a},{b}] lacks the "
                    f"signed joint {self.joint!r}")
            cur = b
        if cur != self.t1:
            raise SignatureError(
                f"sign-off {self.sig_id!r}: pieces end at {cur}, period ends "
                f"at {self.t1}")

    # ------------------------------------------------------------- views
    def source_sequence(self):
        return [tuple(sorted(src.items())) for (_, _, _, _, src) in self.pieces]

    def segments(self, depths):
        """Flat ordered source list: by joint depth, then segment start."""
        rows = []
        for (a, b, _x, _y, src) in self.pieces:
            for joint, sid in src.items():
                rows.append({"joint": joint,
                             "depth": depths.get(joint, 0),
                             "from": a, "to": b, "source": sid})
        rows.sort(key=lambda r: (r["depth"], r["from"], r["joint"]))
        return rows

    def lineage(self):
        return [(a, b, src) for (a, b, _x, _y, src) in self.pieces]

    def curve_pieces(self):
        return [(a, b, x, y) for (a, b, x, y, _src) in self.pieces]

    def to_json(self, depths=None):
        depths = depths or {}
        return {
            "signature": self.sig_id,
            "joint": self.joint,
            "period": [json_num(self.t0), json_num(self.t1)],
            "reviewer": self.reviewer,
            "revision": self.revision,
            "segments": [
                {"joint": r["joint"], "depth": r["depth"],
                 "from": json_num(r["from"]), "to": json_num(r["to"]),
                 "source": r["source"]}
                for r in self.segments(depths)
            ],
            "pieces": [
                {"from": json_num(a), "to": json_num(b),
                 "x": [json_num(c) for c in x],
                 "y": [json_num(c) for c in y],
                 "sources": dict(sorted(src.items()))}
                for (a, b, x, y, src) in self.pieces
            ],
        }

    def __repr__(self):
        return (f"SignOff({self.sig_id!r}, {self.joint}, "
                f"[{self.t0},{self.t1}], rev={self.revision})")


def load_signoff(spec):
    pieces = []
    for piece in spec["pieces"]:
        pieces.append((to_frac(piece["from"], "piece.from"),
                       to_frac(piece["to"], "piece.to"),
                       [to_frac(c, "curve.x") for c in piece["x"]],
                       [to_frac(c, "curve.y") for c in piece["y"]],
                       dict(piece["sources"])))
    return SignOff(spec["signature"], spec["joint"],
                   to_frac(spec["period"][0], "period.from"),
                   to_frac(spec["period"][1], "period.to"),
                   spec.get("reviewer"), spec.get("revision"), pieces,
                   spec.get("note"))


# ------------------------------------------------------------ comparison


def _refine(pieces, lo, hi):
    """Re-cut a piece list onto the union of its own and [lo, hi] bounds."""
    pts = {lo, hi}
    for (a, b, *_) in pieces:
        if lo < a < hi:
            pts.add(a)
        if lo < b < hi:
            pts.add(b)
    pts = sorted(pts)
    out = []
    for a, b in zip(pts, pts[1:]):
        if b <= a:
            continue
        for piece in pieces:
            pa, pb = piece[0], piece[1]
            if pa <= a and b <= pb:
                out.append((a, b) + tuple(piece[2:]))
                break
        else:
            return None
    return out


def curves_identical(signed_pieces, actual_pieces, lo, hi):
    """Exact piecewise equality of two curve descriptions over [lo, hi]."""
    a = _refine(signed_pieces, Fraction(lo), Fraction(hi))
    b = _refine(actual_pieces, Fraction(lo), Fraction(hi))
    if a is None or b is None:
        return False, {"reason": "curve does not cover the signed period"}
    if len(a) != len(b):
        return False, {"reason": "curves are cut differently"}
    for (a0, a1, ax, ay), (b0, b1, bx, by) in zip(a, b):
        if a0 != b0 or a1 != b1:
            return False, {"reason": "breakpoints differ",
                           "signed": [json_num(a0), json_num(a1)],
                           "actual": [json_num(b0), json_num(b1)]}
        if P.first_difference(ax, bx) or P.first_difference(ay, by):
            return False, {"reason": "screen curve differs",
                           "interval": [json_num(a0), json_num(a1)]}
    return True, None


def lineage_identical(signed_lin, actual_lin, lo, hi):
    a = _refine(signed_lin, Fraction(lo), Fraction(hi))
    b = _refine(actual_lin, Fraction(lo), Fraction(hi))
    if a is None or b is None:
        return False, {"reason": "lineage does not cover the signed period"}
    if len(a) != len(b):
        return False, {"reason": "lineage is cut differently"}
    for (a0, a1, asrc), (b0, b1, bsrc) in zip(a, b):
        if a0 != b0 or a1 != b1:
            return False, {"reason": "lineage breakpoints differ",
                           "signed": [json_num(a0), json_num(a1)],
                           "actual": [json_num(b0), json_num(b1)]}
        if tuple(sorted(asrc.items())) != tuple(sorted(bsrc.items())):
            return False, {"reason": "source segment sequence differs",
                           "interval": [json_num(a0), json_num(a1)],
                           "signed": dict(sorted(asrc.items())),
                           "actual": dict(sorted(bsrc.items()))}
    return True, None


def check_reusable(signoff, output, shot):
    """Can this signature be reused on ``output`` for this shot?

    Returns ``(ok, report)``; ``ok`` requires identical geometry *and*
    identical source sequence over the whole signed period.
    """
    lo, hi = signoff.t0, signoff.t1
    if lo < shot.start or hi > shot.end:
        return False, {"reason": "signed period is outside the new shot",
                       "shot": [json_num(shot.start), json_num(shot.end)]}
    if signoff.joint not in output.joints:
        return False, {"reason": "joint is absent from the new output"}
    try:
        actual_curve = output.window(signoff.joint, lo, hi)
    except CurveError:
        return False, {"reason": "new output does not cover the signed period"}
    actual_curve_pieces = [(p.t0, p.t1, p.x, p.y)
                           for p in actual_curve.pieces]
    ok_c, rep_c = curves_identical(signoff.curve_pieces(),
                                   actual_curve_pieces, lo, hi)
    actual_lin = [(a, b, src) for (a, b, src)
                  in _lineage_rows(output, signoff.joint, lo, hi)]
    ok_l, rep_l = lineage_identical(signoff.lineage(), actual_lin, lo, hi)
    if ok_c and ok_l:
        return True, {"reusable": True}
    report = {"reusable": False, "re_sign_required": True}
    if not ok_c:
        report["curve"] = rep_c
    if not ok_l:
        report["lineage"] = rep_l
    return False, report


def _lineage_rows(output, joint, lo, hi):
    out = []
    for op in output.pieces_on(joint, lo, hi):
        out.append((op.piece.t0, op.piece.t1, op.sources))
    return out


def sign_off_from_output(output, joint, lo, hi, sig_id, reviewer, revision,
                         note=None):
    """Capture the current output as a sign-off over ``[lo, hi]``."""
    lo, hi = Fraction(lo), Fraction(hi)
    pieces = output.pieces_on(joint, lo, hi)
    if not pieces:
        raise SignatureError("no output for that joint/period")
    return SignOff(sig_id, joint, lo, hi, reviewer, revision,
                   [(p.piece.t0, p.piece.t1, p.piece.x, p.piece.y, p.sources)
                    for p in pieces], note)


# ------------------------------------------------------------ concurrency


class ReviewSession:
    """A reviewer's view of one shot revision."""

    def __init__(self, reviewer, revision, output, shot):
        self.reviewer = reviewer
        self.revision = revision
        self.output = output
        self.shot = shot
        self.confirmed = []

    def confirm(self, signoff, current_revision, output=None, shot=None):
        """Confirm a signature against the *current* shot.

        Refuses when the session is stale, when the signature was made against
        a different revision, or when the signed curve is no longer equivalent
        in the current output.  Only what the reviewer actually reviewed (the
        exact signed period and lineage) can be confirmed.
        """
        if self.revision != current_revision:
            return False, {"reason": "review session is stale",
                           "session_revision": self.revision,
                           "current_revision": current_revision}
        if signoff.revision is not None and \
                signoff.revision != current_revision:
            return False, {"reason": "signature was made against another "
                                     "revision",
                           "signed_revision": signoff.revision,
                           "current_revision": current_revision}
        target = output or self.output
        target_shot = shot or self.shot
        ok, report = check_reusable(signoff, target, target_shot)
        if not ok:
            return False, report
        if signoff.reviewer not in (None, self.reviewer):
            return False, {"reason": "a reviewer may only confirm their own "
                                     "signature",
                           "signed_by": signoff.reviewer,
                           "confirming": self.reviewer}
        self.confirmed.append(signoff)
        return True, {"confirmed": True, "signature": signoff.sig_id}


def reuse_report(signoffs, output, shot, depths=None):
    """Batch reuse decision for a set of signatures on a new shot."""
    rows = []
    for so in signoffs:
        ok, rep = check_reusable(so, output, shot)
        rows.append({"signature": so.sig_id, "joint": so.joint,
                     "period": [json_num(so.t0), json_num(so.t1)],
                     "reusable": ok, "report": _jsonable(rep)})
    return rows


def _jsonable(v):
    if isinstance(v, Fraction):
        return json_num(v)
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v
