"""Piecewise cubic 2-D curves over rational time.

A curve is a list of pieces covering a contiguous, increasing domain with no
gaps.  Each piece is a pair of cubics in *shot time* (power basis), so that
composition with an affine retiming, summation along a parent chain, and
mathematical equality are all exact rational operations.

Bézier input is accepted because that is how the source material is authored;
the conversion to power basis is exact (it is just a change of basis and an
affine re-parameterisation 1/(t1-t0)).
"""

from fractions import Fraction

from . import polyexact as P


class CurveError(ValueError):
    pass


def _poly_from_bezier(c0, c1, c2, c3, t0, t1):
    """Cubic Bézier on ``[t0, t1]`` -> power-basis cubic in global time."""
    if t1 <= t0:
        raise CurveError("piece must have t1 > t0")
    # Bernstein to power basis in the normalised parameter s in [0, 1].
    # B(s) = c0(1-s)^3 + 3c1(1-s)^2 s + 3c2(1-s)s^2 + c3 s^3
    a0 = Fraction(c0)
    a1 = 3 * (Fraction(c1) - Fraction(c0))
    a2 = 3 * (Fraction(c0) - 2 * Fraction(c1) + Fraction(c2))
    a3 = Fraction(c3) - 3 * Fraction(c2) + 3 * Fraction(c1) - Fraction(c0)
    # s = (t - t0) / h
    h = Fraction(t1) - Fraction(t0)
    s0 = -Fraction(t0) / h
    s1 = 1 / h
    # compose a0 + a1 s + a2 s^2 + a3 s^3 with s = s0 + s1 t
    # coefficients of (s0 + s1 t)^k
    def powcoef(k):
        out = [Fraction(0)] * (k + 1)
        for i in range(k + 1):
            # C(k,i) s0^(k-i) s1^i t^i
            from math import comb
            out[i] = comb(k, i) * (s0 ** (k - i)) * (s1 ** i)
        return out

    acc = [Fraction(0)] * 4
    for k, coeff in enumerate((a0, a1, a2, a3)):
        for i, v in enumerate(powcoef(k)):
            acc[i] += coeff * v
    return P.norm(acc)


class Piece:
    __slots__ = ("t0", "t1", "x", "y")

    def __init__(self, t0, t1, x, y):
        self.t0 = Fraction(t0)
        self.t1 = Fraction(t1)
        if self.t1 <= self.t0:
            raise CurveError(f"piece [{self.t0}, {self.t1}] is not an interval")
        self.x = P.norm(x)
        self.y = P.norm(y)
        if P.degree(self.x) > 3 or P.degree(self.y) > 3:
            raise CurveError("only cubic pieces are supported")

    def evaluate(self, t):
        return P.evaluate(self.x, t), P.evaluate(self.y, t)

    def velocity(self, t):
        return P.evaluate(P.deriv(self.x), t), P.evaluate(P.deriv(self.y), t)

    def retimed(self, scale, offset):
        """Substitute t -> scale*t + offset (a bijection) on the same domain,
        returning a piece covering the image of the domain."""
        if scale == 0:
            raise CurveError("retiming scale must be non-zero")
        x = _subst_affine(self.x, scale, offset)
        y = _subst_affine(self.y, scale, offset)
        u0 = scale * self.t0 + offset
        u1 = scale * self.t1 + offset
        if scale > 0:
            return Piece(u0, u1, x, y)
        return Piece(u1, u0, x, y)

    def __repr__(self):
        return f"Piece([{self.t0},{self.t1}] x={self.x} y={self.y})"


def _subst_affine(p, scale, offset):
    """p(scale*t + offset) exactly."""
    out = [Fraction(0)] * max(1, len(p))
    # build powers of (offset + scale t)
    shifted = [Fraction(1)]
    for i, c in enumerate(p):
        if i > 0:
            shifted = P.mul(shifted, (offset, scale))
        if c:
            out = P.add(out, P.smul(shifted, c))
    return P.norm(out)


class Curve2D:
    """A contiguous piecewise cubic curve."""

    def __init__(self, pieces):
        if not pieces:
            raise CurveError("a curve needs at least one piece")
        pieces = sorted(pieces, key=lambda p: p.t0)
        for a, b in zip(pieces, pieces[1:]):
            if a.t1 != b.t0:
                raise CurveError(
                    f"pieces are not contiguous: {a.t1} != {b.t0}")
        self.pieces = pieces

    # ---------------------------------------------------------- geometry
    @property
    def start(self):
        return self.pieces[0].t0

    @property
    def end(self):
        return self.pieces[-1].t1

    def piece_at(self, t):
        t = Fraction(t)
        for p in self.pieces:
            if p.t0 <= t < p.t1:
                return p
        if t == self.end:
            return self.pieces[-1]
        raise CurveError(f"time {t} outside curve [{self.start}, {self.end}]")

    def evaluate(self, t):
        return self.piece_at(t).evaluate(Fraction(t))

    def velocity(self, t):
        return self.piece_at(t).velocity(Fraction(t))

    def breakpoints(self):
        return [self.pieces[0].t0] + [p.t1 for p in self.pieces]

    def refine(self, points):
        """Split pieces at the given interior times."""
        pts = sorted({Fraction(x) for x in points
                      if self.start < Fraction(x) < self.end})
        out = []
        for p in self.pieces:
            cuts = [x for x in pts if p.t0 < x < p.t1]
            lo = p.t0
            for c in cuts:
                out.append(Piece(lo, c, p.x, p.y))
                lo = c
            out.append(Piece(lo, p.t1, p.x, p.y))
        return Curve2D(out)

    def window(self, lo, hi):
        lo, hi = Fraction(lo), Fraction(hi)
        if lo >= hi:
            raise CurveError("empty window")
        if lo < self.start or hi > self.end:
            raise CurveError(
                f"window [{lo},{hi}] outside curve [{self.start},{self.end}]")
        r = self.refine([lo, hi])
        return Curve2D([p for p in r.pieces if p.t0 >= lo and p.t1 <= hi])

    def add(self, other):
        """Pointwise sum; domains must agree after refinement."""
        pts = set(self.breakpoints()) | set(other.breakpoints())
        if self.start != other.start or self.end != other.end:
            raise CurveError("cannot sum curves with different domains")
        a = self.refine(pts)
        b = other.refine(pts)
        return Curve2D([Piece(pa.t0, pa.t1, P.add(pa.x, pb.x), P.add(pa.y, pb.y))
                        for pa, pb in zip(a.pieces, b.pieces)])

    # ----------------------------------------------------------- equality
    def same_as(self, other):
        """Mathematical equality of the two functions (piecewise)."""
        if self.start != other.start or self.end != other.end:
            return False
        pts = sorted(set(self.breakpoints()) | set(other.breakpoints()))
        a = self.refine(pts)
        b = other.refine(pts)
        for pa, pb in zip(a.pieces, b.pieces):
            if pa.t0 != pb.t0 or pa.t1 != pb.t1:
                return False
            if P.first_difference(pa.x, pb.x) or P.first_difference(pa.y, pb.y):
                return False
        return True

    def difference_report(self, other):
        """First exact difference between two curves, or None if equal."""
        if self.start != other.start or self.end != other.end:
            return {"kind": "domain",
                    "a": [str(self.start), str(self.end)],
                    "b": [str(other.start), str(other.end)]}
        pts = sorted(set(self.breakpoints()) | set(other.breakpoints()))
        a, b = self.refine(pts), other.refine(pts)
        for pa, pb in zip(a.pieces, b.pieces):
            d = P.first_difference(pa.x, pb.x)
            if d:
                return {"kind": "x", "interval": [str(pa.t0), str(pa.t1)], **d}
            d = P.first_difference(pa.y, pb.y)
            if d:
                return {"kind": "y", "interval": [str(pa.t0), str(pa.t1)], **d}
        return None

    def __repr__(self):
        return f"Curve2D({len(self.pieces)} pieces, [{self.start},{self.end}])"


# ------------------------------------------------------------ constructors


def curve_from_pieces(spec_pieces):
    """Build from ``[[t0, t1, ctrl]...]`` where ctrl is 4 [x,y] pairs."""
    out = []
    for t0, t1, ctrl in spec_pieces:
        pts = [(Fraction(p[0]), Fraction(p[1])) for p in ctrl]
        if len(pts) != 4:
            raise CurveError("a cubic piece needs 4 control points")
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        out.append(Piece(t0, t1,
                         _poly_from_bezier(*xs, t0, t1),
                         _poly_from_bezier(*ys, t0, t1)))
    return Curve2D(out)


def constant_curve(lo, hi, value):
    return Curve2D([Piece(lo, hi, (Fraction(value[0]),), (Fraction(value[1]),))])


def piece_from(source_piece, target_t0, target_t1):
    """Map ``source_piece`` (defined on its own domain) linearly onto
    ``[target_t0, target_t1]`` and return a piece defined there.

    Used for replacement segments: the replacement piece's *shape* is reused,
    but it must live on the target piece's time domain.
    """
    h_src = source_piece.t1 - source_piece.t0
    h_dst = Fraction(target_t1) - Fraction(target_t0)
    scale = h_src / h_dst
    offset = source_piece.t0 - scale * Fraction(target_t0)
    x = _subst_affine(source_piece.x, scale, offset)
    y = _subst_affine(source_piece.y, scale, offset)
    return Piece(target_t0, target_t1, x, y)
