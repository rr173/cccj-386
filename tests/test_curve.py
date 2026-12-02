"""Curves: Bézier conversion, retiming, composition, equality."""

import unittest
from fractions import Fraction as F

from anim import curve as C
from anim import polyexact as P


def line_piece(t0, t1, x0, x1, y0, y1):
    """A cubic whose control points lie on a straight line."""
    ctrl = [(x0 + (x1 - x0) * F(k, 3), y0 + (y1 - y0) * F(k, 3))
            for k in range(4)]
    return C.curve_from_pieces([[t0, t1, [[c[0], c[1]] for c in ctrl]]])


class Bezier(unittest.TestCase):
    def test_cubic_endpoints(self):
        cur = C.curve_from_pieces([[0, 1, [[0, 0], [1, 0], [1, 1], [0, 1]]]])
        self.assertEqual(cur.evaluate(F(0)), (F(0), F(0)))
        self.assertEqual(cur.evaluate(F(1)), (F(0), F(1)))

    def test_linear_when_control_points_are_evenly_spaced(self):
        cur = line_piece(0, 2, 0, 2, 0, 4)
        for t in (F(0), F(1, 2), F(1), F(3, 2), F(2)):
            self.assertEqual(cur.evaluate(t), (t, 2 * t))
            self.assertEqual(cur.velocity(t), (F(1), F(2)))

    def test_constant_velocity_independent_of_axis_scale(self):
        cur = line_piece(0, 10, 0, 5, 0, -5)
        self.assertEqual(cur.velocity(F(7)), (F(1, 2), F(-1, 2)))


class Retiming(unittest.TestCase):
    def test_piece_affine_substitution(self):
        # p(t) = t on [0, 4]; retimed as p(2t + 1) over the image [1, 9]
        piece = C.Piece(F(0), F(4), (F(0), F(1)), (F(0), F(1)))
        got = piece.retimed(F(2), F(1))
        self.assertEqual((got.t0, got.t1), (F(1), F(9)))
        # local u = 2x + 1, so value at shot x is 2x + 1
        for x in (F(0), F(1, 2), F(2), F(4)):
            self.assertEqual(got.evaluate(x), (2 * x + 1, 2 * x + 1))

    def test_negative_scale_reverses(self):
        piece = C.Piece(F(0), F(2), (F(0), F(1)), (F(0),))
        got = piece.retimed(F(-1), F(2))
        # local u = 2 - t; image of [0,2] is [2,0], emitted as [0,2]
        self.assertEqual((got.t0, got.t1), (F(0), F(2)))
        self.assertEqual(got.evaluate(F(1)), (F(1), F(0)))
        self.assertEqual(got.evaluate(F(0)), (F(2), F(0)))

    def test_sum_of_translations(self):
        a = line_piece(0, 2, 0, 2, 0, 0)
        b = line_piece(0, 2, 1, 1, 0, 4)
        s = a.add(b)
        self.assertEqual(s.evaluate(F(1)), (F(2), F(2)))
        self.assertEqual(s.evaluate(F(0)), (F(1), F(0)))
        # p(u) = u^2 written directly in power form, retimed by u = 2t
        piece = C.Piece(0, 1, (F(0), F(0), F(1)), (F(0),))
        got = piece.retimed(F(2), F(0))
        # shot t maps to local 2t, so the image of the domain is [0, 2]
        self.assertEqual((got.t0, got.t1), (F(0), F(2)))
        for t in (F(0), F(1, 2), F(1), F(2)):
            self.assertEqual(got.evaluate(t), (4 * t * t, F(0)))

    def test_same_as_ignores_cut_structure(self):
        a = line_piece(0, 2, 0, 2, 0, 2)
        first = line_piece(0, 1, 0, 1, 0, 1)
        second = line_piece(1, 2, 1, 2, 1, 2)
        b = C.Curve2D(first.pieces + second.pieces)
        self.assertTrue(a.same_as(b))
        self.assertTrue(b.same_as(a))
        self.assertIsNone(a.difference_report(b))

    def test_same_as_detects_coefficient_change(self):
        a = line_piece(0, 2, 0, 2, 0, 2)
        b = C.Piece(0, 2, (F(0), F(2), F(1, 10 ** 12)), (F(1),))
        ca = C.Curve2D([C.Piece(0, 2, a.pieces[0].x, a.pieces[0].y)])
        cb = C.Curve2D([b])
        self.assertFalse(ca.same_as(cb))
        self.assertIsNotNone(ca.difference_report(cb))


class PieceOps(unittest.TestCase):
    def test_piece_from_reparameterises_shape(self):
        src = C.Piece(F(1), F(3), (F(0), F(1)), (F(2),))
        # shape p(u) = u on [1,3]; conformed onto [-1, 1]
        got = C.piece_from(src, F(-1), F(1))
        self.assertEqual(got.t0, F(-1))
        self.assertEqual(got.t1, F(1))
        # midpoint of target corresponds to midpoint of source
        self.assertEqual(got.evaluate(F(0)), src.evaluate(F(2)))

    def test_window_and_refine(self):
        cur = line_piece(0, 4, 0, 4, 0, 4)
        w = cur.window(F(1), F(3))
        self.assertEqual(w.start, F(1))
        self.assertEqual(w.end, F(3))
        self.assertEqual(w.evaluate(F(2)), (F(2), F(2)))


if __name__ == "__main__":
    unittest.main()
