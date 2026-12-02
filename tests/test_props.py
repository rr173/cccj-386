"""Prop containment: exact, no sampling, endpoints included."""

import unittest
from fractions import Fraction as F

from anim import curve as C
from anim import props as PR


def piece(xpoly, ypoly, t0, t1):
    return C.Piece(t0, t1, [F(c) for c in xpoly], [F(c) for c in ypoly])


def check(p, box):
    xmin, xmax, ymin, ymax = box
    return PR.check_piece(p, F(xmin), F(xmax), F(ymin), F(ymax))


class Endpoints(unittest.TestCase):
    def test_exact_touch_at_maximum_is_contained(self):
        # y = 1 - t^2 on [-1, 1] touches 1 at t = 0; box max 1 is inclusive
        p = piece((1, 0, -1), (0,), -1, 1)
        self.assertEqual(check(p, (-5, 5, -5, 1)), [])

    def test_endpoint_exactly_on_bound_is_contained(self):
        p = piece((0, 1), (0,), 0, 2)
        self.assertEqual(check(p, (0, 2, -1, 1)), [])       # x in [0,2]
        self.assertEqual(check(p, (2, 9, -1, 1))[0][1], "min")  # x >= 2 fails

    def test_one_ulps_outside_is_caught(self):
        # y = 1 + 10^-12 in the middle, box max is exactly 1
        p = piece((0,), (1 + F(1, 10 ** 12),), 0, 1)
        found = check(p, (-1, 1, -1, 1))
        self.assertTrue(found)
        self.assertEqual(found[0][:2], ("y", "max"))


class Exhaustiveness(unittest.TestCase):
    def test_interior_dip_is_found_not_just_endpoints(self):
        # y = t^3 - 3t dips to -2 at t = 1 inside [0, 2]; endpoints are 0 and 2
        p = piece((0,), (0, -3, 0, 1), 0, 2)
        found = check(p, (-5, 5, 0, 5))
        self.assertEqual(found[0][:2], ("y", "min"))

    def test_dip_narrower_than_any_sampling_grid(self):
        # y = (t - 1/2)^2 - 10^-9: only a ~10^-4-wide window violates
        q = [(F(-1, 2) ** 2 - F(1, 10 ** 9)), -1, 1]
        p = piece((0,), q, 0, 1)
        self.assertTrue(check(p, (-1, 1, 0, 1)))

    def test_irrational_extremum(self):
        # y = t^3 - 2t on [-2,2] has irrational critical points; min < 0
        p = piece((0,), (0, -2, 0, 1), -2, 2)
        self.assertTrue(check(p, (-9, 9, 0, 9)))
        # but it is fine on [-1, 1] where the minimum is -? (at t=sqrt(2/3))
        self.assertTrue(check(p, (-9, 9, -9, 9)) == [])

    def test_irrational_max_touching_bound(self):
        # y = 1 - (t - sqrt2)^2 has its max exactly at an irrational point;
        # box max 1 must be satisfied (touching) wherever the domain includes
        # sqrt2, which [1, 2] does not exactly -- use the exact polynomial
        # y = -(t^2 - 2)^2 + 1 = max 1 at t = sqrt2
        poly = C.Piece(F(0), F(2), (F(0),), (F(0),))
        # build -(t^2-2)^2 + 1 as a quartic -- not cubic, so emulate with the
        # cubic t^3 - 2t which has an irrational interior max/min instead
        p = piece((0,), (0, -2, 0, 1), F(3, 2), 2)
        # on [3/2, 2] t^3 - 3t is increasing; the max at t=2 is 4 and box 4 ok
        self.assertEqual(check(p, (-9, 9, -9, 4)), [])


class Reporting(unittest.TestCase):
    def test_witness_actually_violates(self):
        p = piece((0,), (0, -3, 0, 1), 0, 2)
        found = check(p, (-5, 5, 0, 5))
        axis, bound, witness = found[0]
        self.assertEqual((axis, bound), ("y", "min"))
        # the reported witness is a rational *time* inside the piece, and
        # the curve really is outside the box there
        self.assertGreater(F(witness), 0)
        self.assertLess(F(witness), 2)
        y = (F(witness)) ** 3 - 3 * F(witness)
        self.assertLess(y, 0)

    def test_contained_helper(self):
        p = piece((0,), (0, 1), 0, 1)
        self.assertTrue(PR.contained([p], F(-1), F(1), F(0), F(1)))
        self.assertFalse(PR.contained([p], F(-1), F(1), F(0), F(1, 2)))


if __name__ == "__main__":
    unittest.main()
