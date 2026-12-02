"""Exact polynomial and root machinery."""

import unittest
from fractions import Fraction as F

from helpers import sampled_min_max, sample_values

from anim import polyexact as P


class NormAndArithmetic(unittest.TestCase):
    def test_norm_strips_trailing_zeros(self):
        self.assertEqual(P.norm((F(1), F(0), F(0))), (F(1),))
        self.assertEqual(P.norm((F(0), F(0))), ())
        self.assertEqual(P.norm((0, 0, 0)), ())

    def test_mul_and_add(self):
        a = (F(1), F(2))       # 1 + 2t
        b = (F(3), F(-1))      # 3 - t
        self.assertEqual(P.mul(a, b), P.norm((F(3), F(5), F(-2))))
        self.assertEqual(P.add(a, b), (F(4), F(1)))

    def test_deriv(self):
        self.assertEqual(P.deriv((F(5), F(2), F(3))), (F(2), F(6)))

    def test_evaluate_exact(self):
        p = (F(1, 3), F(-2, 7), F(5, 11))
        t = F(7, 13)
        self.assertEqual(P.evaluate(p, t),
                         F(1, 3) + F(-2, 7) * t + F(5, 11) * t * t)

    def test_first_difference(self):
        self.assertIsNone(P.first_difference((F(1), F(2)), (F(1), F(2), F(0))))
        d = P.first_difference((F(1), F(2)), (F(1), F(3)))
        self.assertEqual(d["term"], 1)


class Roots(unittest.TestCase):
    def test_linear(self):
        rs = P.roots_of((F(-2), F(3)))
        self.assertEqual(len(rs), 1)
        self.assertEqual(rs[0].exact, F(2, 3))

    def test_rational_quadratic(self):
        # 2t^2 - 3t + 1 = (2t-1)(t-1)
        rs = P.roots_of((F(1), F(-3), F(2)))
        self.assertEqual([r.exact for r in rs], [F(1, 2), F(1)])

    def test_double_root(self):
        rs = P.roots_of((F(1), F(-2), F(1)))
        self.assertEqual(len(rs), 1)
        self.assertEqual(rs[0].exact, F(1))

    def test_no_real_roots(self):
        self.assertEqual(P.roots_of((F(1), F(0), F(1))), [])

    def test_irrational_roots_are_exact_surds(self):
        rs = P.roots_of((F(-2), F(0), F(1)))     # t^2 - 2
        self.assertEqual(len(rs), 2)
        self.assertTrue(all(not r.rational for r in rs))
        # t = +-sqrt(2): exact sign tests must place the roots in order
        self.assertEqual(P.compare_to(rs[0], F(-2)), 1)
        self.assertEqual(P.compare_to(rs[0], F(0)), -1)
        self.assertEqual(P.compare_to(rs[1], F(1)), 1)
        self.assertEqual(P.compare_to(rs[1], F(2)), -1)

    def test_surd_sign_is_exact(self):
        # t^2 - 2 root sqrt2; is it > 1.4142135623730951 (a rational)?
        r = P.roots_of((F(-2), F(0), F(1)))[1]
        approx = F(14142135623730951, 10 ** 16)
        # sqrt2 = 1.41421356237309504880..., so the root is *below* the approx
        self.assertEqual(P.compare_to(r, approx), -1)

    def test_open_interval_excludes_endpoints(self):
        rs = P.roots_of((F(0), F(-1), F(1)))     # t^2 - t, roots 0 and 1
        self.assertEqual(P.interval_of_roots(rs and (F(0), F(-1), F(1)),
                                             F(0), F(1)), [])

    def test_degree_above_two_is_refused(self):
        with self.assertRaises(ValueError):
            P.roots_of((F(1), F(2), F(3), F(4)))


class SingleIntervalSigns(unittest.TestCase):
    def test_nonnegative_on_closed_interval(self):
        self.assertTrue(P.nonnegative_on((F(1),), F(-3), F(5)))
        self.assertFalse(P.nonnegative_on((F(-1),), F(-3), F(5)))
        # x^2 >= 0 everywhere
        self.assertTrue(P.nonnegative_on((F(0), F(0), F(1)), F(-5), F(5)))
        # x^2 - 1 changes sign inside [-2, 2]
        self.assertFalse(P.nonnegative_on((F(-1), F(0), F(1)), F(-2), F(2)))
        # ... but not inside [2, 3]
        self.assertTrue(P.nonnegative_on((F(-1), F(0), F(1)), F(2), F(3)))

    def test_touching_zero_counts_as_satisfied(self):
        # (t-1)^2 >= 0 on [0,2] even though it touches 0 at t=1
        self.assertTrue(P.nonnegative_on((F(1), F(-2), F(1)), F(0), F(2)))

    def test_minimum_at_irrational_point(self):
        # t^3 - 3t on [-2, 0]: min is -2 at t = -1 (rational)
        self.assertFalse(P.nonnegative_on((F(0), F(-3), F(0), F(1)),
                                          F(-2), F(0)))
        # t^3 - 3t + 4 on [-2, 2]: min at t = 1 is 2 > 0
        self.assertTrue(P.nonnegative_on((F(4), F(-3), F(0), F(1)),
                                         F(-2), F(2)))
        # t^3 - 2t on [-2, 2] dips below zero; critical points are irrational
        self.assertFalse(P.nonnegative_on((F(0), F(-2), F(0), F(1)),
                                          F(-2), F(2)))

    def test_nonnegative_agrees_with_dense_sampling(self):
        cases = [
            ((F(0), F(-2), F(0), F(1)), F(-2), F(2)),
            ((F(4), F(-3), F(0), F(1)), F(-2), F(2)),
            ((F(-1), F(0), F(1)), F(-2), F(2)),
            ((F(2, 3), F(-5, 7), F(3, 11), F(-1, 5)), F(-1), F(3)),
        ]
        for poly, a, b in cases:
            exact = P.nonnegative_on(poly, a, b)
            lo, _hi = sampled_min_max(poly, a, b, 4001)
            if lo < 0:
                self.assertFalse(exact, (poly, a, b, lo))
            # a strictly positive sample minimum plus exact True is consistent

    def test_nonnegative_detects_tiny_dip(self):
        # (t - 1/2)^2 - 1e-6 dips below zero only in a tiny window
        q = P.add(P.mul((F(-1, 2), F(1)), (F(-1, 2), F(1))), (F(-1, 10 ** 6),))
        self.assertFalse(P.nonnegative_on(q, F(0), F(1)))
        self.assertTrue(P.nonnegative_on(q, F(0), F(499, 1000)))
        self.assertTrue(P.nonnegative_on(q, F(501, 1000), F(1)))


if __name__ == "__main__":
    unittest.main()
