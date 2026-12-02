"""Junction semantics: C0/C1 continuity, retiming, and shot-time velocity."""

import unittest
from fractions import Fraction as F

from anim import output as out_mod
from anim import plan as plan_mod

import fixtures as Fx


J = [Fx.joint("root")]
J2 = [Fx.joint("root"), Fx.joint("arm", "root")]


class Continuity(unittest.TestCase):
    def test_exact_position_and_velocity_join(self):
        a = Fx.clip("A", 0, 2, {"root": {0: ([0, 0, "1/2"], [0, 0, "1/4"])}}, J)
        b = Fx.clip("B", 0, 2, {"root": {0: ([0, 0, "1/2"], [0, 0, "1/4"])}}, J)
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": a, "B": b})
        self.assertIsNotNone(p, solver.failures[:5])

    def test_position_offset_is_rejected(self):
        a = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        b = Fx.clip("B", 0, 2, {"root": {0: ([0, "3"], [0])}}, J)
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": a, "B": b})
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("position", cats)

    def test_velocity_mismatch_rejected_even_if_position_matches(self):
        # both pass through the same point at 3/2 but with different slopes
        a = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        b = Fx.clip("B", 0, 2, {"root": {0: (["1/2", "2/3"], [0])}}, J)
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": a, "B": b})
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("velocity", cats)
        self.assertNotIn("position", cats)

    def test_parent_chain_is_used_for_screen_values(self):
        # root differs between clips but cancels in screen space only if the
        # child also differs; continuity must be judged on the sum
        A = Fx.clip("A", 0, 2,
                    {"root": {0: ([0, "1"], [0])},
                     "arm": {0: ([0, "2"], [0])}}, J2)
        B = Fx.clip("B", 0, 2,
                    {"root": {0: ([0, "3"], [0])},
                     "arm": {0: ([0, "0"], [0])}}, J2)
        # screen(root) jumps (t vs 3t); screen(arm) = 3t both sides
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)
        joints = {f.joint for _w, f in solver.failures if f.category == "position"}
        self.assertIn("root", joints)

    def test_velocity_uses_shot_time_with_retiming(self):
        # local = offset + stretch*t.  With A stretched by 1/2 its *shot*
        # velocity is half its local slope; B keeps stretch 1.  The two then
        # meet at the junction only if their local slopes differ by that factor.
        A = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        # A: local(t) = t/2 -> at junction 2 position 1, shot slope 1/2
        # B: local(t) = t   -> at junction 2 position must be 1 and shot slope
        #    1/2, so B(u) = 1/2*u + 0 then position at u=2 is 1, slope 1/2
        B = Fx.clip("B", 0, 2, {"root": {0: ([0, "1/2"], [0])}}, J)
        # shot [0, 2]: A stretched by 1/2 drives [0, 2] from local [0, 1],
        # B at unit stretch drives [2, 2] from local 2 -- an overlap of zero
        # width, so give the overlap a positive width on B's axis
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(
                          1, "A", "B", (1, 2), F(3, 2),
                          out_retimes=[{"stretch": "1/2", "offset": "0"}],
                          in_retimes=[{"stretch": "1", "offset": "0"}])])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNotNone(p, solver.failures[:5])
        out = out_mod.assemble(p, sh)
        self.assertEqual(out.failures, [])

    def test_wrong_slope_at_different_stretch_is_rejected(self):
        # if B were authored at unit slope, the 1/2 stretch on A would no
        # longer meet it in shot time: position still agrees, velocity does not
        A = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        B = Fx.clip("B", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(
                          1, "A", "B", (1, 2), F(2),
                          out_retimes=[{"stretch": "1/2", "offset": "0"}],
                          in_retimes=[{"stretch": "1", "offset": "0"}])])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("velocity", cats)

    def test_retiming_that_leaves_the_axis_is_rejected(self):
        A = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        B = Fx.clip("B", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        req = Fx.shot(start=0, end=3,
                      candidates=[Fx.candidate(
                          1, "A", "B", (1, 2), F(3, 2),
                          in_retimes=[{"stretch": "1/4", "offset": "0"}])])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)


class Hierarchy(unittest.TestCase):
    def test_different_joint_sets_are_rejected(self):
        A = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, J)
        B = Fx.clip("B", 0, 2, {"arm": {0: ([0, "1"], [0])}},
                    [Fx.joint("arm")])
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("hierarchy", cats)


if __name__ == "__main__":
    unittest.main()
