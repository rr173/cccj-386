"""Overlap consistency: a shared placement must have one output.

The brief forbids two adjacent stitches from giving the same joint different
output over the same overlap period.  The solver enforces this structurally (a
shared placement carries one spec, drawn from both candidates' offers), and the
assembled output is independently re-checked by comparing each candidate's own
view of the shared placement over their overlap intersection.
"""

import unittest
from fractions import Fraction as F

from anim import output as out_mod
from anim import plan as plan_mod

import fixtures as Fx


J = [Fx.joint("root")]


def line_clip(cid, start, end, x0, x1, axis_end=None):
    """Linear clip; ``axis_end`` may exceed ``end`` to model spare material."""
    axis_end = axis_end if axis_end is not None else end
    slope = (F(x1) - F(x0)) / (F(end) - F(start))
    return Fx.clip(cid, start, axis_end,
                   {"root": {0: ([F(x0) - slope * F(start), slope], [0])}}, J)


def chained_world():
    # Everything follows the same screen motion x = 2t, so any stitch works.
    # A's axis is short (ends at 4), which means a plan using only candidate 2
    # would have to drive A past its own axis; the two-junction chain is the
    # only legal plan, and it forces B to be shared.
    A = line_clip("A", 0, 6, 0, 12, axis_end=4)
    B = line_clip("B", 0, 6, 0, 12, axis_end=6)
    C = line_clip("C", 0, 6, 0, 12, axis_end=6)
    return {"A": A, "B": B, "C": C}


def chained_request(in_b=None, out_b=None):
    return Fx.shot(start=0, end=6, candidates=[
        # A -> B at 2, overlap [1, 5/2]
        Fx.candidate(1, "A", "B", (1, F(5, 2)), F(2),
                     in_retimes=in_b or [{"stretch": "1", "offset": "0"}]),
        # B -> C at 3, overlap [2, 4]; the two overlaps intersect on [2, 5/2]
        Fx.candidate(2, "B", "C", (2, 4), F(3),
                     out_retimes=out_b or [{"stretch": "1", "offset": "0"}]),
    ])


class Structural(unittest.TestCase):
    def test_shared_placement_gets_one_offered_spec(self):
        clips = chained_world()
        p, solver, sh = Fx.solve(chained_request(), clips)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual([s.cand.number for s in p.steps], [1, 2])
        # the placement between the junctions carries the same spec on the
        # outgoing side of candidate 2 as it did on the incoming side of 1
        self.assertEqual(p.steps[0].in_spec, p.steps[1].out_spec)

    def test_intersecting_overlaps_verify_clean(self):
        clips = chained_world()
        p, solver, sh = Fx.solve(chained_request(), clips)
        self.assertIsNotNone(p, solver.failures[:5])
        # the overlaps really do intersect: [1, 5/2] and [2, 4] -> [2, 5/2]
        lo = max(p.steps[0].cand.o0, p.steps[1].cand.o0)
        hi = min(p.steps[0].cand.o1, p.steps[1].cand.o1)
        self.assertLess(lo, hi)
        self.assertEqual(out_mod.verify_overlaps(p, sh), [])

    def test_incompatible_offers_break_the_chain(self):
        # candidate 1 offers only stretch 1 for B, candidate 2 only stretch 2:
        # no single retiming is legal on both sides, so the two-junction chain
        # cannot be formed.  (A one-junction plan would make A run past its
        # axis, so the solver reports infeasibility.)
        # B's axis only reaches 4, so neither candidate can carry the shot to
        # its end on its own; the chain is required, and it is impossible
        # because the two sides demand different retimings for B.
        clips = chained_world()
        clips["B"] = line_clip("B", 0, 6, 0, 12, axis_end=4)
        req = chained_request(in_b=[{"stretch": "1", "offset": "0"}],
                              out_b=[{"stretch": "2", "offset": "0"}])
        p, solver, sh = Fx.solve(req, clips)
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertTrue(cats & {"overlap_output", "coverage"})
        # and the intermediate transition itself is refused exactly
        cand1 = next(c for c in sh.candidates if c.number == 1)
        cand2 = next(c for c in sh.candidates if c.number == 2)
        s1 = cand1.in_specs[0]
        failures = []
        ok = plan_mod.Solver(sh)._transition_ok(
            cand1, s1, cand2, cand2.in_specs[0], failures)
        self.assertFalse(ok)
        self.assertEqual(failures[0].category, "overlap_output")


class Verifier(unittest.TestCase):
    def test_verifier_flags_two_outputs_for_one_overlap(self):
        # Build a plan by hand in which the shared placement B is played with
        # two different retimings: the solver would never produce this, but the
        # verifier must catch it.
        clips = chained_world()
        p, solver, sh = Fx.solve(chained_request(), clips)
        self.assertIsNotNone(p, solver.failures[:5])
        cand1, cand2 = p.steps[0].cand, p.steps[1].cand
        good = p.steps[0].in_spec
        # a different but individually legal retiming for B
        other = plan_mod.Spec(F(2), F(0), {})
        bad = plan_mod.Plan([
            plan_mod.Step(cand1, good, p.steps[0].out_spec),
            plan_mod.Step(cand2, cand2.in_specs[0], other),
        ], p.value)
        failures = out_mod.verify_overlaps(bad, sh)
        self.assertTrue(failures)
        self.assertTrue(all(f.category == "overlap_output" for f in failures))
        self.assertTrue(all(f.joint == "root" for f in failures))


if __name__ == "__main__":
    unittest.main()
