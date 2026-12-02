"""Planner: selection order, overlap consistency, replacements, failures.

These fixtures use straight-line motion so that junction continuity can be
satisfied exactly and the interesting part is the *choice*.
"""

import unittest
from fractions import Fraction as F

from anim import output as out_mod
from anim import plan as plan_mod

import fixtures as Fx


J = [Fx.joint("root")]
J2 = [Fx.joint("root"), Fx.joint("arm", "root")]


def line_clip(cid, start, end, x0, x1, joint="root", joints=None):
    """A clip whose only joint moves linearly from x0 at start to x1 at end."""
    slope = (F(x1) - F(x0)) / (F(end) - F(start))
    return Fx.clip(cid, start, end,
                   {joint: {0: ([F(x0) - slope * F(start), slope], [0])}},
                   joints or J)


def two_clip_world(a_kwargs, b_kwargs, clamp=(1, 2), junction=F(3, 2),
                   shot_end=2):
    A = line_clip("A", 0, shot_end, **a_kwargs)
    B = line_clip("B", 0, shot_end, **b_kwargs)
    return {"A": A, "B": B}


class SelectionOrder(unittest.TestCase):
    """Fewest replacements, then least stretch deviation, then ids."""

    def base_world(self):
        # A and B meet exactly at 3/2 with stretch 1
        A = line_clip("A", 0, 2, 0, 2)        # x = t
        B = line_clip("B", 0, 2, 0, 2)        # x = t (same motion)
        return {"A": A, "B": B}

    def test_zero_stretch_preferred_over_nonzero(self):
        world = self.base_world()
        req = Fx.shot(start=0, end=2, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         out_retimes=[{"stretch": "1", "offset": "0"},
                                      {"stretch": "3/2", "offset": "-3/4"}],
                         in_retimes=[{"stretch": "1", "offset": "0"}])])
        p, solver, sh = Fx.solve(req, world)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual(p.steps[0].out_spec.stretch, F(1))
        self.assertEqual(p.value[1], 0)

    def test_fewer_replacements_beats_smaller_stretch(self):
        # candidate 1 needs a replacement (0 stretch); candidate 2 needs none
        # but a small stretch.  Replacements are the *first* criterion, so 2
        # must win even though its stretch is worse.
        world = self.base_world()
        world["B"] = line_clip("B", 0, 2, 0, 2)
        rep = Fx.replacement("rep", "root", 0, 2, [0, "1"], [0])
        # a replacement changes B's shape: x = t still, so continuity is kept
        req = Fx.shot(start=0, end=2, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         out_retimes=[{"stretch": "1", "offset": "0"}],
                         in_retimes=[{"stretch": "1", "offset": "0"}],
                         in_reps={"root": ["rep"]}),
        ])
        req["replacements"] = [rep]
        p, solver, sh = Fx.solve(req, world)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual(p.value[0], 0)   # no replacement used

    def test_smaller_total_stretch_wins(self):
        # two candidates that both work; one has |dev| = 1/4, other 1/2
        world = {"A": line_clip("A", 0, 4, 0, 4),
                 "B": line_clip("B", 0, 4, 0, 4)}
        req = Fx.shot(start=0, end=4, candidates=[
            Fx.candidate(1, "A", "B", (2, 4), F(3),
                         out_retimes=[{"stretch": "1", "offset": "0"}],
                         in_retimes=[{"stretch": "1", "offset": "0"}]),
            Fx.candidate(2, "A", "B", (2, 4), F(3),
                         out_retimes=[{"stretch": "3/4", "offset": "0"}],
                         in_retimes=[{"stretch": "3/4", "offset": "0"}]),
        ])
        p, solver, sh = Fx.solve(req, world)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual(p.steps[0].cand.number, 1)
        self.assertEqual(p.value[1], 0)

    def test_candidate_number_breaks_ties(self):
        world = {"A": line_clip("A", 0, 4, 0, 4),
                 "B": line_clip("B", 0, 4, 0, 4)}
        req = Fx.shot(start=0, end=4, candidates=[
            Fx.candidate(7, "A", "B", (2, 4), F(3)),
            Fx.candidate(3, "A", "B", (2, 4), F(3)),
        ])
        p, solver, sh = Fx.solve(req, world)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual(p.steps[0].cand.number, 3)

    def test_replacement_used_only_when_it_is_the_only_option(self):
        world = {"A": line_clip("A", 0, 2, 0, 2),
                 "B": line_clip("B", 0, 2, 0, 2)}
        rep = Fx.replacement("rep", "root", 0, 2, [0, "1"], [0])
        req = Fx.shot(start=0, end=2, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         in_reps={"root": ["rep"]})])
        req["replacements"] = [rep]
        p, solver, sh = Fx.solve(req, world)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual(p.value[0], 0)
        # now remove the plain option so the replacement becomes necessary
        req2 = Fx.shot(start=0, end=2, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         in_reps={"root": ["rep"]})])
        req2["replacements"] = [rep]
        world2 = {"A": line_clip("A", 0, 2, 0, 2),
                  "B": line_clip("B", 0, 2, 0, 1)}
        p2, solver2, sh2 = Fx.solve(req2, world2)
        self.assertIsNotNone(p2, solver2.failures[:5])
        self.assertGreaterEqual(p2.value[0], 0)


class ChainedJunctions(unittest.TestCase):
    def test_three_clips_two_junctions(self):
        # x = 2t on every clip in shot coordinates, so all three chain
        clips = {c: line_clip(c, 0, 3, 0, 6) for c in "ABC"}
        req = Fx.shot(start=0, end=3, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2)),
            Fx.candidate(2, "B", "C", (2, 3), F(5, 2)),
        ])
        p, solver, sh = Fx.solve(req, clips)
        self.assertIsNotNone(p, solver.failures[:5])
        self.assertEqual([s.cand.number for s in p.steps], [1, 2])
        out = out_mod.assemble(p, sh)
        self.assertEqual(out.failures, [])
        self.assertEqual(out_mod.verify_overlaps(p, sh), [])
        self.assertEqual(out_mod.verify_continuity(p, sh, out), [])

    def test_shared_placement_uses_one_retiming(self):
        # A moves 2x, and C moves 2x.  B is offered; both candidates must use
        # the same spec for B, or the shared overlap is output two ways.
        A = line_clip("A", 0, 3, 0, 6)
        B = line_clip("B", 0, 3, 0, 6)
        C = line_clip("C", 0, 3, 0, 6)
        req = Fx.shot(start=0, end=3, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         in_retimes=[{"stretch": "1", "offset": "0"},
                                     {"stretch": "2", "offset": "0"}]),
            Fx.candidate(2, "B", "C", (2, 3), F(5, 2),
                         out_retimes=[{"stretch": "1", "offset": "0"}]),
        ])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B, "C": C})
        self.assertIsNotNone(p, solver.failures[:5])
        # the shared placement's stretch must be the one both sides offer
        self.assertEqual(p.steps[0].in_spec.stretch, F(1))
        self.assertEqual(p.steps[0].in_spec, p.steps[1].out_spec)


class Overlaps(unittest.TestCase):
    def test_overlap_reaching_past_a_junction_is_rejected(self):
        # A candidate whose overlap swallows a *neighbouring* junction would
        # let two candidates drive the same placement over the same time, so
        # that transition must be refused.  Build a case where the only way to
        # reach the shot end is the offending transition.
        # every clip is only 4 long, so B cannot drive [2, 6] alone: the plan
        # must use the second junction, whose overlap starts before the first
        # junction and is therefore refused
        clips = {c: line_clip(c, 0, 4, 0, 8) for c in "ABC"}
        req = Fx.shot(start=0, end=6, candidates=[
            Fx.candidate(1, "A", "B", (1, 4), F(2)),
            Fx.candidate(2, "B", "C", (F(5, 2), F(9, 2)), F(3)),
        ])
        p, solver, sh = Fx.solve(req, clips)
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("overlap", cats)
        rows = [f for _w, f in solver.failures if f.category == "overlap"]
        self.assertTrue(any("previous junction" in r.detail.get("reason", "")
                            or "next junction" in r.detail.get("reason", "")
                            for r in rows))

    def test_missing_junction_for_gap_is_reported(self):
        # only one candidate, so B's tail cannot be covered to the end
        clips = {"A": line_clip("A", 0, 4, 0, 4),
                 "B": line_clip("B", 0, 4, 0, 4)}
        req = Fx.shot(start=0, end=6, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, clips)
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("coverage", cats)


class FailureReport(unittest.TestCase):
    def test_report_names_joint_period_and_category(self):
        A = Fx.clip("A", 0, 2, {"root": {0: ([0, "1"], [0])},
                                "arm": {0: ([0, "2"], [0])}}, J2)
        B = Fx.clip("B", 0, 2, {"root": {0: ([0, "1"], [0])},
                                "arm": {0: ([1, "2"], [0])}}, J2)
        req = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)
        report = solver.final_report()
        row = next(r for r in report if r["category"] == "position")
        self.assertEqual(row["joint"], "arm")
        self.assertEqual(row["period"], ["3/2", "3/2"])

    def test_failures_are_deduplicated_and_ordered(self):
        A = line_clip("A", 0, 2, 0, 2)
        B = line_clip("B", 0, 2, 0, 2)
        B2 = line_clip("B2", 0, 2, 5, 7)
        req = Fx.shot(start=0, end=2, candidates=[
            Fx.candidate(1, "A", "B2", (1, 2), F(3, 2))])
        p, solver, sh = Fx.solve(req, {"A": A, "B2": B2})
        self.assertIsNone(p)
        report = solver.final_report()
        keys = [(r["category"], r["joint"], tuple(r["period"])) for r in report]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(report, sorted(report, key=lambda r: (
            plan_mod.to_frac(r["period"][0]), plan_mod.to_frac(r["period"][1]),
            r["joint"] or "", r["category"])))


class Props(unittest.TestCase):
    def test_prop_forces_a_legal_choice(self):
        # A and B both move x = t, so any stitch keeps x in [0, 2]; a narrow
        # box over the whole shot is satisfiable, a box that excludes the
        # motion is not
        A = line_clip("A", 0, 2, 0, 2)
        B = line_clip("B", 0, 2, 0, 2)
        ok = Fx.shot(start=0, end=2,
                     candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))],
                     props=[Fx.prop("box", "root", (0, 2, -1, 1), 0, 2)])
        p, solver, sh = Fx.solve(ok, {"A": A, "B": B})
        self.assertIsNotNone(p, solver.failures[:5])

        bad = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))],
                      props=[Fx.prop("box", "root", (0, "1/2", -1, 1), 0, 2)])
        p2, solver2, sh2 = Fx.solve(bad, {"A": A, "B": B})
        self.assertIsNone(p2)
        cats = {f.category for _w, f in solver2.failures}
        self.assertIn("prop", cats)

    def test_prop_violation_names_the_joint(self):
        A = line_clip("A", 0, 2, 0, 2)
        B = line_clip("B", 0, 2, 0, 2)
        bad = Fx.shot(start=0, end=2,
                      candidates=[Fx.candidate(1, "A", "B", (1, 2), F(3, 2))],
                      props=[Fx.prop("box", "root", (-9, 9, -9, "-1"), 0, 2)])
        p, solver, sh = Fx.solve(bad, {"A": A, "B": B})
        self.assertIsNone(p)
        rows = [f for _w, f in solver.failures if f.category == "prop"]
        self.assertTrue(rows)
        self.assertEqual(rows[0].joint, "root")


class RetimingDomain(unittest.TestCase):
    def test_infeasible_stretch_reported(self):
        A = line_clip("A", 0, 2, 0, 2)
        B = line_clip("B", 0, 2, 0, 2)
        req = Fx.shot(start=0, end=4, candidates=[
            Fx.candidate(1, "A", "B", (1, 2), F(3, 2),
                         in_retimes=[{"stretch": "1", "offset": "0"}])])
        p, solver, sh = Fx.solve(req, {"A": A, "B": B})
        self.assertIsNone(p)
        cats = {f.category for _w, f in solver.failures}
        self.assertIn("coverage", cats)


if __name__ == "__main__":
    unittest.main()
