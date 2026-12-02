"""Clip loading, hierarchy, screen composition and source lineage."""

import unittest
from fractions import Fraction as F

from anim import candidates as K
from anim import material
from anim.placed import Retime

from helpers import clip_from_powers


def clip(powers, extra_joints=(), props=None):
    return clip_from_powers("A", 0, 2, powers, extra_joints, props)


class Loading(unittest.TestCase):
    def test_rejects_gaps_and_overlaps(self):
        bad_gap = {
            "clip_id": "X", "start": 0, "end": 2,
            "joints": [{"name": "j", "parent": None}],
            "segments": [
                {"id": "s1", "joint": "j", "t0": 0, "t1": 1,
                 "control": [[0, 0], [1, 0], [1, 0], [1, 0]]},
                {"id": "s2", "joint": "j", "t0": "3/2", "t1": 2,
                 "control": [[0, 0], [1, 0], [1, 0], [1, 0]]},
            ]}
        with self.assertRaises(material.MaterialError):
            material.load_clip(bad_gap)
        bad_overlap = {
            "clip_id": "X", "start": 0, "end": 2,
            "joints": [{"name": "j", "parent": None}],
            "segments": [
                {"id": "s1", "joint": "j", "t0": 0, "t1": 3, "control":
                 [[0, 0], [1, 0], [1, 0], [1, 0]]},
            ]}
        with self.assertRaises(material.MaterialError):
            material.load_clip(bad_overlap)

    def test_rejects_cycles_and_unknown_parents(self):
        cyc = {"clip_id": "X", "start": 0, "end": 1,
               "joints": [{"name": "a", "parent": "b"},
                          {"name": "b", "parent": "a"}], "segments": []}
        with self.assertRaises(material.MaterialError):
            material.load_clip(cyc)
        unknown = {"clip_id": "X", "start": 0, "end": 1,
                   "joints": [{"name": "a", "parent": "nope"}],
                   "segments": []}
        with self.assertRaises(material.MaterialError):
            material.load_clip(unknown)

    def test_joint_order_is_depth_then_name(self):
        c = material.load_clip({
            "clip_id": "X", "start": 0, "end": 1,
            "joints": [{"name": "hand", "parent": "arm"},
                       {"name": "root", "parent": None},
                       {"name": "arm", "parent": "root"}],
            "segments": []})
        self.assertEqual(c.joints_in_order(), ["root", "arm", "hand"])
        self.assertEqual(c.ancestors("hand"), ["hand", "arm", "root"])


def poly(p):
    return [str(c) for c in p]


class ScreenComposition(unittest.TestCase):
    def test_screen_is_sum_of_chain(self):
        powers = {"root": {0: ([0, 0, "1/2"], [0, 0, "1/2"])},
                  "arm": {0: ([1, 0], [0, 1])}}
        c = clip(powers, extra_joints=[("root", None), ("arm", "root")])
        rt = Retime(0, F(1), 0)
        pieces, gaps = K.screen_pieces(c, "arm", rt, {}, F(0, 2) if False
                                       else F(0), F(2))
        self.assertEqual(gaps, [])
        # root = (1/2 t^2, 1/2 t^2), arm = (constant 1, t)
        for t in (F(0), F(1), F(3, 2)):
            expect_x = t * t / 2 + F(1)
            expect_y = t * t / 2 + t
            got = pieces[0].piece.evaluate(t)
            self.assertEqual(got, (expect_x, expect_y))

    def test_lineage_names_every_ancestor(self):
        powers = {"root": {0: ([0, "1"], [0, "2"])},
                  "arm": {0: ([0, "1"], [0, "1"])}}
        c = clip(powers, extra_joints=[("root", None), ("arm", "root")])
        rt = Retime(0, F(1), 0)
        pieces, _ = K.screen_pieces(c, "arm", rt, {}, F(0), F(2))
        self.assertEqual(pieces[0].sources,
                         {"root": "A-root-0", "arm": "A-arm-0"})

    def test_lineage_follows_segment_boundaries(self):
        powers = {"root": {0: ([0, "1"], [0, "1"])},
                  "arm": {0: ([0, "1"], [0, "1"]), 1: ([0, "2"], [0, "2"])}}
        # arm has two segments; root one long segment
        c = clip_from_powers("A", 0, 2, powers, [("root", None), ("arm", "root")])
        rt = Retime(0, F(1), 0)
        pieces, gaps = K.screen_pieces(c, "arm", rt, {}, F(0), F(2))
        self.assertEqual(gaps, [])
        self.assertEqual([p.sources["arm"] for p in pieces],
                         ["A-arm-0", "A-arm-1"])

    def test_retiming_scales_screen_velocity(self):
        powers = {"root": {0: ([0, "1"], [0])}}
        c = clip(powers, extra_joints=[("root", None)])
        # local(t) = 2t: shot 1 reads local 2, and the chain rule multiplies
        # the local derivative by the stretch
        rt = Retime(0, F(2), 0)
        pos, vel = K.screen_point(c, "root", rt, {}, F(1))
        self.assertEqual(pos, (F(2), F(0)))
        self.assertEqual(vel, (F(2), F(0)))
        # local(t) = t/2: shot 1 reads local 1/2, derivative scaled by 1/2
        rt = Retime(0, F(1, 2), 0)
        pos, vel = K.screen_point(c, "root", rt, {}, F(1))
        self.assertEqual(pos, (F(1, 2), F(0)))
        self.assertEqual(vel, (F(1, 2), F(0)))

    def test_missing_coverage_is_reported_not_zeroed(self):
        spec = {"clip_id": "X", "start": 0, "end": 2,
                "joints": [{"name": "j", "parent": None}],
                "segments": [{"id": "s", "joint": "j", "t0": 0, "t1": 1,
                              "control": [[0, 0], [1, 0], [1, 0], [1, 0]]}]}
        c = material.load_clip(spec)
        pieces, gaps = K.screen_pieces(c, "j", Retime(0, F(1), 0), {},
                                       F(0), F(2))
        # the covered part is still produced, but the gap is reported so no
        # caller can mistake partial coverage for full coverage
        self.assertTrue(pieces)
        self.assertTrue(gaps)
        self.assertTrue(all(p.piece.t1 <= 1 for p in pieces))
        self.assertEqual(K.screen_curve(c, "j", Retime(0, F(1), 0), {},
                                        F(0), F(2))[0], None)

    def test_replacement_changes_shape_and_lineage(self):
        powers = {"root": {0: ([0, "1"], [0])}}
        c = clip(powers, extra_joints=[("root", None)])
        rep = K.load_replacement({
            "id": "rep-1", "joint": "root", "t0": 0, "t1": 2,
            "control": [[0, 0], [2, 0], [2, 0], [2, 0]]})
        pieces, _ = K.screen_pieces(c, "root", Retime(0, F(1), 0),
                                    {"root": rep}, F(0), F(2))
        self.assertEqual(pieces[0].sources, {"root": "rep-1"})
        self.assertEqual(pieces[0].piece.evaluate(F(2)), (F(2), F(0)))


if __name__ == "__main__":
    unittest.main()
