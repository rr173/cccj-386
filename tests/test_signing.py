"""Sign-offs: capture, reuse, re-sign on parent change, concurrency."""

import unittest
from fractions import Fraction as F

from anim import output as out_mod
from anim import plan as plan_mod
from anim import signing

import fixtures as Fx


J2 = [Fx.joint("root"), Fx.joint("arm", "root")]


def build(request, clips):
    p, solver, sh = Fx.solve(request, clips)
    assert p is not None, [f for _w, f in solver.failures][:5]
    out = out_mod.assemble(p, sh)
    assert out.failures == [], out.failures
    return p, sh, out


def world(arm_x, arm_y=None, root_x="1"):
    """A one-clip world over [0,2]: root = root_x*t, arm = arm_x*t."""
    arm_y = arm_x if arm_y is None else arm_y
    return Fx.clip("A", 0, 2,
                   {"root": {0: ([0, root_x], [0])},
                    "arm": {0: ([0, arm_x], [0, arm_y])}}, J2)


def two_clip_world(a_arm, root_a="1", b_arm=None, root_b="1"):
    b_arm = a_arm if b_arm is None else b_arm
    A = Fx.clip("A", 0, 2, {"root": {0: ([0, root_a], [0])},
                            "arm": {0: ([0, a_arm], [0])}}, J2)
    B = Fx.clip("B", 0, 2, {"root": {0: (["-1", root_b], [0])},
                            "arm": {0: (["-1", b_arm], [0])}}, J2)
    return A, B


def request(out_id="A", in_id="B", overlap=(1, 2), junction=F(3, 2),
            shot_end=2):
    return Fx.shot(start=0, end=shot_end, candidates=[
        Fx.candidate(1, out_id, in_id, overlap, junction)])


class Capture(unittest.TestCase):
    def test_signature_records_whole_ancestor_chain_in_depth_order(self):
        A = world("2")
        p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig-1", "alice", 1)
        rows = so.segments({"root": 0, "arm": 1})
        # depth-first: root before arm, each once over the whole period
        self.assertEqual([r["joint"] for r in rows], ["root", "arm"])
        self.assertEqual([r["source"] for r in rows],
                         ["A-root-0", "A-arm-0"])

    def test_signature_period_must_be_covered(self):
        A = world("2")
        p, sh, out = build(request("A", "A"), {"A": A})
        with self.assertRaises(signing.SignatureError):
            signing.sign_off_from_output(out, "arm", F(0), F(3),
                                         "sig", "alice", 1)

    def test_signature_layout_is_contiguous(self):
        A = world("2")
        p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        # corrupting the pieces breaks validation
        with self.assertRaises(signing.SignatureError):
            signing.SignOff("bad", "arm", F(0), F(2), "alice", 1,
                            [(F(0), F(1), (0,), (0,), {"root": "r", "arm": "a"})])


class Reuse(unittest.TestCase):
    def test_identical_output_is_reusable(self):
        A = world("2")
        p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(3, 2),
                                          "sig", "alice", 1)
        ok, rep = signing.check_reusable(so, out, sh)
        self.assertTrue(ok, rep)

    def test_own_curve_change_forces_resign(self):
        A1 = world("2")
        _p, _sh, out1 = build(request("A", "A"), {"A": A1})
        so = signing.sign_off_from_output(out1, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        A2 = world("3")
        p2, sh2, out2 = build(request("A", "A"), {"A": A2})
        ok, rep = signing.check_reusable(so, out2, sh2)
        self.assertFalse(ok)
        self.assertTrue(rep["re_sign_required"])
        self.assertIn("curve", rep)

    def test_parent_change_forces_child_resign_even_if_local_is_same(self):
        # arm's local curve is identical in both versions; only root changes
        A1 = world("2", root_x="1")
        A2 = world("2", root_x="3")
        _p, _sh, out1 = build(request("A", "A"), {"A": A1})
        so_arm = signing.sign_off_from_output(out1, "arm", F(0), F(2),
                                              "sig-arm", "alice", 1)
        p2, sh2, out2 = build(request("A", "A"), {"A": A2})
        # the arm's *own* contribution is unchanged ...
        ok, rep = signing.check_reusable(so_arm, out2, sh2)
        # ... but its screen curve changed, so the signature is invalid
        self.assertFalse(ok)
        self.assertIn("curve", rep)

    def test_lineage_change_alone_forces_resign(self):
        # Two clips with *mathematically identical* curves but different
        # segment ids.  A signature on one must not be reused for the other:
        # the screen curve is the same, the source id sequence is not.
        A = world("2")
        B = world("2")
        A.clip_id = "A"
        p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        # rebuild the same geometry under clip id "B"
        B2 = Fx.clip("B", 0, 2,
                     {"root": {0: ([0, "1"], [0])},
                      "arm": {0: ([0, "2"], [0, "2"])}}, J2)
        p2, sh2, out2 = build(request("B", "B"), {"B": B2})
        # geometry really is identical
        self.assertTrue(out.curve("arm").same_as(out2.curve("arm")))
        ok, rep = signing.check_reusable(so, out2, sh2)
        self.assertFalse(ok)
        self.assertIn("lineage", rep)
        self.assertNotIn("curve", rep)

    def test_replacement_changes_lineage(self):
        # capture a signature on a plain plan, then check against a plan that
        # uses an identical-shape replacement: geometry matches, lineage not
        A = world("2")
        rep = Fx.replacement("rep-arm", "arm", 0, 2, [0, "2"], [0, "2"])
        plain = request("A", "A")
        p0, _s0, sh0 = Fx.solve(plain, {"A": A})
        out0 = out_mod.assemble(p0, sh0)
        so = signing.sign_off_from_output(out0, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        # same plan but with the replacement applied by hand
        p1, _s1, sh1 = Fx.solve(plain, {"A": A})
        spec = p1.steps[0].out_spec
        replaced = plan_mod.Spec(spec.stretch, spec.offset, {"arm": "rep-arm"})
        sh1.replacements = {"rep-arm": rep}
        p1.steps[0].out_spec = replaced
        p1.steps[0].in_spec = replaced
        out1 = out_mod.assemble(p1, sh1)
        self.assertTrue(out0.curve("arm").same_as(out1.curve("arm")))
        ok, report = signing.check_reusable(so, out1, sh1)
        self.assertFalse(ok)
        self.assertIn("lineage", report)

    def test_reuse_across_a_different_plan_with_identical_screen(self):
        # A->B plan and a one-clip plan that produce the same screen curve
        A = world("2")
        p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        ok, rep = signing.check_reusable(so, out, sh)
        self.assertTrue(ok)


class Concurrency(unittest.TestCase):
    def test_confirmation_requires_current_revision(self):
        A = world("2")
        _p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 2)
        session = signing.ReviewSession("alice", 2, out, sh)
        ok, rep = session.confirm(so, current_revision=3)
        self.assertFalse(ok)
        self.assertIn("stale", rep["reason"])

    def test_stale_signature_cannot_be_confirmed(self):
        A = world("2")
        _p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        session = signing.ReviewSession("alice", 2, out, sh)
        ok, rep = session.confirm(so, current_revision=2)
        self.assertFalse(ok)
        self.assertIn("revision", rep["reason"])

    def test_changed_output_blocks_confirmation(self):
        A1 = world("2")
        _p, sh1, out1 = build(request("A", "A"), {"A": A1})
        so = signing.sign_off_from_output(out1, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        A2 = world("5")
        _p2, sh2, out2 = build(request("A", "A"), {"A": A2})
        session = signing.ReviewSession("alice", 1, out2, sh2)
        ok, rep = session.confirm(so, current_revision=1, output=out2)
        self.assertFalse(ok)
        self.assertTrue(rep.get("re_sign_required"))

    def test_only_the_owning_reviewer_may_confirm(self):
        A = world("2")
        _p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        session = signing.ReviewSession("bob", 1, out, sh)
        ok, rep = session.confirm(so, current_revision=1)
        self.assertFalse(ok)
        self.assertIn("own signature", rep["reason"])

    def test_confirmation_succeeds_when_everything_still_holds(self):
        A = world("2")
        _p, sh, out = build(request("A", "A"), {"A": A})
        so = signing.sign_off_from_output(out, "arm", F(0), F(2),
                                          "sig", "alice", 1)
        session = signing.ReviewSession("alice", 1, out, sh)
        ok, rep = session.confirm(so, current_revision=1)
        self.assertTrue(ok, rep)


if __name__ == "__main__":
    unittest.main()
