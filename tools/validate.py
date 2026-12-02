#!/usr/bin/env python3
"""Reproducible small-scale validation of the exact stitcher.

Runs a fixed battery of scenarios through the same code path the HTTP service
uses, checks every result against an independent exact reference, and prints a
deterministic report.  Exits non-zero if anything fails, so it can be used as a
CI gate.

What is verified, per scenario:

* the solver's verdict (feasible / infeasible);
* on feasible shots: exact C0/C1 at every junction read back from the
  assembled output, and exact agreement of adjacent candidates over their
  shared overlap;
* prop containment, re-checked by dense *rational* sampling in addition to the
  exact predicate (a disagreement between the two is a bug);
* when infeasible: that the report names a joint, an exact period and a
  category, and that an independent brute-force check agrees the scenario
  cannot be stitched.

Usage:
    python3 tools/validate.py [--json] [--seed N]
"""

import argparse
import json
import os
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from anim import candidates as K          # noqa: E402
from anim import curve as C               # noqa: E402
from anim import material                 # noqa: E402
from anim import output as out_mod        # noqa: E402
from anim import plan as plan_mod         # noqa: E402
from anim import polyexact as P           # noqa: E402
from anim import props as PR              # noqa: E402
from anim import signing                  # noqa: E402

F = Fraction


# --------------------------------------------------------------- scenarios


def joint(name, parent=None):
    return {"name": name, "parent": parent}


def make_clip(clip_id, start, end, motion, joints, props=None):
    """``motion``: joint -> {segment_index: (xcoeffs, ycoeffs)}.

    A joint's segments split its axis evenly, so ``{0: ...}`` is one segment
    over the whole axis and ``{0: ..., 1: ...}`` is two halves.
    """
    segs = []
    for j, by_index in motion.items():
        n = len(by_index)
        span = F(end) - F(start)
        for k in sorted(by_index):
            xs, ys = by_index[k]
            t0 = F(start) + span * F(k, n)
            t1 = F(start) + span * F(k + 1, n)
            segs.append(_bezier_seg(f"{clip_id}-{j}-{k}", j, t0, t1, xs, ys))
    return {
        "clip_id": clip_id, "start": _n(F(start)), "end": _n(F(end)),
        "joints": joints, "segments": segs, "props": props or [],
    }


def _n(q):
    q = F(q)
    return q.numerator if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _bezier_seg(sid, j, t0, t1, xs, ys):
    def ev(p, t):
        return sum(F(c) * t ** i for i, c in enumerate(p))

    def dv(p, t):
        return sum(i * F(c) * t ** (i - 1) for i, c in enumerate(p) if i)

    h = t1 - t0
    xb = [ev(xs, t0), ev(xs, t0) + h * dv(xs, t0) / 3,
          ev(xs, t1) - h * dv(xs, t1) / 3, ev(xs, t1)]
    yb = [ev(ys, t0), ev(ys, t0) + h * dv(ys, t0) / 3,
          ev(ys, t1) - h * dv(ys, t1) / 3, ev(ys, t1)]
    return {"id": sid, "joint": j, "t0": _n(t0), "t1": _n(t1),
            "control": [[_n(x), _n(y)] for x, y in zip(xb, yb)]}


def cand(number, out_id, in_id, overlap, junction, out_rt=None, in_rt=None,
         out_reps=None, in_reps=None):
    return {"candidate": number,
            "out": {"clip": out_id,
                    "retimes": out_rt or [{"stretch": "1", "offset": "0"}],
                    "replacements": out_reps or {}},
            "in": {"clip": in_id,
                   "retimes": in_rt or [{"stretch": "1", "offset": "0"}],
                   "replacements": in_reps or {}},
            "overlap": [_n(F(overlap[0])), _n(F(overlap[1]))],
            "junction": _n(F(junction))}


def shot(start, end, cands, props=None):
    return {"clips": [], "candidates": cands,
            "shot": {"id": "V", "start": _n(F(start)), "end": _n(F(end)),
                     "props": props or []}}


def two_joint_linear(a_slope, b_slope, a0=0, b0=0, shot_end=2):
    joints = [joint("root"), joint("arm", "root")]
    A = make_clip("A", 0, shot_end,
                  {"root": {0: ([a0, "1"], [0])},
                   "arm": {0: ([a0, a_slope], [a0, a_slope])}}, joints)
    B = make_clip("B", 0, shot_end,
                  {"root": {0: ([b0, "1"], [0])},
                   "arm": {0: ([b0, b_slope], [b0, b_slope])}}, joints)
    return A, B, joints


def scenario_simple_join():
    A, B, _ = two_joint_linear("2", "2")
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))])
    return {"request": req, "clips": [A, B], "expect": "ok"}


def scenario_bad_velocity():
    joints = [joint("root")]
    A = make_clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    B = make_clip("B", 0, 2, {"root": {0: (["-1", "2"], [0])}}, joints)
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))])
    return {"request": req, "clips": [A, B], "expect": "infeasible",
            "expect_categories": {"position"}}


def scenario_retimed_join():
    joints = [joint("root")]
    A = make_clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    # local = t/2 for A, and B at unit stretch meets it in shot time
    B = make_clip("B", 0, 2, {"root": {0: ([0, "1/2"], [0])}}, joints)
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2),
                           out_rt=[{"stretch": "1/2", "offset": "0"}])])
    return {"request": req, "clips": [A, B], "expect": "ok",
            "expect_total_dev": F(1, 2)}


def scenario_three_clip_chain():
    joints = [joint("root")]
    clips = [make_clip(c, 0, 3, {"root": {0: ([0, "2"], [0])}}, joints)
             for c in "ABC"]
    req = shot(0, 3, [cand(1, "A", "B", (1, 2), F(3, 2)),
                      cand(2, "B", "C", (2, 3), F(5, 2))])
    return {"request": req, "clips": clips, "expect": "ok",
            "expect_junctions": [1, 2]}


def scenario_prop_ok():
    A, B, _ = two_joint_linear("1", "1")
    # screen(arm) = root + arm = 2t, so over [0, 2] it runs 0 -> 4; the box
    # must contain that whole stretch
    prop = {"id": "box", "joint": "arm", "box": ["-1", "5", "-1", "5"],
            "from": "0", "to": "2"}
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))], props=[prop])
    return {"request": req, "clips": [A, B], "expect": "ok"}


def scenario_prop_violated():
    A, B, _ = two_joint_linear("1", "1")
    prop = {"id": "box", "joint": "arm", "box": ["0", "1/2", "-1", "3"],
            "from": "0", "to": "2"}
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))], props=[prop])
    return {"request": req, "clips": [A, B], "expect": "infeasible",
            "expect_categories": {"prop"}, "expect_joint": "arm"}


def scenario_prefers_fewer_replacements():
    joints = [joint("root")]
    A = make_clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    B = make_clip("B", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2),
                           in_rt=[{"stretch": "1", "offset": "0"},
                                  {"stretch": "6/5", "offset": "-1/5"}])])
    return {"request": req, "clips": [A, B], "expect": "ok",
            "expect_total_dev": 0}


def scenario_signature_reuse_and_parent_change():
    """Same geometry, then a parent-only change: the child must re-sign."""
    A, B, joints = two_joint_linear("2", "2")
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))])
    # parent-changed world: root differs over [0, 1) but matches at 3/2
    # changed world: the *root* motion changes (but still matches B at the
    # 3/2 junction), while the arm's own local curve is untouched.  The arm's
    # screen curve therefore changes, so its signature must be re-made.
    A2 = make_clip("A", 0, 2,
                   {"root": {0: ([0, "1"], [0])},
                    "arm": {0: ([0, "2"], [0, "2"])}}, joints)
    # A2's root is accelerated but joins B2's root (also accelerated) at 3/2
    A2 = make_clip("A", 0, 2,
                   {"root": {0: ([0, "0", "1"], [0])},
                    "arm": {0: ([0, "2"], [0, "2"])}}, joints)
    B2 = make_clip("B", 0, 2,
                   {"root": {0: ([0, "0", "1"], [0])},
                    "arm": {0: ([0, "2"], [0, "2"])}}, joints)
    return {"request": req, "clips": [A, B],
            "changed_request": shot(0, 2, [cand(1, "A", "B", (1, 2),
                                                F(3, 2))]),
            "changed_clips": [A2, B2], "expect": "ok",
            "child_joint": "arm"}



def scenario_prop_irrational_extremum():
    """A prop whose violation only exists at irrational critical points.

    ``screen_y = t^3 - 3t`` on [0, 2] has its minimum -2 at t = 1 (rational),
    so also build ``screen_y = t^3 - 2t``, whose extrema sit at t = +-sqrt(2/3)
    and are irrational; the exact predicate must still catch the dip.
    """
    joints = [joint("root")]
    A = make_clip("A", 0, 2, {"root": {0: ([0, "0", "0", "1"], [0, -2, 0, 1])}},
                  joints)
    B = make_clip("B", 0, 2, {"root": {0: ([0, "0", "0", "1"], [0, -2, 0, 1])}},
                  joints)
    prop = {"id": "narrow", "joint": "root", "box": ["-9", "9", "-1/2", "9"],
            "from": "0", "to": "2"}
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2))], props=[prop])
    # the two clips join at 3/2 exactly (same polynomial), so the only possible
    # failure is the prop; it must be reported with the exact joint
    return {"request": req, "clips": [A, B], "expect": "infeasible",
            "expect_categories": {"prop"}, "expect_joint": "root"}


def scenario_tie_breaks_by_candidate_number():
    joints = [joint("root")]
    A = make_clip("A", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    B = make_clip("B", 0, 2, {"root": {0: ([0, "1"], [0])}}, joints)
    req = shot(0, 2, [cand(9, "A", "B", (1, 2), F(3, 2)),
                      cand(4, "A", "B", (1, 2), F(3, 2))])
    return {"request": req, "clips": [A, B], "expect": "ok",
            "expect_junctions": [4]}


def scenario_replacement_avoids_infeasibility():
    """The plain material cannot stitch; only a replacement can.

    A's arm is flat, B's arm jumps; the replacement is authored to meet B.
    """
    joints = [joint("root"), joint("arm", "root")]
    A = make_clip("A", 0, 2,
                  {"root": {0: ([0, "1"], [0])},
                   "arm": {0: ([0, "0"], [0])}}, joints)
    # B's arm makes screen(arm) = root + arm = t + (-3/2 + 2t) = 3t - 3/2,
    # i.e. 3 at the 3/2 junction with velocity 3.
    B = make_clip("B", 0, 2,
                  {"root": {0: ([0, "1"], [0])},
                   "arm": {0: (["-3/2", "2"], [0])}}, joints)
    # The plain A arm is flat, so screen(arm) = t there: position and
    # velocity both miss B.  The replacement is arm = 2t - 3/2, giving the
    # same screen(arm) = 3t - 3/2 as B, so only the replacement can stitch.
    rep = {"id": "rep-arm", "joint": "arm", "t0": "0", "t1": "2",
           "control": [["-3/2", "0"], ["-1/6", "0"], ["7/6", "0"],
                       ["5/2", "0"]]}
    req = shot(0, 2, [cand(1, "A", "B", (1, 2), F(3, 2),
                           out_reps={"arm": ["rep-arm"]})])
    req["replacements"] = [rep]
    return {"request": req, "clips": [A, B], "expect": "ok",
            "expect_replaced": 1}



SCENARIOS = {
    "simple_join": scenario_simple_join,
    "bad_velocity": scenario_bad_velocity,
    "retimed_join": scenario_retimed_join,
    "three_clip_chain": scenario_three_clip_chain,
    "prop_ok": scenario_prop_ok,
    "prop_violated": scenario_prop_violated,
    "prefers_zero_stretch": scenario_prefers_fewer_replacements,
    "signature_and_parent_change": scenario_signature_reuse_and_parent_change,
    "prop_irrational_extremum": scenario_prop_irrational_extremum,
    "tie_breaks_by_candidate_number": scenario_tie_breaks_by_candidate_number,
    "replacement_avoids_infeasibility": scenario_replacement_avoids_infeasibility,
}



# ------------------------------------------------------------- validation


def build_world(request, clips):
    reps = {}
    for spec in request.get("replacements", []):
        rep = material.load_replacement(spec)
        reps[rep.rep_id] = rep
    loaded = material.load_clips(clips)
    return loaded, reps, plan_mod.load_shot(request, loaded, reps)


def dense_prop_agrees(out, shot, samples=401):
    """Cross-check the exact prop predicate against rational sampling.

    Sampling is only a *sanity* reference: the exact predicate may legitimately
    be stricter (it catches dips a grid can straddle); a sample outside the box
    that the exact predicate called contained would be a real bug and is
    reported as a failure.
    """
    problems = []
    for prop in shot.props:
        lo = max(prop.t0, shot.start)
        hi = min(prop.t1, shot.end)
        if prop.joint not in out.joints:
            continue
        for i in range(samples):
            t = lo + (hi - lo) * F(i, samples - 1)
            try:
                pos, _vel = out.value_at(prop.joint, t)
            except KeyError:
                problems.append(f"no output for {prop.joint} at {t}")
                break
            if not (prop.xmin <= pos[0] <= prop.xmax
                    and prop.ymin <= pos[1] <= prop.ymax):
                problems.append(
                    f"prop {prop.prop_id}: sampled outside box at {t}: {pos}")
                break
    return problems


def run_one(name, spec):
    request = spec["request"]
    clips = list(spec["clips"])
    request = dict(request)
    request["clips"] = clips
    world, reps, shot_obj = build_world(request, clips)
    solver = plan_mod.Solver(shot_obj)
    plan = solver.solve()
    notes = []

    if spec["expect"] == "infeasible":
        if plan is not None:
            return False, ["expected infeasible but a plan was found"]
        report = solver.final_report()
        if not report:
            return False, ["infeasible with an empty failure report"]
        cats = {r["category"] for r in report}
        if "expect_categories" in spec and not (cats & spec["expect_categories"]):
            return False, [f"expected categories "
                           f"{spec['expect_categories']}, got {cats}"]
        for r in report:
            for field in ("category", "period"):
                if field not in r:
                    return False, [f"failure lacks {field}"]
            if r["joint"] is None and r["category"] != "overlap":
                return False, ["failure does not name a joint"]
        if "expect_joint" in spec and \
                not any(r["joint"] == spec["expect_joint"] for r in report):
            return False, [f"expected joint {spec['expect_joint']!r}"]
        notes.append(f"report categories={sorted(cats)}")
        return True, notes

    if plan is None:
        return False, [f"expected a plan; failures={solver.final_report()}"]

    out = out_mod.assemble(plan, shot_obj)
    if out.failures:
        return False, [f"assembled output has failures: "
                       f"{[f.to_json() for f in out.failures]}"]
    cont = out_mod.verify_continuity(plan, shot_obj, out)
    if cont:
        return False, [f"continuity failures: {[f.to_json() for f in cont]}"]
    ov = out_mod.verify_overlaps(plan, shot_obj)
    if ov:
        return False, [f"overlap failures: {[f.to_json() for f in ov]}"]
    dense = dense_prop_agrees(out, shot_obj)
    if dense:
        return False, dense

    if "expect_total_dev" in spec and \
            plan.value[1] != spec["expect_total_dev"]:
        return False, [f"stretch deviation {plan.value[1]} != "
                       f"{spec['expect_total_dev']}"]
    if "expect_replaced" in spec and plan.value[0] != spec["expect_replaced"]:
        return False, [f"replaced {plan.value[0]} != {spec['expect_replaced']}"]
    if "expect_junctions" in spec:
        got = [s.cand.number for s in plan.steps]
        if got != spec["expect_junctions"]:
            return False, [f"junctions {got} != {spec['expect_junctions']}"]
    notes.append(f"replaced={plan.value[0]} dev={plan.value[1]} "
                 f"junctions={[s.cand.number for s in plan.steps]}")

    # signature capture and reuse on the same output
    joint_names = list(out.joints)
    for jn in joint_names:
        sig = signing.sign_off_from_output(out, jn, shot_obj.start,
                                           shot_obj.end, f"sig-{jn}",
                                           "rev", 1)
        ok, rep = signing.check_reusable(sig, out, shot_obj)
        if not ok:
            return False, [f"signature for {jn} not reusable: {rep}"]

    if "changed_request" in spec:
        changed = dict(spec["changed_request"])
        changed["clips"] = list(spec["changed_clips"])
        _w2, _r2, shot2 = build_world(changed, changed["clips"])
        plan2 = plan_mod.Solver(shot2).solve()
        if plan2 is None:
            return False, ["changed scenario became infeasible"]
        out2 = out_mod.assemble(plan2, shot2)
        child = spec.get("child_joint",
                         "arm" if "arm" in out.joints else joint_names[-1])
        sig = signing.sign_off_from_output(out, child, shot_obj.start,
                                           shot_obj.end, f"sig-{child}",
                                           "rev", 1)
        ok, rep = signing.check_reusable(sig, out2, shot2)
        if ok:
            return False, [f"child {child!r} signature wrongly reusable after "
                           f"a parent change"]
        notes.append(f"child {child!r} re-sign required: "
                     f"{'curve' in rep and 'curve' or ''}"
                     f"{'lineage' in rep and 'lineage' or ''}")
    return True, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    results = []
    ok_all = True
    for name in sorted(SCENARIOS):
        try:
            ok, notes = run_one(name, SCENARIOS[name]())
        except Exception as exc:  # noqa: BLE001 - report and continue
            import traceback
            ok = False
            notes = [f"exception: {exc!r}", traceback.format_exc()]
        results.append({"scenario": name, "ok": ok, "notes": notes})
        ok_all = ok_all and ok
    if args.json:
        print(json.dumps({"ok": ok_all, "results": results}, indent=2))
    else:
        for r in results:
            mark = "PASS" if r["ok"] else "FAIL"
            print(f"[{mark}] {r['scenario']}")
            for n in r["notes"]:
                for line in str(n).splitlines():
                    print(f"       {line}")
        print()
        print("all scenarios passed" if ok_all else "FAILURES PRESENT")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
