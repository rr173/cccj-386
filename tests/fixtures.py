"""Exact helpers for building shot requests in planner tests.

Everything here writes polynomial coefficients in the *screen* frame and
converts to authored Bézier form, so a fixture that must join does so exactly.
"""

from fractions import Fraction

from anim import material, plan as plan_mod
from anim.rational import json_num

from helpers import _bezier_segment


def joint(name, parent=None):
    return {"name": name, "parent": parent}


def clip(clip_id, start, end, powers, joints, props=None):
    """``powers``: joint -> {index: (xcoeffs, ycoeffs)}; segments split evenly."""
    axis = Fraction(end) - Fraction(start)
    segs = []
    for j, by_idx in powers.items():
        n = len(by_idx)
        for k in sorted(by_idx):
            t0 = Fraction(start) + axis * Fraction(k, n)
            t1 = Fraction(start) + axis * Fraction(k + 1, n)
            xs, ys = by_idx[k]
            segs.append(_bezier_segment(f"{clip_id}-{j}-{k}", j, t0, t1,
                                        [Fraction(str(c)) for c in xs],
                                        [Fraction(str(c)) for c in ys]))
    return material.load_clip({
        "clip_id": clip_id,
        "start": json_num(Fraction(start)), "end": json_num(Fraction(end)),
        "joints": joints, "segments": segs, "props": props or [],
    })


def candidate(number, out_id, in_id, overlap, junction, out_retimes=None,
              in_retimes=None, out_reps=None, in_reps=None):
    return {
        "candidate": number,
        "out": {"clip": out_id,
                "retimes": out_retimes or [{"stretch": "1", "offset": "0"}],
                "replacements": out_reps or {}},
        "in": {"clip": in_id,
               "retimes": in_retimes or [{"stretch": "1", "offset": "0"}],
               "replacements": in_reps or {}},
        "overlap": [json_num(Fraction(overlap[0])), json_num(Fraction(overlap[1]))],
        "junction": json_num(Fraction(junction)),
    }


def shot(*, start, end, candidates, props=None, shot_id="S"):
    return {"shot": {"id": shot_id, "start": json_num(Fraction(start)),
                     "end": json_num(Fraction(end)),
                     "props": props or []},
            "candidates": list(candidates)}


def replacement(rep_id, joint_name, t0, t1, xcoeffs, ycoeffs):
    """A decoded :class:`Replacement`, ready for ``request["replacements"]``."""
    from anim.candidates import load_replacement
    seg = _bezier_segment(rep_id, joint_name, Fraction(t0), Fraction(t1),
                          [Fraction(str(c)) for c in xcoeffs],
                          [Fraction(str(c)) for c in ycoeffs])
    return load_replacement({"id": rep_id, "joint": joint_name,
                             "t0": seg["t0"], "t1": seg["t1"],
                             "control": seg["control"]})


def prop(pid, joint_name, box, t_from, t_to):
    return {"id": pid, "joint": joint_name,
            "box": [json_num(Fraction(c)) for c in box],
            "from": json_num(Fraction(t_from)), "to": json_num(Fraction(t_to))}


def solve(request, clips):
    """Build a shot and solve it; returns (plan, solver, shot)."""
    reps = {}
    for spec in request.get("replacements", []):
        rep = spec if hasattr(spec, "rep_id") else material.load_replacement(spec)
        reps[rep.rep_id] = rep
    sh = plan_mod.load_shot(request, clips, reps)
    solver = plan_mod.Solver(sh)
    return solver.solve(), solver, sh
