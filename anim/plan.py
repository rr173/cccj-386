"""Shot assembly: choose a chain of junctions and their retimings, exactly.

Timeline model
--------------
The shot is a closed interval ``[start, end]``.  A *plan* is an alternating
chain

    start = j_-1 < j_0 < ... < j_{m-1} < j_m = end

with candidate ``c_k`` at junction ``j_k``, handing over from
``c_k.out_clip`` to ``c_k.in_clip``.  Consecutive candidates share a placement:
``c_k.in_clip`` and ``c_{k+1}.out_clip`` are the same clip.  Placement ``P_k``
(``= c_{k-1}.in_clip = c_k.out_clip``) drives the contiguous span
``[j_{k-1}, j_k]``.

One placement, one retiming
---------------------------
A placement is shared by its two neighbouring candidates, so both sides must
agree on a single :class:`Spec` (retiming + replacements).  That is exactly the
brief's rule that at a shared overlap no joint may be given two different
outputs; here it is structural.  The assembled curves are verified again, and
the two candidates' output over the overlap is compared exactly.

Retiming
--------
``local(t) = offset + stretch * t`` with ``stretch > 0``.  ``stretch == 1`` is
the authored speed; a retiming costs ``|stretch - 1|``.

Objective
---------
Lexicographic: (1) fewest replaced source segments, (2) smallest total
``|stretch - 1|``, (3) ascending candidate numbers and replacement segment ids.
(1) and (2) are additive over placements, so a memoised DAG search gives the
exact optimum; (3) is resolved by greedily taking, at every step, the
smallest-tiebreak successor that still admits an optimal completion -- the
standard exact construction of a lexicographically smallest optimal path.
"""

from fractions import Fraction

from . import candidates as K
from . import props as PR
from .failures import Failure, PlanError
from .material import Prop
from .placed import Retime
from .rational import json_num, to_frac


# ----------------------------------------------------------------- specs


class Spec:
    __slots__ = ("stretch", "offset", "reps", "_key")

    def __init__(self, stretch, offset, reps):
        self.stretch = Fraction(stretch)
        self.offset = Fraction(offset)
        self.reps = {j: r for j, r in reps.items() if r is not None}
        self._key = (self.stretch, self.offset,
                     tuple(sorted(self.reps.items())))

    @property
    def key(self):
        return self._key

    def retime(self, junction):
        """The affine map ``local(t) = offset + stretch*t`` for this placement.

        ``junction`` is carried along only so that reports and signatures can
        quote the local image of the handover.
        """
        return Retime(self.offset, self.stretch, junction)

    def dev(self):
        return abs(self.stretch - 1)

    def tiebreak(self):
        """Ascending replacement-segment order for the third objective."""
        return tuple(sorted(self.reps.values()))

    def __eq__(self, other):
        return isinstance(other, Spec) and other._key == self._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        return (f"Spec(stretch={self.stretch}, offset={self.offset}, "
                f"reps={sorted(self.reps.items())})")


class Candidate:
    __slots__ = ("number", "raw", "out_clip", "in_clip", "o0", "o1",
                 "junction", "out_specs", "in_specs")

    def __init__(self, number, raw, out_clip, in_clip, o0, o1, junction,
                 out_specs, in_specs):
        self.number = number
        self.raw = raw
        self.out_clip = out_clip
        self.in_clip = in_clip
        self.o0 = o0
        self.o1 = o1
        self.junction = junction
        self.out_specs = out_specs
        self.in_specs = in_specs

    def __repr__(self):
        return (f"Candidate({self.number}: {self.out_clip.clip_id}"
                f"->{self.in_clip.clip_id} @ {self.junction})")


def decode_specs(number, side, junction, replacements):
    pairs = []
    for idx, rt in enumerate(side["retimes"]):
        stretch = to_frac(rt["stretch"], "retime.stretch")
        if stretch <= 0:
            raise PlanError(
                f"candidate {number}: retime {idx} stretch must be positive")
        if "offset" in rt:
            offset = to_frac(rt["offset"], "retime.offset")
        elif "anchor" in rt:
            offset = to_frac(rt["anchor"], "retime.anchor") - stretch * junction
        else:
            raise PlanError(
                f"candidate {number}: retime {idx} needs 'offset' or 'anchor'")
        pairs.append((stretch, offset))
    rep_sets = side.get("replacements") or {}
    joints = sorted(rep_sets)
    for joint, ids in rep_sets.items():
        for rid in ids:
            if rid not in replacements:
                raise PlanError(
                    f"candidate {number}: unknown replacement {rid!r}")
            if replacements[rid].joint != joint:
                raise PlanError(
                    f"candidate {number}: replacement {rid!r} belongs to "
                    f"{replacements[rid].joint!r}, not {joint!r}")
    combos = 1
    for j in joints:
        combos *= 1 + len(rep_sets[j])
    if combos > 4096:
        raise PlanError(
            f"candidate {number}: {combos} replacement combinations")
    specs = []

    def walk(i, acc):
        if i == len(joints):
            for stretch, offset in pairs:
                specs.append(Spec(stretch, offset, dict(acc)))
            return
        j = joints[i]
        acc[j] = None
        walk(i + 1, acc)
        for rid in rep_sets[j]:
            acc[j] = rid
            walk(i + 1, acc)
        acc[j] = None

    walk(0, {})
    specs.sort(key=lambda s: (s.dev(), len(s.reps), s.tiebreak(), s.key))
    return specs


# ------------------------------------------------------------------- shot


class Shot:
    __slots__ = ("shot_id", "start", "end", "props", "clips", "candidates",
                 "replacements")

    def __init__(self, shot_id, start, end, props, clips, candidates,
                 replacements):
        self.shot_id = shot_id
        self.start = start
        self.end = end
        self.props = props
        self.clips = clips
        self.candidates = candidates
        self.replacements = replacements


def load_shot(spec, clips, replacements):
    raw = spec["shot"]
    start = to_frac(raw["start"], "shot.start")
    end = to_frac(raw["end"], "shot.end")
    if end <= start:
        raise PlanError("shot.end must be after shot.start")
    props = []
    for p in raw.get("props", []):
        box = p["box"]
        if len(box) != 4:
            raise PlanError(
                f"prop {p['id']!r}: box must be [xmin,xmax,ymin,ymax]")
        props.append(Prop(p["id"], p["joint"],
                          to_frac(box[0], "prop.xmin"),
                          to_frac(box[1], "prop.xmax"),
                          to_frac(box[2], "prop.ymin"),
                          to_frac(box[3], "prop.ymax"),
                          to_frac(p["from"], "prop.from"),
                          to_frac(p["to"], "prop.to")))
    for p in props:
        if p.t0 < start or p.t1 > end:
            raise PlanError(f"prop {p.prop_id!r} lies outside the shot")
        if p.t1 <= p.t0:
            raise PlanError(f"prop {p.prop_id!r} has an empty required period")
    cands = []
    for c in spec["candidates"]:
        number = c["candidate"]
        if "out" not in c or "in" not in c:
            raise PlanError(f"candidate {number}: needs 'out' and 'in'")
        out_clip = clips.get(c["out"]["clip"])
        if out_clip is None:
            raise PlanError(
                f"candidate {number}: unknown outgoing clip "
                f"{c['out']['clip']!r}")
        in_clip = clips.get(c["in"]["clip"])
        if in_clip is None:
            raise PlanError(
                f"candidate {number}: unknown incoming clip "
                f"{c['in']['clip']!r}")
        o0 = to_frac(c["overlap"][0], "overlap.from")
        o1 = to_frac(c["overlap"][1], "overlap.to")
        junction = to_frac(c["junction"], "junction")
        if o0 > o1:
            raise PlanError(f"candidate {number}: inverted overlap")
        if not (o0 <= junction <= o1):
            raise PlanError(
                f"candidate {number}: junction {junction} outside overlap "
                f"[{o0},{o1}]")
        if o0 < start or o1 > end:
            raise PlanError(f"candidate {number}: overlap outside the shot")
        cands.append(Candidate(
            number, c, out_clip, in_clip, o0, o1, junction,
            decode_specs(number, c["out"], junction, replacements),
            decode_specs(number, c["in"], junction, replacements)))
    cands.sort(key=lambda c: (c.junction, c.number))
    return Shot(raw.get("id"), start, end, props, clips, cands, replacements)


# ---------------------------------------------------------------- helpers


def reps_for(clip, spec, replacements):
    return {j: replacements[rid] for j, rid in spec.reps.items()
            if j in clip.joints}


def replaced_count(clip, spec, replacements):
    n = 0
    for joint, rid in spec.reps.items():
        if joint not in clip.joints:
            continue
        rep = replacements[rid]
        n += sum(1 for s in clip.segments_of(joint) if rep.applies_to(s))
    return n


def spec_offered(spec, offered):
    """The retiming must be offered and every replacement must be allowed."""
    for other in offered:
        if other.stretch != spec.stretch or other.offset != spec.offset:
            continue
        for joint, rid in other.reps.items():
            if spec.reps.get(joint) != rid:
                break
        else:
            return True
    return False


def placement_value(clip, spec, replacements):
    return (replaced_count(clip, spec, replacements), spec.dev())


def _pieces(clip, spec, junction, replacements, lo, hi, joint):
    return K.screen_pieces(clip, joint, spec.retime(junction),
                           reps_for(clip, spec, replacements), lo, hi)


# ------------------------------------------------------- placement checks


def check_span(shot, clip, spec, junction, lo, hi, tag, failures):
    ok = True
    if hi < lo:
        return True
    for joint in clip.joints_in_order():
        try:
            pieces, gaps = _pieces(clip, spec, junction, shot.replacements,
                                   lo, hi, joint)
        except Exception as exc:
            failures.append(Failure("coverage", joint, (lo, hi),
                                    {"tag": tag, "clip": clip.clip_id,
                                     "reason": str(exc)}))
            ok = False
            continue
        if gaps:
            failures.append(Failure("coverage", joint, (lo, hi),
                                    {"tag": tag, "clip": clip.clip_id,
                                     "gaps": _gaps_json(gaps)}))
            ok = False
    for prop in shot.props:
        a, b = max(prop.t0, lo), min(prop.t1, hi)
        if b < a:
            continue
        if prop.joint not in clip.joints:
            failures.append(Failure("coverage", prop.joint, (a, b),
                                    {"tag": tag, "prop": prop.prop_id,
                                     "reason": "joint absent from clip"}))
            ok = False
            continue
        try:
            pieces, gaps = _pieces(clip, spec, junction, shot.replacements,
                                   a, b, prop.joint)
        except Exception as exc:
            failures.append(Failure("coverage", prop.joint, (a, b),
                                    {"tag": tag, "prop": prop.prop_id,
                                     "reason": str(exc)}))
            ok = False
            continue
        if gaps:
            failures.append(Failure("coverage", prop.joint, (a, b),
                                    {"tag": tag, "prop": prop.prop_id}))
            ok = False
            continue
        for idx, sp in enumerate(pieces):
            for axis, bound, witness in PR.check_piece(
                    sp.piece, prop.xmin, prop.xmax, prop.ymin, prop.ymax):
                failures.append(Failure(
                    "prop", prop.joint, (sp.piece.t0, sp.piece.t1),
                    {"tag": tag, "prop": prop.prop_id, "axis": axis,
                     "bound": bound, "witness": json_num(witness),
                     "required": [json_num(prop.t0), json_num(prop.t1)],
                     "clip": clip.clip_id, "piece": idx}))
                ok = False
    return ok


def check_junction(out_clip, out_spec, in_clip, in_spec, junction,
                   replacements, tag, failures):
    ok = True
    diff = K.hierarchy_difference(out_clip, in_clip)
    if diff is not None:
        failures.append(Failure("hierarchy", diff.get("joint"),
                                (junction, junction), {"tag": tag, **diff}))
        return False
    rt_out = out_spec.retime(junction)
    rt_in = in_spec.retime(junction)
    reps_out = reps_for(out_clip, out_spec, replacements)
    reps_in = reps_for(in_clip, in_spec, replacements)
    for joint in out_clip.joints_in_order():
        try:
            po, vo = K.screen_point(out_clip, joint, rt_out, reps_out, junction)
        except Exception as exc:
            failures.append(Failure("coverage", joint, (junction, junction),
                                    {"tag": tag, "side": "out",
                                     "reason": str(exc)}))
            ok = False
            continue
        try:
            pi, vi = K.screen_point(in_clip, joint, rt_in, reps_in, junction)
        except Exception as exc:
            failures.append(Failure("coverage", joint, (junction, junction),
                                    {"tag": tag, "side": "in",
                                     "reason": str(exc)}))
            ok = False
            continue
        if po != pi:
            failures.append(Failure(
                "position", joint, (junction, junction),
                {"tag": tag, "out": [json_num(po[0]), json_num(po[1])],
                 "in": [json_num(pi[0]), json_num(pi[1])]}))
            ok = False
        if vo != vi:
            failures.append(Failure(
                "velocity", joint, (junction, junction),
                {"tag": tag,
                 "out_velocity": [json_num(vo[0]), json_num(vo[1])],
                 "in_velocity": [json_num(vi[0]), json_num(vi[1])],
                 "out_stretch": json_num(out_spec.stretch),
                 "in_stretch": json_num(in_spec.stretch)}))
            ok = False
    return ok


def _gaps_json(gaps):
    out = []
    for g in gaps:
        if isinstance(g, tuple):
            out.append([str(x) for x in g])
        else:
            out.append(str(g))
    return out


# ------------------------------------------------------------------ plan


class Step:
    __slots__ = ("cand", "in_spec", "out_spec")

    def __init__(self, cand, in_spec, out_spec):
        self.cand = cand
        self.in_spec = in_spec
        self.out_spec = out_spec

    def to_json(self):
        return {
            "candidate": self.cand.number,
            "junction": json_num(self.cand.junction),
            "overlap": [json_num(self.cand.o0), json_num(self.cand.o1)],
            "out": {
                "clip": self.cand.out_clip.clip_id,
                "retiming": self.out_spec.retime(
                    self.cand.junction).to_json(),
                "replacements": dict(sorted(self.out_spec.reps.items())),
            },
            "in": {
                "clip": self.cand.in_clip.clip_id,
                "retiming": self.in_spec.retime(self.cand.junction).to_json(),
                "replacements": dict(sorted(self.in_spec.reps.items())),
            },
        }


class Plan:
    def __init__(self, steps, value):
        self.steps = steps
        self.value = value

    def placements(self, shot):
        """[(clip, spec, junction_anchor, span_lo, span_hi)] in order."""
        out = []
        prev_j = shot.start
        # placement before the first junction
        out.append((self.steps[0].cand.out_clip, self.steps[0].out_spec,
                    self.steps[0].cand.junction, prev_j,
                    self.steps[0].cand.junction))
        for i, step in enumerate(self.steps):
            lo = step.cand.junction
            hi = (self.steps[i + 1].cand.junction
                  if i + 1 < len(self.steps) else shot.end)
            out.append((step.cand.in_clip, step.in_spec, lo, lo, hi))
        return out

    def to_json(self):
        return {
            "status": "ok",
            "objectives": {
                "replaced_source_segments": self.value[0],
                "total_abs_stretch_deviation": json_num(self.value[1]),
            },
            "junctions": [s.to_json() for s in self.steps],
        }

    def __repr__(self):
        return f"Plan({[s.cand.number for s in self.steps]}, {self.value})"


# ---------------------------------------------------------------- solver


class Solver:
    """Memoised DAG search over ``(candidate, incoming spec)`` states."""

    def __init__(self, shot):
        self.shot = shot
        self.failures = []
        self._memo = {}       # state key -> (value, [successors])
        self._busy = set()

    # ------------------------------------------------------- state
    @staticmethod
    def _state(cand_idx, spec):
        return (cand_idx, spec.key)

    def _note(self, weight, failures):
        for f in failures:
            self.failures.append((weight, f))

    def _transition_ok(self, cand, spec, nxt, s2, failures):
        shot = self.shot
        if nxt.o0 < cand.junction:
            failures.append(Failure(
                "overlap", None, (nxt.o0, nxt.o1),
                {"reason": "overlap begins before the previous junction",
                 "previous_junction": json_num(cand.junction)}))
            return False
        if cand.o1 > nxt.junction:
            failures.append(Failure(
                "overlap", None, (cand.o0, cand.o1),
                {"reason": "overlap ends after the next junction",
                 "next_junction": json_num(nxt.junction)}))
            return False
        if not spec_offered(spec, nxt.out_specs):
            failures.append(Failure(
                "overlap_output", None, (nxt.o0, nxt.o1),
                {"reason": "the two candidates offer no common retiming for "
                           "the placement they share",
                 "shared_clip": cand.in_clip.clip_id,
                 "carried_stretch": json_num(spec.stretch),
                 "offered_stretches": [json_num(s.stretch)
                                       for s in nxt.out_specs]}))
            return False
        if not check_span(shot, cand.in_clip, spec, cand.junction,
                          cand.junction, nxt.junction, "Pmid", failures):
            return False
        return check_junction(cand.in_clip, spec, nxt.in_clip, s2,
                              nxt.junction, shot.replacements, "Jmid", failures)

    def suffix(self, cand_idx, spec):
        """(value, successors) of the placements from junction ``cand_idx`` on.

        ``spec`` is the spec of the placement starting at that junction (the
        candidate's incoming clip).  ``successors`` lists, for every optimal
        completion, ``(tiebreak_key, nxt_idx or None, nxt_spec or None)``.
        """
        key = self._state(cand_idx, spec)
        if key in self._memo:
            return self._memo[key]
        if key in self._busy:
            raise PlanError("candidate cycle detected")
        self._busy.add(key)
        shot = self.shot
        cand = shot.candidates[cand_idx]
        own = placement_value(cand.in_clip, spec, shot.replacements)
        best = None
        successors = []   # (tiebreak key, next candidate index, next spec)
        # END of the plan: this placement runs to the end of the shot.
        if cand.junction < shot.end:
            fails = []
            if check_span(shot, cand.in_clip, spec, cand.junction,
                          cand.junction, shot.end, "Plast", fails):
                best = own
                successors.append(((1,), None, None))
            else:
                self._note(own[1], fails)
        for nxt_idx, nxt in enumerate(shot.candidates):
            if nxt.junction <= cand.junction:
                continue
            if nxt.out_clip.clip_id != cand.in_clip.clip_id:
                continue
            for s2 in nxt.in_specs:
                fails = []
                if not self._transition_ok(cand, spec, nxt, s2, fails):
                    self._note(own[1] + s2.dev(), fails)
                    continue
                sub = self.suffix(nxt_idx, s2)
                if sub is None:
                    continue
                total = (own[0] + sub[0][0], own[1] + sub[0][1])
                tie = (0, nxt.number, s2.tiebreak())
                if best is None or total < best:
                    best = total
                    successors = [(tie, nxt_idx, s2)]
                elif total == best:
                    successors.append((tie, nxt_idx, s2))
        self._busy.discard(key)
        result = (best, successors) if best is not None else None
        self._memo[key] = result
        return result

    def final_report(self):
        """Representative failures for the infeasible response.

        De-duplicated by ``(category, joint, period)`` -- so one class of
        violation is reported once per place it occurs -- then ordered by
        time, joint and category, and capped so that a pathological request
        cannot return an unbounded document.  When the same failure was seen
        under several candidate choices the smallest blocking cost is kept,
        which is the most informative one (it is closest to being legal).
        """
        seen = {}
        for weight, failure in self.failures:
            key = (failure.category, failure.joint, failure.period)
            if key not in seen or weight < seen[key][0]:
                seen[key] = (weight, failure)
        rows = [f for (_w, f) in seen.values()]
        rows.sort(key=lambda f: f.sort_key())
        return [f.to_json() for f in rows[:200]]

    def solve(self):
        shot = self.shot
        seeds = []
        for cand_idx, cand in enumerate(shot.candidates):
            if not (shot.start < cand.junction):
                continue
            for o in cand.out_specs:
                fails = []
                if not check_span(shot, cand.out_clip, o, cand.junction,
                                  shot.start, cand.junction, "P0", fails):
                    self._note(o.dev(), fails)
                    continue
                own = placement_value(cand.out_clip, o, shot.replacements)
                for s in cand.in_specs:
                    fails = []
                    if not check_junction(cand.out_clip, o, cand.in_clip, s,
                                          cand.junction, shot.replacements,
                                          "J0", fails):
                        self._note(own[1], fails)
                        continue
                    sub = self.suffix(cand_idx, s)
                    if sub is None:
                        continue
                    total = (own[0] + sub[0][0], own[1] + sub[0][1])
                    seeds.append((total, cand.number, o.tiebreak(),
                                  cand_idx, o, s, sub))
        if not seeds:
            return None
        best = min(s[0] for s in seeds)
        # third objective: ascending candidate/segment order, greedily
        seeds = [s for s in seeds if s[0] == best]
        chosen = self._lex_pick(seeds, lambda s: (s[1], s[2]))
        total, _, _, cand_idx, o, s, sub = chosen
        return self._build(total, cand_idx, o, s, sub)

    @staticmethod
    def _lex_pick(candidates, key):
        return min(candidates, key=key)

    def _build(self, total, cand_idx, out_spec, in_spec, sub):
        """Reconstruct the optimal plan.

        ``out_spec`` is the spec of the placement *before* the first junction
        (the seed candidate's outgoing clip); ``in_spec`` is the carried spec
        of the placement *after* it, which is shared with the next candidate.
        Each following step keeps the previous carried spec on its outgoing
        side, so a placement has exactly one spec on both sides.
        """
        shot = self.shot
        steps = [Step(shot.candidates[cand_idx], in_spec, out_spec)]
        carried = in_spec
        current = sub
        while current is not None:
            value, successors = current
            key, nxt_idx, s2 = self._lex_pick(successors, key=lambda t: t[0])
            if nxt_idx is None:
                break
            steps.append(Step(shot.candidates[nxt_idx], s2, carried))
            carried = s2
            current = self._memo[self._state(nxt_idx, s2)]
        return Plan(steps, total)

