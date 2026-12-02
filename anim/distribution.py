"""Distribution clearance for assembled shots.

This module builds the rights-clearing flow on top of the exact stitcher:

1. A *material version* is an immutable, content-addressed registration of one
   original clip segment (``kind="original"``) or one replacement segment
   (``kind="replacement"``).  Its identity is the tuple
   ``(kind, clip_id?, segment_no, joint, t0, t1, four Bezier controls)`` with
   every rational compared by exact numeric value.  Re-registering identical
   content returns the same version id; a new content revision under the same
   segment number gets a fresh version id.

2. A *distribution package* carries a unique id, a region and a half-open
   release date range ``[from, to)`` plus independently numbered shot entries,
   each containing one of the existing shot requests.  Submission solves every
   entry with the existing exact solver and **freezes** the chosen delivery
   curve (plan + assembled output) together with the exact shot-timeline usage
   of every source material.

3. Usage is measured as the length of the union of shot-time intervals during
   which a source actually enters the delivered curve.  Overlapping uses of the
   same version inside one entry (a root ancestor feeding several joints,
   repeated placements) count once; amounts add across entries and packages.
   Materials that the optimal plan does not select (e.g. a segment replaced by
   a replacement) are not counted.

4. A *license* has a unique id, covers a set of version ids, one or more
   regions, a half-open validity range and one shared shot-duration quota for
   all covered versions.  A package's total demand for one version is one row
   and must be carried by exactly one license; a package is accepted only when
   the whole set of pending packages has a joint feasible assignment (the new
   request may reshuffle the licenses of older pending packages).  The adopted
   assignment is the lexicographically smallest license-id vector after sorting
   demand rows by version id (then occupancy order).

5. Acceptance reserves quota atomically for the whole package.  Claiming a
   package delivers the frozen curves with per-material amounts and license
   ids and turns the reservation into a permanent deduction.  Withdrawing a
   license keeps claimed packages and their deductions, then walks pending
   packages in successful-occupancy order, keeping a package only when it can
   still be jointly cleared with the packages retained so far; the rest are
   cancelled and their reservations released.

All state lives in :class:`DistributionStore`, guarded by one re-entrant lock
so concurrent HTTP operations are linearizable, and is persisted atomically as
JSON (rationals as exact ``"p/q"`` strings) so a server restart restores every
package and can re-serve the frozen deliveries of claimed packages.
"""

import json
import os
import re
import threading
from datetime import date
from fractions import Fraction

from . import candidates as K
from . import material as material_mod
from . import output as out_mod
from . import plan as plan_mod
from . import polyexact as P
from .rational import json_num, to_frac

ZERO = Fraction(0)

DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")

KIND_ALIASES = {
    "original": "original", "segment": "original",
    "original_segment": "original", "clip_segment": "original",
    "source": "original", "原段": "original", "原片段": "original",
    "replacement": "replacement", "replace": "replacement",
    "replacement_segment": "replacement", "replacing": "replacement",
    "替换段": "replacement", "替换": "replacement",
}


class DistError(Exception):
    """An HTTP-facing distribution error with a status code."""

    def __init__(self, status, message, detail=None):
        self.status = status
        self.message = message
        self.detail = detail or {}
        super().__init__(message)


# ---------------------------------------------------------------- dates


def parse_day(value, what="date"):
    """Parse a strict ``YYYY-MM-DD`` day into a :class:`date`."""
    if isinstance(value, date) and not isinstance(value, type):
        return value
    if not isinstance(value, str) or not DATE_RE.match(value):
        raise DistError(400, f"{what} must be a YYYY-MM-DD date string, got {value!r}")
    try:
        y, m, d = (int(x) for x in DATE_RE.match(value).groups())
        return date(y, m, d)
    except ValueError as exc:
        raise DistError(400, f"{what} is not a valid calendar date: {value!r}") from exc


def day_ord(value):
    return parse_day(value).toordinal()


def release_fits(release_from, release_to, valid_from, valid_to):
    """Half-open interval containment.

    Both the release window and the license validity window are treated as
    half-open day intervals ``[start, end)`` (a license ``[vf, vt)`` is valid
    on days ``vf .. vt-1``).  Every release day must lie in the validity
    window; endpoint comparison is exact.
    """
    return (day_ord(release_from) >= day_ord(valid_from)
            and day_ord(release_to) <= day_ord(valid_to))


# ------------------------------------------------------- material keys


def normalize_kind(raw):
    if not isinstance(raw, str):
        raise DistError(400, "material descriptor needs 'kind'")
    kind = KIND_ALIASES.get(raw.strip().lower())
    if kind is None:
        raise DistError(
            400, f"unknown material kind {raw!r}; expected 'original' or "
                 "'replacement'")
    return kind


def make_key(kind, clip, segment, joint, t0, t1, controls):
    """Build the hashable identity tuple of a material version."""
    return (kind,
            (str(clip) if clip is not None and str(clip) != "" else None),
            str(segment), str(joint),
            Fraction(t0), Fraction(t1),
            tuple((Fraction(x), Fraction(y)) for x, y in controls))


def key_to_json(k):
    kind, clip, segment, joint, t0, t1, controls = k
    return {
        "kind": kind,
        "clip": clip,
        "segment": segment,
        "joint": joint,
        "t0": json_num(t0),
        "t1": json_num(t1),
        "control": [[json_num(x), json_num(y)] for x, y in controls],
    }


def key_string(k):
    return json.dumps(key_to_json(k), sort_keys=True, separators=(",", ":"))


def parse_descriptor(spec):
    """Parse a registration descriptor into its identity key tuple."""
    if not isinstance(spec, dict):
        raise DistError(400, "material descriptor must be a JSON object")
    kind = normalize_kind(spec.get("kind"))
    clip = spec.get("clip", spec.get("clip_id", spec.get("fragment")))
    if clip is not None and str(clip).strip() == "":
        clip = None
    segment = spec.get("segment", spec.get("segment_no",
                                           spec.get("seg", spec.get("segment_id"))))
    if segment is None or str(segment).strip() == "":
        raise DistError(
            400, f"material {kind!r} descriptor needs 'segment' (段号)")
    joint = spec.get("joint")
    if joint is None or str(joint).strip() == "":
        raise DistError(400, "material descriptor needs 'joint' (关节)")
    try:
        t0 = to_frac(spec["t0"], "material.t0")
        t1 = to_frac(spec["t1"], "material.t1")
    except KeyError as exc:
        raise DistError(400, f"material descriptor misses {exc.args[0]}") from None
    if t1 <= t0:
        raise DistError(400, "material time range must satisfy t1 > t0")
    ctrl = spec.get("control", spec.get("controls"))
    if not isinstance(ctrl, list) or len(ctrl) != 4:
        raise DistError(400, "material descriptor needs exactly four control points")
    controls = []
    for i, pt in enumerate(ctrl):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise DistError(400, f"control point {i} must be [x, y]")
        try:
            controls.append((to_frac(pt[0], f"control[{i}].x"),
                             to_frac(pt[1], f"control[{i}].y")))
        except ValueError as exc:
            raise DistError(400, str(exc)) from exc
    if kind == "original" and clip is None:
        raise DistError(
            400, "an original segment must name its owning 'clip' (原段所属片段号)")
    return make_key(kind, clip, segment, joint, t0, t1, controls)


def bezier_controls_from_piece(piece):
    """Recover the four exact Bezier controls of a power-basis cubic piece.

    Inversion of the Bernstein->power change of basis is exact with rationals:
    ``c1 = c0 + h*p'(t0)/3`` and ``c2 = c3 - h*p'(t1)/3``.
    """
    t0, t1 = piece.t0, piece.t1
    h = t1 - t0

    def axis(poly):
        c0 = P.evaluate(poly, t0)
        c3 = P.evaluate(poly, t1)
        d0 = P.evaluate(P.deriv(poly), t0)
        d1 = P.evaluate(P.deriv(poly), t1)
        return (c0, c0 + h * d0 / 3, c3 - h * d1 / 3, c3)

    xs = axis(piece.x)
    ys = axis(piece.y)
    return tuple(zip(xs, ys))


# ------------------------------------------------------- shot analysis


def solve_shot(request):
    """Solve one entry's shot request exactly.

    Returns ``(delivery_body, plan, shot)`` on success or
    ``(None, failures_json, None)`` when no legal plan exists.  Malformed
    requests raise :class:`DistError` (HTTP 400).
    """
    if not isinstance(request, dict):
        raise DistError(400, "shot entry request must be a JSON object")
    if "clips" not in request or "shot" not in request:
        raise DistError(400, "shot request needs 'clips' and 'shot'")
    try:
        replacements = {}
        for spec in request.get("replacements", []):
            rep = material_mod.load_replacement(spec)
            replacements[rep.rep_id] = rep
        clips = material_mod.load_clips(request["clips"])
        shot = plan_mod.load_shot(request, clips, replacements)
        solver = plan_mod.Solver(shot)
        plan = solver.solve()
        if plan is None:
            return None, solver.final_report(), shot
        assembled = out_mod.assemble(plan, shot)
        problems = list(assembled.failures)
        problems += out_mod.verify_overlaps(plan, shot)
        problems += out_mod.verify_continuity(plan, shot, assembled)
        if problems:
            raise DistError(
                500, "frozen shot failed exact verification",
                {"failures": [f.to_json() for f in problems]})
        body = plan.to_json()
        body["output"] = assembled.to_json()
        return body, plan, shot
    except DistError:
        raise
    except (material_mod.MaterialError, plan_mod.PlanError, ValueError,
            KeyError) as exc:
        raise DistError(400, f"invalid shot request: {exc}") from exc


def merge_intervals(intervals):
    """Union of half-open rational intervals; touching intervals merge."""
    if not intervals:
        return []
    ordered = sorted((Fraction(a), Fraction(b)) for a, b in intervals)
    merged = [list(ordered[0])]
    for a, b in ordered[1:]:
        if a <= merged[-1][1]:
            if b > merged[-1][1]:
                merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def _source_key(sid, clip, replacements):
    """Identity key of the source id driving a placement."""
    if sid in replacements:
        rep = replacements[sid]
        return make_key("replacement", None, rep.rep_id, rep.joint,
                        rep.t0, rep.t1, bezier_controls_from_piece(rep.piece))
    seg = next((s for s in clip.segments if s.seg_id == sid), None)
    if seg is None:
        raise DistError(
            500, f"lineage source {sid!r} is not a segment of clip "
                 f"{clip.clip_id!r} and not a known replacement")
    return make_key("original", clip.clip_id, seg.seg_id, seg.joint,
                     seg.t0, seg.t1, bezier_controls_from_piece(seg.curve.pieces[0]))


def extract_usage(plan, shot):
    """Collect per-material shot-timeline usage from the chosen plan.

    Walks the same placements the assembler uses (their spans partition the
    shot timeline at the junctions) and reads every composed piece's source
    lineage, so an ancestor segment reused by several joints is merged into one
    union interval per material key.

    Returns a list of ``{key, key_string, sources, intervals, amount}``.
    """
    acc = {}
    for clip, spec, junction, lo, hi in plan.placements(shot):
        retime = spec.retime(junction)
        reps = plan_mod.reps_for(clip, spec, shot.replacements)
        for joint in clip.joints_in_order():
            pieces, gaps = K.screen_pieces(
                clip, joint, retime, reps, lo, hi)
            if gaps:
                raise DistError(
                    500, f"solved shot has coverage gaps for {joint!r}",
                    {"gaps": [[str(x) for x in g] if isinstance(g, tuple)
                              else str(g) for g in gaps]})
            for sp in pieces:
                a, b = sp.piece.t0, sp.piece.t1
                for _chain_joint, sid in sp.sources.items():
                    key = _source_key(sid, clip, shot.replacements)
                    ks = key_string(key)
                    row = acc.get(ks)
                    if row is None:
                        row = {"key": key, "intervals": [], "sources": []}
                        acc[ks] = row
                    row["intervals"].append((a, b))
                    if sid not in row["sources"]:
                        row["sources"].append(sid)
    rows = []
    for ks, row in acc.items():
        iv = merge_intervals(row["intervals"])
        amount = sum((b - a for a, b in iv), ZERO)
        rows.append({"key": row["key"], "key_string": ks,
                     "sources": row["sources"], "intervals": iv,
                     "amount": amount})
    rows.sort(key=lambda r: key_string(r["key"]))
    return rows


# ------------------------------------------------------- allocation solver


def _amount_of(row):
    v = row["amount"]
    return v if isinstance(v, Fraction) else to_frac(v, "usage.amount")


def _quota_of(lic):
    v = lic["quota"]
    return v if isinstance(v, Fraction) else to_frac(v, "license.quota")


def _committed_of(committed, lid):
    v = committed.get(lid, ZERO)
    return v if isinstance(v, Fraction) else to_frac(v, "committed")


def eligible(row, lic):
    """Whether license ``lic`` can carry demand row ``row``."""
    if lic.get("revoked"):
        return False
    if row["version_id"] not in lic.get("versions", []):
        return False
    if row["region"] not in lic.get("regions", []):
        return False
    return release_fits(row["rf"], row["rt"],
                        lic["valid_from"], lic["valid_to"])


def find_assignment(rows, licenses, committed=None, preloads=None):
    """Exact feasibility assignment for demand ``rows``.

    Each row (one package's total demand for one version, one indivisible
    amount) must be assigned to one eligible license; a license's shared quota
    may be consumed by several rows.  Returns ``{row_id: license_id}`` or
    ``None``.  Search is exact rational backtracking with minimum-remaining
    -values ordering and a failed-state memo.
    """
    committed = committed or {}
    preloads = preloads or {}
    if not rows:
        return {}
    lids = sorted(licenses)
    base_cap = {}
    for lid in lids:
        already = _committed_of(committed, lid) + _committed_of(preloads, lid)
        cap = _quota_of(licenses[lid]) - already
        if cap < 0:
            return None
        base_cap[lid] = cap

    opts_by_rid = {}
    for row in rows:
        w = _amount_of(row)
        opts = [lid for lid in lids
                if eligible(row, licenses[lid]) and base_cap[lid] >= w]
        if not opts:
            return None
        opts_by_rid[row["rid"]] = opts
    row_by_id = {row["rid"]: row for row in rows}
    assigns = {}
    failed = set()

    def dfs(remaining, loads):
        if not remaining:
            return True
        state_key = (tuple(sorted(remaining)),
                     tuple(loads[lid] for lid in lids))
        if state_key in failed:
            return False
        pick = None
        pick_opts = None
        for rid in remaining:
            w = _amount_of(row_by_id[rid])
            opts = [lid for lid in opts_by_rid[rid]
                    if loads[lid] + w <= base_cap[lid]]
            if not opts:
                failed.add(state_key)
                return False
            if pick_opts is None or len(opts) < len(pick_opts):
                pick, pick_opts = rid, opts
                if len(opts) == 1:
                    break
        w = _amount_of(row_by_id[pick])
        for lid in pick_opts:  # lids are sorted -> deterministic
            loads[lid] += w
            assigns[pick] = lid
            if dfs(remaining - {pick}, loads):
                return True
            del assigns[pick]
            loads[lid] -= w
        failed.add(state_key)
        return False

    loads = {lid: ZERO for lid in lids}
    if dfs(frozenset(row["rid"] for row in rows), loads):
        return dict(assigns)
    return None


def lex_min_allocation(ordered_rows, licenses, committed=None):
    """Lexicographically smallest license-id vector.

    ``ordered_rows`` are already sorted by the mandated key (version id, then
    occupancy order).  For each row in turn, try license ids in ascending
    lexicographic order and keep the first one for which the remaining rows
    still have a feasible assignment.  Returns ``{row_id: license_id}`` or
    ``None`` when no joint allocation exists.
    """
    if not ordered_rows:
        return {}
    lids = sorted(licenses)
    fixed = {}
    used = {lid: ZERO for lid in lids}
    for idx, row in enumerate(ordered_rows):
        w = _amount_of(row)
        chosen = None
        suffix = ordered_rows[idx + 1:]
        for lid in lids:
            lic = licenses[lid]
            if not eligible(row, lic):
                continue
            headroom = _quota_of(lic) - _committed_of(committed, lid) - used[lid]
            if headroom < w:
                continue
            fixed[row["rid"]] = lid
            used[lid] += w
            if find_assignment(suffix, licenses, committed, preloads=used) is not None:
                chosen = lid
                break
            used[lid] -= w
            del fixed[row["rid"]]
        if chosen is None:
            return None
    return fixed


# ------------------------------------------------------- semantic fingerprint


def _canon_scalar(x):
    if isinstance(x, bool):
        return ["b", x]
    if isinstance(x, int):
        return ["q", json_num(Fraction(x))]
    if isinstance(x, float):
        return ["q", json_num(Fraction(str(x)))]
    if isinstance(x, str):
        try:
            return ["q", json_num(Fraction(x))]
        except (ValueError, ZeroDivisionError):
            return ["s", x]
    if x is None:
        return ["n", None]
    return ["?", type(x).__name__]


def _canon_obj(x):
    if isinstance(x, dict):
        return ["d", sorted((str(k), _canon_obj(v)) for k, v in x.items())]
    if isinstance(x, (list, tuple)):
        return ["l", [_canon_obj(v) for v in x]]
    return _canon_scalar(x)


def request_fingerprint(body):
    """Stable content fingerprint that normalises rational spellings."""
    canon = json.dumps(_canon_obj(body), sort_keys=True,
                       separators=(",", ":"), ensure_ascii=False)
    import hashlib
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------- store


class DistributionStore:
    """Thread-safe persisted registry of versions, licenses and packages."""

    SCHEMA = 1

    def __init__(self, state_path=None):
        self.path = state_path
        self.lock = threading.RLock()
        self.op_seq = 0
        self.version_seq = 0
        self.versions = {}        # vid -> version record
        self.key_index = {}        # key_string -> vid
        self.licenses = {}         # lid -> license record
        self.packages = {}        # pid -> package record
        if self.path and os.path.exists(self.path):
            self._load()

    # -------------------------------------------------- persistence
    def _snapshot(self):
        return {"schema": self.SCHEMA,
                "op_seq": self.op_seq,
                "version_seq": self.version_seq,
                "versions": list(self.versions.values()),
                "key_index": dict(self.key_index),
                "licenses": list(self.licenses.values()),
                "packages": list(self.packages.values())}

    def _save(self):
        if not self.path:
            return
        data = json.dumps(self._snapshot(), ensure_ascii=False, indent=1,
                          sort_keys=False).encode("utf-8")
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        tmp = os.path.join(
            directory, f".{os.path.basename(self.path)}.tmp-"
                       f"{os.getpid()}-{threading.get_ident()}")
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def _load(self):
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
        except (json.JSONDecodeError, OSError) as exc:
            raise DistError(500, f"cannot read state file {self.path!r}: {exc}")
        self.op_seq = int(snap.get("op_seq", 0))
        self.version_seq = int(snap.get("version_seq", 0))
        self.versions = {v["version_id"]: v for v in snap.get("versions", [])}
        self.key_index = dict(snap.get("key_index", {}))
        self.licenses = {l["license_id"]: l for l in snap.get("licenses", [])}
        self.packages = {p["id"]: p for p in snap.get("packages", [])}

    # -------------------------------------------------- material versions
    def register(self, body):
        if isinstance(body, list):
            specs = body
        elif isinstance(body, dict) and isinstance(body.get("versions"), list):
            specs = body["versions"]
        elif isinstance(body, dict):
            specs = [body]
        else:
            raise DistError(400, "register body must be a descriptor, a list "
                                 "of descriptors, or {'versions': [...]}")
        if not specs:
            raise DistError(400, "at least one material descriptor is required")
        results = []
        with self.lock:
            for spec in specs:
                results.append(self._register_one(spec))
            self._save()
        return {"results": results}

    def _register_one(self, spec):
        key = parse_descriptor(spec)
        ks = key_string(key)
        existing = self.key_index.get(ks)
        if existing is not None:
            return {"version_id": existing, "duplicate": True,
                    "key": key_to_json(key)}
        self.version_seq += 1
        vid = f"MV-{self.version_seq:04d}"
        record = {"version_id": vid, "seq": self.version_seq,
                  "descriptor": key_to_json(key)}
        self.versions[vid] = record
        self.key_index[ks] = vid
        return {"version_id": vid, "duplicate": False,
                "key": key_to_json(key)}

    def list_versions(self):
        with self.lock:
            return {"versions": [dict(v) for v in
                                 sorted(self.versions.values(),
                                        key=lambda v: v["seq"])]}

    # -------------------------------------------------- licenses
    def create_license(self, body):
        if not isinstance(body, dict):
            raise DistError(400, "license body must be an object")
        lid = body.get("license_id") or body.get("id")
        if not isinstance(lid, str) or not lid.strip():
            raise DistError(400, "license needs a unique 'license_id'")
        lid = lid.strip()
        with self.lock:
            if lid in self.licenses:
                raise DistError(409, f"license {lid!r} already exists")
            vids = body.get("versions")
            if not isinstance(vids, list) or not vids:
                raise DistError(400, "license needs a non-empty 'versions' list")
            for vid in vids:
                if vid not in self.versions:
                    raise DistError(
                        400, f"license {lid!r} covers unknown material "
                             f"version {vid!r}; register it first")
            region = body.get("region")
            regions = body.get("regions")
            if regions is None:
                regions = [region] if isinstance(region, str) and region else None
            if not isinstance(regions, list) or not regions or \
                    not all(isinstance(r, str) and r for r in regions):
                raise DistError(400, "license needs 'region' (string) or "
                                     "non-empty 'regions' list")
            vf = parse_day(body.get("valid_from"), "license.valid_from")
            vt = parse_day(body.get("valid_to"), "license.valid_to")
            if vt <= vf:
                raise DistError(400, "license validity range must satisfy "
                                    "valid_to > valid_from (half-open)")
            try:
                quota = to_frac(body.get("quota"), "license.quota")
            except (KeyError, ValueError) as exc:
                raise DistError(400, f"license needs an exact rational 'quota'") from exc
            if quota <= 0:
                raise DistError(400, "license quota must be positive")
            self.op_seq += 1
            lic = {"license_id": lid, "versions": list(vids),
                   "regions": list(regions),
                   "valid_from": vf.isoformat(), "valid_to": vt.isoformat(),
                   "quota": json_num(quota), "revoked": False,
                   "created_seq": self.op_seq, "revoked_seq": None}
            self.licenses[lid] = lic
            self._save()
            return {"license": self.license_view(lid)}

    def license_view(self, lid):
        lic = dict(self.licenses[lid])
        comm, resv = self._loads_locked()
        q = _quota_of(lic)
        lic["balance"] = {
            "quota": json_num(q),
            "committed": json_num(comm[lid]),
            "reserved": json_num(resv[lid]),
            "available": json_num(q - comm[lid] - resv[lid]),
        }
        return lic

    def list_licenses(self):
        with self.lock:
            return {"licenses": [self.license_view(lid) for lid in
                                 sorted(self.licenses)]}

    def withdraw_license(self, body):
        if not isinstance(body, dict):
            raise DistError(400, "withdraw body must be an object")
        lid = body.get("license_id") or body.get("id")
        if not isinstance(lid, str) or not lid:
            raise DistError(400, "withdraw needs 'license_id'")
        with self.lock:
            if lid not in self.licenses:
                raise DistError(404, f"unknown license {lid!r}")
            lic = self.licenses[lid]
            if lic.get("revoked"):
                return {"status": "revoked", "idempotent": True,
                        "license_id": lid,
                        "pending": [p["id"] for p in self._pending_locked()],
                        "cancelled": [p["id"] for p in self.packages.values()
                                      if p["status"] == "cancelled"
                                      and (p.get("cancel") or {}).get("license_id") == lid]}
            self.op_seq += 1
            seq = self.op_seq
            lic["revoked"] = True
            lic["revoked_seq"] = seq
            committed, _reserved = self._loads_locked()
            active = {l: r for l, r in self.licenses.items()
                      if not r.get("revoked")}
            pending = self._pending_locked()
            retained_ids = []
            cancelled_rows = []
            for pkg in pending:
                trial = [p for p in pending if p["id"] in retained_ids] + [pkg]
                rows = self._rows_for(trial)
                if find_assignment(rows, active, committed) is not None:
                    retained_ids.append(pkg["id"])
                    continue
                pkg["status"] = "cancelled"
                pkg["cancel"] = {
                    "reason": "license_withdrawn", "license_id": lid,
                    "seq": seq, "order_seq": pkg["order_seq"],
                    "detail": "package cannot be jointly cleared with the "
                              "packages retained before it in occupancy order"}
                pkg["events"].append({"type": "cancelled", "seq": seq,
                                      "reason": "license_withdrawn",
                                      "license_id": lid})
                cancelled_rows.append({
                    "package_id": pkg["id"],
                    "order_seq": pkg["order_seq"],
                    "reason": "license_withdrawn",
                    "license_id": lid})
                pkg["assignment"] = {}
            retained = [self.packages[pid] for pid in retained_ids]
            allocation = lex_min_allocation(self._rows_for(retained, ordered=True),
                                            active, committed)
            if allocation is None:  # pragma: no cover - induction guarantees
                raise DistError(500, "withdrawal cascade left no feasible "
                                      "allocation for retained packages")
            for pkg in retained:
                pkg["assignment"] = {
                    d["version_id"]:
                        allocation[f'{pkg["id"]}::{d["version_id"]}']
                    for d in pkg["demands"]}
                pkg["events"].append({"type": "reallocated", "seq": seq,
                                      "reason": "license_withdrawn",
                                      "license_id": lid})
            self._save()
            return {"status": "withdrawn", "license_id": lid, "op_seq": seq,
                    "retained": [{"package_id": p["id"],
                                  "order_seq": p["order_seq"],
                                  "assignment": dict(p["assignment"])}
                                 for p in retained],
                    "cancelled": cancelled_rows,
                    "ledger": self._ledger_locked()}

    # -------------------------------------------------- packages
    def submit_package(self, body):
        if not isinstance(body, dict):
            raise DistError(400, "package request must be a JSON object")
        pid = body.get("id") or body.get("package_id")
        if not isinstance(pid, str) or not pid.strip():
            raise DistError(400, "package needs a unique 'id'")
        pid = pid.strip()
        region = body.get("region")
        if not isinstance(region, str) or not region.strip():
            raise DistError(400, "package needs 'region'")
        region = region.strip()
        rel = body.get("release")
        if not isinstance(rel, dict):
            raise DistError(400, "package needs 'release': {from, to}")
        rf_d = parse_day(rel.get("from", rel.get("start")), "release.from")
        rt_d = parse_day(rel.get("to", rel.get("end")), "release.to")
        if rt_d <= rf_d:
            raise DistError(400, "release range is half-open [from, to) and "
                                 "must have to > from")
        entries_spec = body.get("entries")
        if not isinstance(entries_spec, list) or not entries_spec:
            raise DistError(400, "package needs a non-empty 'entries' list")

        fingerprint = request_fingerprint(body)
        rf, rt = rf_d.isoformat(), rt_d.isoformat()

        with self.lock:
            existing = self.packages.get(pid)
            if existing is not None:
                if existing.get("fingerprint") == fingerprint:
                    return {"status": "accepted", "idempotent": True,
                            "package": self.package_view(existing),
                            "allocation": self._allocation_rows_locked(
                                [existing]),
                            "ledger": self._ledger_locked()}
                raise DistError(
                    409, f"package id {pid!r} was already used with a "
                         f"different request content",
                    {"package_id": pid, "existing_status": existing["status"],
                     "existing_fingerprint": existing.get("fingerprint"),
                     "request_fingerprint": fingerprint})

            entry_records = []
            composition_shots = []
            for idx, es in enumerate(entries_spec):
                if not isinstance(es, dict):
                    raise DistError(400, f"entry {idx} must be an object")
                eid = es.get("id") or es.get("entry_id") or f"entry-{idx + 1}"
                eid = str(eid)
                request = es.get("request", es.get("shot_request"))
                if request is None and ("clips" in es or "shot" in es):
                    request = es  # entry IS the shot request plus an id
                if request is None:
                    raise DistError(400, f"entry {eid!r} needs a 'request' "
                                         f"(the existing shot request)")
                delivery, plan, shot = solve_shot(request)
                if delivery is None:
                    composition_shots.append(
                        {"entry_id": eid,
                         "shot_id": (request.get("shot") or {}).get("id"),
                         "failures": plan})
                    continue
                usage_raw = extract_usage(plan, shot)
                shot_id = (request.get("shot") or {}).get("id")
                entry_records.append({
                    "entry_id": eid, "shot_id": shot_id,
                    "delivery": delivery, "usage_raw": usage_raw})

            if composition_shots:
                return {"status": "rejected",
                        "rejection": {"code": "shot_composition",
                                     "message": "one or more shots cannot be "
                                                "composed by the exact solver",
                                     "shots": composition_shots}}

            # match every used material to a registered version
            missing_by_key = {}
            for er in entry_records:
                for u in er["usage_raw"]:
                    vid = self.key_index.get(u["key_string"])
                    u["version_id"] = vid
                    if vid is None:
                        miss = missing_by_key.setdefault(
                            u["key_string"],
                            {"descriptor": key_to_json(u["key"]),
                             "sources": [], "used_in": []})
                        for sid in u["sources"]:
                            if sid not in miss["sources"]:
                                miss["sources"].append(sid)
                        miss["used_in"].append({
                            "entry_id": er["entry_id"],
                            "amount": json_num(u["amount"]),
                            "intervals": [[json_num(a), json_num(b)]
                                          for a, b in u["intervals"]]})
            if missing_by_key:
                missing = sorted(missing_by_key.values(),
                                 key=lambda m: json.dumps(
                                     m["descriptor"], sort_keys=True))
                return {"status": "rejected",
                        "rejection": {"code": "unregistered_materials",
                                       "message": "some materials actually used "
                                                  "by the shots have no "
                                                  "registered immutable version",
                                       "missing": missing}}

            # aggregate package demand per version (entries add)
            demand = {}
            for er in entry_records:
                for u in er["usage_raw"]:
                    vid = u["version_id"]
                    demand[vid] = demand.get(vid, ZERO) + u["amount"]
            demands = [{"version_id": vid, "amount": json_num(amt)}
                       for vid, amt in sorted(demand.items())]

            # The occupancy sequence is committed only once the whole package
            # has a feasible joint allocation, so a rejection leaves no trace.
            order_seq = self.op_seq + 1
            pkg = {
                "id": pid, "fingerprint": fingerprint, "region": region,
                "release": {"from": rf, "to": rt},
                "status": "pending", "order_seq": order_seq,
                "entries": [self._entry_json(er) for er in entry_records],
                "demands": demands, "assignment": {},
                "delivery_hash": self._delivery_hash(entry_records),
                "events": [{"type": "submitted", "seq": order_seq}],
                "cancel": None}

            pending = self._pending_locked() + [pkg]
            committed, _reserved = self._loads_locked()
            active = {l: r for l, r in self.licenses.items()
                      if not r.get("revoked")}
            # The canonical allocation is the lex-min license vector with
            # demand rows ordered by material version number (then occupancy
            # order for several packages using the same version).
            rows = self._rows_for(pending, ordered=True)
            allocation = lex_min_allocation(rows, active, committed)
            if allocation is None:
                return {"status": "rejected",
                        "rejection": {"code": "no_feasible_allocation",
                                      "message": "the registered licenses cannot "
                                                 "jointly cover all pending "
                                                 "packages' usage",
                                      "demands": self._demands_json(pending),
                                      "licenses": self._license_capacity_json(
                                          committed),
                                      "diagnostic": "no assignment of the demand "
                                                    "rows to eligible licenses "
                                                    "respects the shared quotas "
                                                    "and the region/date limits"}}
            for p in pending:
                p["assignment"] = {
                    d["version_id"]:
                        allocation[f'{p["id"]}::{d["version_id"]}']
                    for d in p["demands"]}
            self.op_seq = order_seq
            self.packages[pid] = pkg
            self._save()
            return {"status": "accepted", "idempotent": False,
                    "package": self.package_view(pkg),
                    "allocation": self._allocation_rows_locked(pending),
                    "ledger": self._ledger_locked()}

    @staticmethod
    def _usage_json_row(u):
        return {"version_id": u.get("version_id"),
                "key": key_to_json(u["key"]),
                "key_string": u["key_string"],
                "sources": list(u["sources"]),
                "intervals": [[json_num(a), json_num(b)]
                              for a, b in u["intervals"]],
                "amount": json_num(u["amount"])}

    @classmethod
    def _entry_json(cls, er):
        return {"entry_id": er["entry_id"], "shot_id": er["shot_id"],
                "delivery": er["delivery"],
                "usage": [cls._usage_json_row(u) for u in er["usage_raw"]]}

    @staticmethod
    def _delivery_hash(entry_records):
        import hashlib
        h = hashlib.sha256()
        for er in entry_records:
            h.update(json.dumps(er["delivery"], sort_keys=True,
                                separators=(",", ":")).encode("utf-8"))
            h.update(b"\0")
        return h.hexdigest()[:32]

    def list_packages(self):
        with self.lock:
            return {"packages": [{
                "id": p["id"], "status": p["status"],
                "region": p["region"], "release": dict(p["release"]),
                "order_seq": p["order_seq"],
                "entries": len(p["entries"]),
                "versions": [d["version_id"] for d in p["demands"]],
                "assignment": dict(p["assignment"]),
                "cancel": p.get("cancel")}
                for p in sorted(self.packages.values(),
                                key=lambda p: (p["order_seq"], p["id"]))]}

    def get_package(self, pid):
        with self.lock:
            pkg = self.packages.get(pid)
            if pkg is None:
                raise DistError(404, f"unknown package {pid!r}")
            return {"package": self.package_view(pkg)}

    def package_view(self, pkg):
        return dict(pkg)

    def claim_package(self, pid):
        with self.lock:
            pkg = self.packages.get(pid)
            if pkg is None:
                raise DistError(404, f"unknown package {pid!r}")
            if pkg["status"] == "cancelled":
                raise DistError(
                    409, f"package {pid!r} was cancelled and cannot be "
                         f"claimed; apply again with a new package id",
                    {"package_id": pid, "status": "cancelled",
                     "cancel": pkg.get("cancel")})
            if pkg["status"] == "claimed":
                return self._claim_receipt(pkg, already_claimed=True)
            self.op_seq += 1
            seq = self.op_seq
            pkg["status"] = "claimed"
            pkg["claimed_seq"] = seq
            pkg["events"].append({"type": "claimed", "seq": seq})
            # Deduction is derived from claimed packages; re-issue the canonical
            # lex-min allocation for the remaining pending packages.
            self._reallocate_pending_locked()
            self._save()
            return self._claim_receipt(pkg, already_claimed=False, seq=seq)

    def _claim_receipt(self, pkg, already_claimed, seq=None):
        materials = []
        for d in pkg["demands"]:
            vid = d["version_id"]
            materials.append({"version_id": vid, "amount": d["amount"],
                              "license_id": pkg["assignment"][vid]})
        delivery = [{"entry_id": e["entry_id"], "shot_id": e["shot_id"],
                    "delivery": e["delivery"],
                    "usage": e["usage"]} for e in pkg["entries"]]
        return {"status": "claimed", "package_id": pkg["id"],
                "already_claimed": already_claimed,
                "op_seq": seq or pkg.get("claimed_seq"),
                "region": pkg["region"], "release": dict(pkg["release"]),
                "assignment": dict(pkg["assignment"]),
                "materials": materials, "delivery": delivery,
                "delivery_hash": pkg.get("delivery_hash"),
                "ledger": self._ledger_locked()}

    # -------------------------------------------------- internal helpers
    def _pending_locked(self):
        return [p for p in self.packages.values() if p["status"] == "pending"]

    def _loads_locked(self):
        """Committed (claimed) and reserved (pending) loads per license."""
        committed = {lid: ZERO for lid in self.licenses}
        reserved = {lid: ZERO for lid in self.licenses}
        for pkg in self.packages.values():
            target = committed if pkg["status"] == "claimed" else \
                reserved if pkg["status"] == "pending" else None
            if target is None:
                continue
            for d in pkg["demands"]:
                lid = pkg["assignment"].get(d["version_id"])
                if lid is None:
                    continue
                target[lid] = target.get(lid, ZERO) + to_frac(d["amount"])
        return committed, reserved

    def _rows_for(self, pkgs, ordered=False):
        seq_by_pid = {p["id"]: p.get("order_seq", 0) for p in pkgs}
        rows = []
        for p in pkgs:
            for d in p["demands"]:
                rows.append({"rid": f'{p["id"]}::{d["version_id"]}',
                             "pkg_id": p["id"],
                             "version_id": d["version_id"],
                             "amount": d["amount"],
                             "region": p["region"],
                             "rf": p["release"]["from"],
                             "rt": p["release"]["to"]})
        if ordered:
            rows.sort(key=lambda r: (r["version_id"],
                                     seq_by_pid.get(r["pkg_id"], 0),
                                     r["pkg_id"]))
        return rows

    def _allocation_rows_locked(self, pkgs):
        out = []
        for p in pkgs:
            for d in p["demands"]:
                out.append({"package_id": p["id"],
                            "version_id": d["version_id"],
                            "amount": d["amount"],
                            "license_id": p["assignment"].get(d["version_id"])})
        out.sort(key=lambda r: (r["version_id"], r["package_id"]))
        return out

    def _demands_json(self, pkgs):
        return [{"package_id": p["id"], "order_seq": p["order_seq"],
                 "region": p["region"], "release": dict(p["release"]),
                 "demands": [dict(d) for d in p["demands"]]} for p in pkgs]

    def _license_capacity_json(self, committed):
        rows = []
        for lid in sorted(self.licenses):
            lic = self.licenses[lid]
            q = _quota_of(lic)
            c = _committed_of(committed, lid)
            rows.append({"license_id": lid, "revoked": lic.get("revoked"),
                         "versions": list(lic["versions"]),
                         "regions": list(lic["regions"]),
                         "valid_from": lic["valid_from"],
                         "valid_to": lic["valid_to"],
                         "quota": json_num(q),
                         "committed": json_num(c),
                         "available_for_pending": json_num(q - c)})
        return rows

    def _ledger_locked(self):
        committed, reserved = self._loads_locked()
        out = []
        for lid in sorted(self.licenses):
            lic = self.licenses[lid]
            q = _quota_of(lic)
            c, r = committed.get(lid, ZERO), reserved.get(lid, ZERO)
            out.append({"license_id": lid,
                        "revoked": bool(lic.get("revoked")),
                        "quota": json_num(q),
                        "committed": json_num(c),
                        "reserved": json_num(r),
                        "available": json_num(q - c - r)})
        return {"licenses": out}

    def _reallocate_pending_locked(self):
        pending = self._pending_locked()
        if not pending:
            return
        committed, _reserved = self._loads_locked()
        active = {l: r for l, r in self.licenses.items()
                  if not r.get("revoked")}
        allocation = lex_min_allocation(self._rows_for(pending, ordered=True),
                                        active, committed)
        if allocation is None:  # pragma: no cover - invariant
            raise DistError(500, "remaining pending packages have no feasible "
                                 "allocation after claim")
        for pkg in pending:
            pkg["assignment"] = {
                d["version_id"]:
                    allocation[f'{pkg["id"]}::{d["version_id"]}']
                for d in pkg["demands"]}


# ------------------------------------------------------- HTTP routing


def route(store, method, path, body):
    """Dispatch one distribution HTTP request against ``store``."""
    p = path
    if p.startswith("/distribution"):
        p = p[len("/distribution"):] or "/"
    p = p.split("?", 1)[0]

    if method == "GET" and p == "/materials":
        return store.list_versions()
    if method == "POST" and p == "/materials/register":
        return store.register(body)
    if method == "GET" and p == "/licenses":
        return store.list_licenses()
    if method == "POST" and p == "/licenses":
        return store.create_license(body)
    if method == "POST" and p == "/licenses/withdraw":
        return store.withdraw_license(body)
    if method == "POST" and p == "/packages":
        return store.submit_package(body)
    if method == "GET" and p == "/packages":
        return store.list_packages()

    m = re.fullmatch(r"/packages/([^/]+)/claim", p)
    if m and method == "POST":
        return store.claim_package(unquote_path(m.group(1)))
    m = re.fullmatch(r"/packages/([^/]+)", p)
    if m and method == "GET":
        return store.get_package(unquote_path(m.group(1)))

    raise DistError(404, f"no distribution route {path!r}")


def unquote_path(s):
    from urllib.parse import unquote
    return unquote(s)
