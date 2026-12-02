#!/usr/bin/env python3
"""Reproducible end-to-end HTTP validation for the distribution-clearance flow.

This battery drives the *real* HTTP service (a subprocess started with a JSON
state file) and demonstrates, with exact rational assertions:

  1. shot composition failure naming the entry and the solver failures;
  2. unregistered-material rejection with the full version identity tuples and
     exact per-material shot-timeline usage (ancestor overlap de-duplication,
     replacement exclusion);
  3. content-addressed version registration: identical content -> same version
     id (rational numeric equality across spellings), same segment number + new
     content -> a new version id;
  4. licenses with region / half-open date / shared quota limits;
  5. lex-min license allocation and quota adjustment between pending packages
     (an older pending package is moved between licenses when a new package
     arrives);
  6. capacity rejection that leaves no package and no occupancy;
  7. a package with two entries: per-entry usage adds to the package demand;
  8. concurrent idempotent submission and concurrent claim (exactly one
     deduction);
  9. server restart: state and frozen deliveries survive and can be re-fetched;
 10. license withdrawal with occupancy-order cascade: the earlier package is
     kept (and re-assigned), the later one is cancelled and released; cancelled
     packages cannot be claimed; repeated withdrawal is idempotent;
 11. re-application with a new package id after adding capacity, claim, and a
     second restart proving persistence.

The scenario uses disjoint material/license families per story so the exact
allocations are easy to audit.

Usage:
    python3 tools/distribution_validate.py [--json] [--port N]
                                          [--state-dir DIR] [--keep]

Exit code is non-zero if any check fails.  The script starts and stops its own
server on an ephemeral port; it never touches the default port 8765.
"""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVE = os.path.join(ROOT, "tools", "serve.py")

F = Fraction


# ------------------------------------------------------------- exact helpers


def qnum(q):
    q = Fraction(q)
    return q.numerator if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def Q(x):
    return Fraction(str(x))


def eqq(value, literal):
    """Compare a JSON rational (int or 'p/q' string) with a literal."""
    return Q(value) == Fraction(literal)


def bezier_segment(sid, joint, t0, t1, xs, ys):
    """Build a segment spec from exact power-basis coefficients."""
    def ev(p, t):
        return sum(Fraction(str(c)) * t ** i for i, c in enumerate(p))

    def dv(p, t):
        return sum(i * Fraction(str(c)) * t ** (i - 1)
                   for i, c in enumerate(p) if i)

    t0, t1 = Fraction(t0), Fraction(t1)
    h = t1 - t0
    xb = [ev(xs, t0), ev(xs, t0) + h * dv(xs, t0) / 3,
          ev(xs, t1) - h * dv(xs, t1) / 3, ev(xs, t1)]
    yb = [ev(ys, t0), ev(ys, t0) + h * dv(ys, t0) / 3,
          ev(ys, t1) - h * dv(ys, t1) / 3, ev(ys, t1)]
    return {"id": sid, "joint": joint, "t0": qnum(t0), "t1": qnum(t1),
            "control": [[qnum(x), qnum(y)] for x, y in zip(xb, yb)]}


def root_clip(cid, t_end=2, slope=1, arm=None, joints=None):
    """A clip whose root moves as x=slope*t; optional arm motion."""
    if joints is None:
        joints = [{"name": "root", "parent": None}]
    segs = [bezier_segment(f"{cid}-root-0", "root", 0, t_end,
                           [0, str(slope)], [0])]
    if arm is not None:
        ax, ay = arm
        segs.append(bezier_segment(f"{cid}-arm-0", "arm", 0, t_end, ax, ay))
    return {"clip_id": cid, "start": 0, "end": t_end,
            "joints": joints, "segments": segs}


def candidate(number, out_id, in_id, overlap, junction,
              out_reps=None, in_reps=None):
    return {"candidate": number,
            "out": {"clip": out_id,
                    "retimes": [{"stretch": "1", "offset": "0"}],
                    "replacements": out_reps or {}},
            "in": {"clip": in_id,
                   "retimes": [{"stretch": "1", "offset": "0"}],
                   "replacements": in_reps or {}},
            "overlap": [qnum(overlap[0]), qnum(overlap[1])],
            "junction": qnum(junction)}


# ------------------------------------------------------------- fixtures


def world_replacement():
    """W1: A's flat arm cannot stitch B's special arm; rep-arm fixes it."""
    joints = [{"name": "root", "parent": None},
              {"name": "arm", "parent": "root"}]
    A = root_clip("A", 2, 1, arm=([0, 0], [0, 0]), joints=joints)
    B = root_clip("B", 2, 1, arm=(["-3/2", "2"], [0]), joints=joints)
    rep = {"id": "rep-arm", "joint": "arm", "t0": "0", "t1": "2",
           "control": [["-3/2", "0"], ["-1/6", "0"], ["7/6", "0"],
                       ["5/2", "0"]]}
    req = {"shot": {"id": "SHOT-A", "start": "0", "end": "2", "props": []},
           "clips": [A, B], "replacements": [rep],
           "candidates": [candidate(1, "A", "B", (1, 2), F(3, 2),
                                     out_reps={"arm": ["rep-arm"]})]}
    return req, A, B, rep


def world_single(cid, shot_id=None):
    """One clip stitching to itself: the same root segment drives both
    placements, so its two shot intervals union to the whole [0,2] -> the
    version's usage is exactly 2."""
    clip = root_clip(cid, 2, 1)
    req = {"shot": {"id": shot_id or f"SHOT-{cid}", "start": "0", "end": "2",
                    "props": []},
           "clips": [clip],
           "candidates": [candidate(1, cid, cid, (1, 2), F(3, 2))]}
    return req, clip


def world_swap(junction, overlap):
    """Isolated C/D pair with tunable out-side usage."""
    C = root_clip("C", 2, 1)
    D = root_clip("D", 2, 1)
    req = {"shot": {"id": "SHOT-SWAP", "start": "0", "end": "2", "props": []},
           "clips": [C, D],
           "candidates": [candidate(1, "C", "D", overlap, junction)]}
    return req, C, D


def world_race():
    """Isolated E/F pair for the concurrent-submit burst."""
    E = root_clip("E", 2, 1)
    Fclip = root_clip("F", 2, 1)
    req = {"shot": {"id": "SHOT-RACE", "start": "0", "end": "2", "props": []},
           "clips": [E, Fclip],
           "candidates": [candidate(1, "E", "F", (1, 2), F(3, 2))]}
    return req, E, Fclip


def world_bad():
    """An infeasible shot: B's root motion misses A at the junction."""
    A = root_clip("A", 2, 1)
    B = root_clip("B", 2, slope=2)
    B["segments"][0] = bezier_segment("B-root-0", "root", 0, 2,
                                      ["-1", "2"], [0])
    req = {"shot": {"id": "SHOT-BAD", "start": "0", "end": "2", "props": []},
           "clips": [A, B],
           "candidates": [candidate(1, "A", "B", (1, 2), F(3, 2))]}
    return req


def descriptor_for_segment(clip, seg):
    return {"kind": "original", "clip": clip["clip_id"],
            "segment": seg["id"], "joint": seg["joint"],
            "t0": seg["t0"], "t1": seg["t1"], "control": seg["control"]}


def descriptor_for_replacement(rep):
    return {"kind": "replacement", "segment": rep["id"],
            "joint": rep["joint"], "t0": rep["t0"], "t1": rep["t1"],
            "control": rep["control"]}


def key_sig(d):
    """Normalised identity signature for comparing echoed descriptors."""
    return (d["kind"], d.get("clip"), str(d["segment"]), d["joint"],
            Q(d["t0"]), Q(d["t1"]),
            tuple((Q(x), Q(y)) for x, y in d["control"]))


# ------------------------------------------------------------- HTTP client


class Client:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def call(self, method, path, body=None, timeout=60):
        url = self.base + path
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            except Exception:  # noqa: BLE001
                return exc.code, {"error": "non-JSON error response"}


def free_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


# ------------------------------------------------------------- report


class Report:
    def __init__(self, as_json=False):
        self.as_json = as_json
        self.checks = []
        self.failures = 0

    def check(self, label, cond, detail=""):
        ok = bool(cond)
        self.checks.append({"label": label, "ok": ok, "detail": str(detail)})
        if not ok:
            self.failures += 1
        if not self.as_json:
            print(f"[{'PASS' if ok else 'FAIL'}] {label}")
            if not ok and detail:
                for line in str(detail).splitlines():
                    print(f"       {line}")

    def section(self, title):
        if not self.as_json:
            print(f"\n=== {title} ===")

    def finish(self, extra=None):
        if self.as_json:
            print(json.dumps({"ok": self.failures == 0,
                              "failures": self.failures,
                              "checks": self.checks, "extra": extra or {}},
                             indent=1, ensure_ascii=False))
        else:
            print()
            if self.failures == 0:
                print(f"distribution validation passed "
                      f"({len(self.checks)} checks)")
            else:
                print(f"distribution validation FAILED: "
                      f"{self.failures}/{len(self.checks)} checks failed")
        return 1 if self.failures else 0


# ------------------------------------------------------------- server mgmt


class Server:
    def __init__(self, state_dir, port):
        self.state_path = os.path.join(state_dir, "distribution-state.json")
        self.port = port
        self.log = open(os.path.join(state_dir, "server.log"), "wb")
        self.proc = None

    def start(self):
        self.proc = subprocess.Popen(
            [sys.executable, SERVE, "--port", str(self.port),
             "--state", self.state_path],
            stdout=self.log, stderr=subprocess.STDOUT, cwd=ROOT)
        client = Client(f"http://127.0.0.1:{self.port}")
        deadline = time.time() + 20
        last = None
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited early; see server.log")
            try:
                status, body = client.call("GET", "/health", timeout=2)
                if status == 200 and body.get("check") == "1/2":
                    return client
            except Exception as exc:  # noqa: BLE001
                last = exc
            time.sleep(0.15)
        raise RuntimeError(f"server did not become healthy: {last}")

    def restart(self):
        self.stop()
        time.sleep(0.3)
        return self.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.proc = None

    def close_log(self):
        try:
            self.log.close()
        except Exception:  # noqa: BLE001
            pass


# ------------------------------------------------------------- scenario


def pkg_body(pid, req, rf, rt, entries):
    """Build a package request; ``entries`` is [(entry_id, request), ...]."""
    if isinstance(entries, tuple) and isinstance(entries[0], str):
        entries = [entries]
    return {"id": pid, "region": "CN",
            "release": {"from": rf, "to": rt},
            "entries": [{"id": eid, "request": ereq} for eid, ereq in entries]}


def post_pkg(client, pid, req, rf, rt, eid="E"):
    return client.call("POST", "/packages", pkg_body(pid, req, rf, rt,
                                                    [(eid, req)]))


def claim(client, pid):
    return client.call("POST", f"/packages/{pid}/claim", {})


def license_create(client, lid, vers, quota, region="CN",
                   vf="2026-01-01", vt="2027-01-01"):
    return client.call("POST", "/licenses",
                       {"license_id": lid, "versions": vers, "region": region,
                        "valid_from": vf, "valid_to": vt, "quota": quota})


def run_scenario(rep, client, srv):
    R = rep.check

    req_w1, A1, B1, rep_arm = world_replacement()
    req_k, Kclip = world_single("K")
    req_m, Mclip = world_single("M")
    req_old, C, D = world_swap(F(1, 2), (0, 1))      # C usage 1/2, D 3/2
    req_new, _C2, _D2 = world_swap(F(1), (1, 2))     # C usage 1,   D 1
    req_race, E, Fclip = world_race()
    req_bad = world_bad()

    # ------------------------------------------------------------ 0. health
    rep.section("0. service coexistence / health")
    status, health = client.call("GET", "/health")
    R("health reports exact arithmetic", status == 200
      and health.get("check") == "1/2", health)
    status, solved = client.call("POST", "/shots/solve", req_w1)
    R("existing /shots/solve still works through the same server",
      status == 200 and solved.get("status") == "ok"
      and solved["objectives"]["replaced_source_segments"] == 1,
      solved.get("error"))

    # ------------------------------------------------------------ 1. bad shot
    rep.section("1. composition failure names the shot and constraint")
    status, body = post_pkg(client, "PKG-BADSHOT", req_bad,
                            "2026-02-01", "2026-03-01", eid="E-BAD")
    R("bad shot package is answered 200 with a structured rejection",
      status == 200 and body.get("status") == "rejected", (status, body))
    rej = body.get("rejection", {})
    R("rejection code is shot_composition",
      rej.get("code") == "shot_composition", rej.get("code"))
    shots = rej.get("shots", [])
    R("report names the failing entry and shot id",
      len(shots) == 1 and shots[0].get("entry_id") == "E-BAD"
      and shots[0].get("shot_id") == "SHOT-BAD", shots)
    fails = shots[0].get("failures") if shots else []
    R("solver failures name category/joint/period",
      bool(fails) and all(f.get("category") in
                           ("position", "velocity", "coverage", "prop",
                            "overlap_output", "hierarchy", "overlap")
                           and f.get("period") for f in fails),
      json.dumps(fails, ensure_ascii=False)[:500])
    status, _got = client.call("GET", "/packages/PKG-BADSHOT")
    R("rejected package leaves no queryable record", status == 404, status)

    # ------------------------------------------------------------ 2. unregistered
    rep.section("2. unregistered materials and exact usage")
    status, body = post_pkg(client, "PKG-ALPHA", req_w1,
                            "2026-03-01", "2026-04-01", eid="E-ALPHA")
    R("ALPHA first submission rejected for unregistered materials",
      status == 200 and body.get("status") == "rejected"
      and body["rejection"]["code"] == "unregistered_materials",
      body.get("rejection", {}).get("code"))
    missing = body["rejection"]["missing"]
    R("exactly four used material versions are missing", len(missing) == 4,
      [m["descriptor"]["segment"] for m in missing])
    miss_sigs = {key_sig(m["descriptor"]): m for m in missing}
    sig_va = key_sig(descriptor_for_segment(A1, A1["segments"][0]))
    sig_vb = key_sig(descriptor_for_segment(B1, B1["segments"][0]))
    sig_vr = key_sig(descriptor_for_replacement(rep_arm))
    sig_vm = key_sig(descriptor_for_segment(B1, B1["segments"][1]))
    R("missing set is exactly A-root / B-root / rep-arm / B-arm",
      {sig_va, sig_vb, sig_vr, sig_vm} == set(miss_sigs),
      [m["descriptor"]["segment"] for m in missing])

    def usage_of(sig):
        return miss_sigs[sig]["used_in"][0]

    R("A-root usage 3/2 on [0,3/2] (ancestor reuse across root+arm "
      "counted once)",
      usage_of(sig_va)["amount"] == "3/2"
      and usage_of(sig_va)["intervals"] == [[0, "3/2"]], usage_of(sig_va))
    R("replacement rep-arm usage 3/2 on [0,3/2]",
      usage_of(sig_vr)["amount"] == "3/2"
      and usage_of(sig_vr)["intervals"] == [[0, "3/2"]], usage_of(sig_vr))
    R("B-root usage 1/2 on [3/2,2] (dedup across its joints)",
      usage_of(sig_vb)["amount"] == "1/2"
      and usage_of(sig_vb)["intervals"] == [["3/2", 2]], usage_of(sig_vb))
    R("B-arm usage 1/2 on [3/2,2]",
      usage_of(sig_vm)["amount"] == "1/2"
      and usage_of(sig_vm)["intervals"] == [["3/2", 2]], usage_of(sig_vm))
    R("the replaced original A-arm-0 is not counted as used",
      not any(m["descriptor"]["segment"] == "A-arm-0" for m in missing))
    ctrl = miss_sigs[sig_va]["descriptor"]["control"]
    R("identity carries exact rational controls (2/3, 4/3)",
      ctrl[1][0] == "2/3" and ctrl[2][0] == "4/3", ctrl)

    # ------------------------------------------------------------ 3. register
    rep.section("3. immutable content-addressed version registry")
    descs_main = [
        descriptor_for_segment(A1, A1["segments"][0]),   # MV-0001 VA
        descriptor_for_segment(B1, B1["segments"][0]),   # MV-0002 VB
        descriptor_for_replacement(rep_arm),             # MV-0003 VR
        descriptor_for_segment(B1, B1["segments"][1]),  # MV-0004 VM
    ]
    status, reg = client.call("POST", "/materials/register",
                              {"versions": descs_main})
    results = reg["results"]
    R("four main versions registered as MV-0001..MV-0004",
      status == 200
      and [r["version_id"] for r in results] ==
      ["MV-0001", "MV-0002", "MV-0003", "MV-0004"]
      and all(not r["duplicate"] for r in results), reg)
    vid = {key_sig(r["key"]): r["version_id"] for r in results}
    VA, VB, VR, VM = (vid[sig_va], vid[sig_vb], vid[sig_vr], vid[sig_vm])

    status, reg2 = client.call("POST", "/materials/register",
                               {"versions": descs_main})
    R("re-registering identical content reuses all version ids",
      status == 200 and all(r["duplicate"] and
                            r["version_id"] == old["version_id"]
                            for r, old in zip(reg2["results"], results)), reg2)

    rev2 = json.loads(json.dumps(descs_main[0]))
    rev2["control"] = [[0, 0], ["1/2", 0], ["3/2", 0], [2, 0]]
    status, reg3 = client.call("POST", "/materials/register", rev2)
    MV_REV2 = reg3["results"][0]["version_id"]
    R("same segment number + new content -> new version MV-0005",
      status == 200 and MV_REV2 == "MV-0005"
      and reg3["results"][0]["duplicate"] is False, reg3)

    equiv = {"kind": "original", "clip": "A", "segment": "A-root-0",
             "joint": "root", "t0": "0", "t1": 2,
             "control": [[0, 0], ["0.5", 0], ["1.5", 0], ["2", 0]]}
    status, reg4 = client.call("POST", "/materials/register", equiv)
    R("rationals compare by numeric value across spellings -> MV-0005 reused",
      status == 200 and reg4["results"][0]["duplicate"] is True
      and reg4["results"][0]["version_id"] == MV_REV2, reg4)

    def register_one(desc, expected=None):
        st, rg = client.call("POST", "/materials/register", desc)
        r = rg["results"][0]
        if expected is not None:
            R(f"version {expected} registered", st == 200
              and r["version_id"] == expected and not r["duplicate"], rg)
        return r["version_id"]

    MK = register_one(descriptor_for_segment(Kclip, Kclip["segments"][0]),
                      "MV-0006")
    XC = register_one(descriptor_for_segment(C, C["segments"][0]), "MV-0007")
    XD = register_one(descriptor_for_segment(D, D["segments"][0]), "MV-0008")
    VE = register_one(descriptor_for_segment(E, E["segments"][0]), "MV-0009")
    VF = register_one(descriptor_for_segment(Fclip, Fclip["segments"][0]),
                      "MV-0010")
    MW = register_one(descriptor_for_segment(Mclip, Mclip["segments"][0]),
                      "MV-0011")
    status, mats = client.call("GET", "/materials")
    same_seg = [v["version_id"] for v in mats["versions"]
                if v["descriptor"]["segment"] == "A-root-0"]
    R("two immutable versions share segment label A-root-0",
      set(same_seg) == {VA, MV_REV2}, same_seg)

    # ------------------------------------------------------------ 4. licenses
    rep.section("4. licenses: region, half-open dates, shared quota")
    for lid, vers, quota, kw in [
        ("L-A1", [VA], "3/2", {}),
        ("L-B1", [VB], "1/2", {}),
        ("L-R1", [VR], "2", {}),
        ("L-M1", [VM], "1", {}),
        ("L-DATE", [VA, VB, VR, VM], "4",
         {"vf": "2026-01-01", "vt": "2026-04-01"}),
        ("L-US", [VA, VB, VR, VM], "10", {"region": "US"}),
        ("L-MK1", [MK], "2", {}),
        ("L-MK2", [MK], "2", {}),
        ("L-S1", [XC], "1", {}),
        ("L-S2", [XC], "1/2", {}),
        ("L-DX", [XD], "10", {}),
        ("L-RACE", [VE, VF], "100", {}),
        ("L-MULTI", [MW], "100", {}),
    ]:
        st, lb = license_create(client, lid, vers, quota, **kw)
        R(f"license {lid} created", st == 200 and "license" in lb, lb.get("error"))
    st, dup = license_create(client, "L-A1", [VA], "1")
    R("duplicate license id -> 409", st == 409, (st, dup))
    st, bad = client.call("POST", "/licenses",
                          {"license_id": "L-NOPE", "versions": ["MV-9999"],
                           "region": "CN", "valid_from": "2026-01-01",
                           "valid_to": "2027-01-01", "quota": "1"})
    R("license over unknown version -> 400", st == 400, (st, bad))

    # ------------------------------------------------------------ 5. ALPHA
    rep.section("5. main package ALPHA accepted with lex-min allocation")
    st, body = post_pkg(client, "PKG-ALPHA", req_w1,
                        "2026-03-01", "2026-04-01", eid="E-ALPHA")
    R("ALPHA accepted", st == 200 and body.get("status") == "accepted",
      (st, body.get("rejection")))
    pa = body["package"]
    R("ALPHA demands exact usages",
      {d["version_id"]: d["amount"] for d in pa["demands"]} ==
      {VA: "3/2", VB: "1/2", VR: "3/2", VM: "1/2"}, pa["demands"])
    R("ALPHA lex-min assignment {VA:L-A1, VB:L-B1, VR/VM:L-DATE}",
      pa["assignment"] == {VA: "L-A1", VB: "L-B1", VR: "L-DATE",
                           VM: "L-DATE"}, pa["assignment"])
    alpha_hash = pa["delivery_hash"]
    e0 = pa["entries"][0]
    R("frozen delivery is the solved W1 curve with the replacement chosen",
      e0["delivery"]["status"] == "ok"
      and e0["delivery"]["objectives"]["replaced_source_segments"] == 1
      and e0["delivery"]["junctions"][0]["candidate"] == 1
      and len(e0["usage"]) == 4, e0["delivery"].get("status"))

    # ------------------------------------------------------------ 6. MK quota family
    rep.section("6. single-version family: lex split, idempotent resend, "
                "capacity rejection")
    q1_body = pkg_body("PKG-Q1", req_k, "2026-03-01", "2026-04-01",
                       [("E-Q1", req_k)])
    st, q1 = client.call("POST", "/packages", q1_body)
    R("Q1 (MK usage 2) accepted onto lex-small L-MK1 (quota 2 exact)",
      st == 200 and q1.get("status") == "accepted"
      and q1["package"]["assignment"] == {MK: "L-MK1"},
      (st, q1.get("rejection")))

    race_res = []
    barrier = threading.Barrier(8)

    def resend_q1():
        barrier.wait()
        race_res.append(client.call("POST", "/packages", q1_body))

    threads = [threading.Thread(target=resend_q1) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    R("8 concurrent identical Q1 resends all succeed and are idempotent",
      all(st == 200 and b.get("idempotent") is True for st, b in race_res),
      [(st, b.get("idempotent")) for st, b in race_res])
    st, lst = client.call("GET", "/packages")
    R("exactly one PKG-Q1 record",
      sum(1 for p in lst["packages"] if p["id"] == "PKG-Q1") == 1)

    q2_body = pkg_body("PKG-Q2", req_k, "2026-05-01", "2026-06-01",
                       [("E-Q2", req_k)])
    st, q2 = client.call("POST", "/packages", q2_body)
    R("Q2 accepted onto L-MK2 (L-MK1 full; lex split across licenses)",
      st == 200 and q2.get("package", {}).get("assignment") == {MK: "L-MK2"},
      (st, q2.get("rejection")))
    st, got_q1 = client.call("GET", "/packages/PKG-Q1")
    R("Q1 keeps L-MK1 after Q2 arrival",
      got_q1["package"]["assignment"] == {MK: "L-MK1"},
      got_q1["package"]["assignment"])

    q3_body = pkg_body("PKG-Q3", req_k, "2026-07-01", "2026-08-01",
                       [("E-Q3", req_k)])
    st, q3 = client.call("POST", "/packages", q3_body)
    R("Q3 rejected: total MK demand 6 exceeds shared quota 4",
      st == 200 and q3.get("status") == "rejected"
      and q3["rejection"]["code"] == "no_feasible_allocation",
      (st, q3.get("rejection", {}).get("code")))
    st, _ = client.call("GET", "/packages/PKG-Q3")
    R("rejected Q3 has no record", st == 404, st)
    st, lics = client.call("GET", "/licenses")
    bal = {l["license_id"]: l["balance"] for l in lics["licenses"]}
    R("MK ledger unchanged after rejection (L-MK1=2 reserved, L-MK2=2)",
      eqq(bal["L-MK1"]["reserved"], "2")
      and eqq(bal["L-MK2"]["reserved"], "2"),
      {"L-MK1": bal["L-MK1"], "L-MK2": bal["L-MK2"]})

    # ------------------------------------------------------------ 7. multi-entry
    rep.section("7. two entries in one package: per-entry usage adds")
    multi_body = pkg_body("PKG-MULTI", req_m, "2026-06-01", "2026-07-01",
                          [("E-M1", req_m), ("E-M2", req_m)])
    st, multi = client.call("POST", "/packages", multi_body)
    R("PKG-MULTI accepted with two entries",
      st == 200 and multi.get("status") == "accepted",
      (st, multi.get("rejection")))
    pm = multi["package"]
    R("aggregated MW demand is 4 = 2 + 2 across the two entries",
      len(pm["demands"]) == 1 and pm["demands"][0]["version_id"] == MW
      and eqq(pm["demands"][0]["amount"], "4")
      and pm["assignment"] == {MW: "L-MULTI"}, pm["demands"])
    amounts = [Q(u["amount"]) for e in pm["entries"] for u in e["usage"]]
    R("each entry independently freezes MW usage of 2 on [0,2]",
      len(pm["entries"]) == 2 and amounts == [F(2), F(2)], amounts)

    # ------------------------------------------------------------ 8. swap
    rep.section("8. quota adjustment: a new package moves an old pending one")
    st, old = post_pkg(client, "PKG-SWAP-OLD", req_old,
                       "2026-11-01", "2026-12-01", eid="E-OLD")
    R("SWAP-OLD accepted; XC(1/2) -> lex-small L-S1, XD -> L-DX",
      st == 200 and old["package"]["assignment"] == {XC: "L-S1", XD: "L-DX"},
      (st, old.get("rejection")))
    st, new = post_pkg(client, "PKG-SWAP-NEW", req_new,
                       "2026-12-01", "2027-01-01", eid="E-NEW")
    R("SWAP-NEW accepted; XC(1) -> L-S1 (quota 1 exact)",
      st == 200 and new["package"]["assignment"].get(XC) == "L-S1"
      and new["package"]["assignment"].get(XD) == "L-DX",
      (st, new.get("rejection")))
    st, got_old = client.call("GET", "/packages/PKG-SWAP-OLD")
    R("older SWAP-OLD was adjusted L-S1 -> L-S2 to preserve a joint "
      "feasible allocation",
      got_old["package"]["assignment"].get(XC) == "L-S2",
      got_old["package"]["assignment"])
    st, lics = client.call("GET", "/licenses")
    bal = {l["license_id"]: l["balance"] for l in lics["licenses"]}
    R("swap quotas exactly consumed (L-S1 reserved 1, L-S2 reserved 1/2)",
      eqq(bal["L-S1"]["reserved"], "1")
      and eqq(bal["L-S2"]["reserved"], "1/2"),
      {k: bal[k] for k in ("L-S1", "L-S2")})

    # ------------------------------------------------------------ 9. race burst
    rep.section("9. concurrent first submission of one new id")
    race2 = []
    barrier2 = threading.Barrier(8)

    def submit_race():
        barrier2.wait()
        race2.append(post_pkg(client, "PKG-RACE", req_race,
                               "2026-10-01", "2026-11-01", eid="E-RACE"))

    threads = [threading.Thread(target=submit_race) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    new_count = sum(1 for st, b in race2
                    if st == 200 and b.get("idempotent") is False)
    idem_count = sum(1 for st, b in race2
                     if st == 200 and b.get("idempotent") is True)
    R("8 concurrent first submissions create exactly one package",
      new_count == 1 and idem_count == 7
      and all(st == 200 for st, _ in race2),
      [(st, b.get("idempotent"), b.get("status")) for st, b in race2])

    # ------------------------------------------------------------ 10. claim ALPHA
    rep.section("10. concurrent claim: exactly one formal deduction")
    claim_res = []
    barrier_c = threading.Barrier(8)

    def claim_alpha():
        barrier_c.wait()
        claim_res.append(claim(client, "PKG-ALPHA"))

    threads = [threading.Thread(target=claim_alpha) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    winners = [b for st, b in claim_res if st == 200
               and b.get("already_claimed") is False]
    already = [b for st, b in claim_res if st == 200
               and b.get("already_claimed") is True]
    R("8 concurrent claims: exactly one performs the deduction",
      len(winners) == 1 and len(already) == 7
      and all(st == 200 for st, _ in claim_res),
      [(st, b.get("already_claimed")) for st, b in claim_res])
    cl = winners[0] if winners else already[0]
    R("claim receipt lists per-material amounts and license ids",
      cl.get("status") == "claimed"
      and {m["version_id"]: (m["amount"], m["license_id"])
           for m in cl["materials"]} ==
      {VA: ("3/2", "L-A1"), VB: ("1/2", "L-B1"),
       VR: ("3/2", "L-DATE"), VM: ("1/2", "L-DATE")},
      cl.get("materials"))
    R("claim delivery is the frozen W1 curve",
      cl["delivery"][0]["entry_id"] == "E-ALPHA"
      and cl["delivery"][0]["delivery"]["objectives"][
          "replaced_source_segments"] == 1)
    pre_restart_delivery = json.dumps(cl["delivery"], sort_keys=True)
    pre_restart_hash = cl.get("delivery_hash")
    st, lics = client.call("GET", "/licenses")
    bal = {l["license_id"]: l["balance"] for l in lics["licenses"]}
    R("deductions formalised: L-A1 committed 3/2 full, L-B1 1/2 full, "
      "L-DATE committed 2",
      eqq(bal["L-A1"]["committed"], "3/2")
      and eqq(bal["L-A1"]["available"], "0")
      and eqq(bal["L-B1"]["committed"], "1/2")
      and eqq(bal["L-DATE"]["committed"], "2")
      and eqq(bal["L-A1"]["reserved"], "0"), bal)
    st, conflict = client.call("POST", "/packages",
                               pkg_body("PKG-ALPHA", req_w1,
                                        "2026-03-01", "2026-04-01",
                                        [("E-ALPHA", req_w1)] )
                               | {"region": "US"})
    R("same id with changed content -> 409 conflict",
      st == 409 and "different request content" in conflict.get("error", ""),
      (st, conflict))

    # ------------------------------------------------------------ 11. restart
    rep.section("11. restart restores state and frozen deliveries")
    client = srv.restart()
    st, health = client.call("GET", "/health")
    R("restarted server healthy", st == 200 and health.get("check") == "1/2",
      health)
    R("state file persisted on disk",
      os.path.exists(srv.state_path) and os.path.getsize(srv.state_path) > 0,
      srv.state_path)
    st, got = client.call("GET", "/packages/PKG-ALPHA")
    pa2 = got["package"]
    R("ALPHA survives restart as claimed",
      pa2["status"] == "claimed" and pa2.get("claimed_seq") is not None,
      pa2["status"])
    R("frozen delivery hash survives restart",
      pa2.get("delivery_hash") == pre_restart_hash,
      (pa2.get("delivery_hash"), pre_restart_hash))
    st, reclaim = claim(client, "PKG-ALPHA")
    R("claimed ALPHA re-claim after restart is idempotent re-delivery",
      st == 200 and reclaim.get("already_claimed") is True
      and reclaim.get("delivery_hash") == pre_restart_hash,
      (st, reclaim.get("error")))
    R("re-fetched frozen delivery is identical to pre-restart bytes",
      json.dumps(reclaim["delivery"], sort_keys=True) == pre_restart_delivery)
    st, got_q1 = client.call("GET", "/packages/PKG-Q1")
    st, got_q2 = client.call("GET", "/packages/PKG-Q2")
    R("Q1/Q2 pending assignments survive restart",
      got_q1["package"]["assignment"] == {MK: "L-MK1"}
      and got_q2["package"]["assignment"] == {MK: "L-MK2"},
      (got_q1["package"]["assignment"], got_q2["package"]["assignment"]))
    st, got_old = client.call("GET", "/packages/PKG-SWAP-OLD")
    R("swap adjustment survives restart (OLD on L-S2)",
      got_old["package"]["assignment"].get(XC) == "L-S2",
      got_old["package"]["assignment"])
    st, lics = client.call("GET", "/licenses")
    bal = {l["license_id"]: l["balance"] for l in lics["licenses"]}
    R("deductions survive restart (L-A1 committed 3/2)",
      eqq(bal["L-A1"]["committed"], "3/2"), bal["L-A1"])

    # ------------------------------------------------------------ 12. withdrawal
    rep.section("12. withdrawal cascade in occupancy order")
    st, w = client.call("POST", "/licenses/withdraw",
                        {"license_id": "L-MK1"})
    R("withdraw L-MK1 -> 200 withdrawn",
      st == 200 and w.get("status") == "withdrawn", (st, w))
    cancelled = w.get("cancelled", [])
    retained = {r["package_id"]: r for r in w.get("retained", [])}
    R("cascade cancels exactly the later MK package PKG-Q2",
      [c["package_id"] for c in cancelled] == ["PKG-Q2"], cancelled)
    R("earlier PKG-Q1 is retained and re-assigned to L-MK2",
      "PKG-Q1" in retained
      and retained["PKG-Q1"]["assignment"] == {MK: "L-MK2"},
      retained.get("PKG-Q1"))
    R("disjoint families (MULTI / SWAP / RACE) are retained",
      {"PKG-MULTI", "PKG-SWAP-OLD", "PKG-SWAP-NEW", "PKG-RACE"}
      <= set(retained), sorted(retained))
    st, pq2 = client.call("GET", "/packages/PKG-Q2")
    rec = pq2["package"]
    R("PKG-Q2 cancelled with reason and released assignment",
      rec["status"] == "cancelled" and rec["assignment"] == {}
      and (rec.get("cancel") or {}).get("reason") == "license_withdrawn",
      rec.get("cancel"))
    st, cerr = claim(client, "PKG-Q2")
    R("cancelled PKG-Q2 cannot be claimed -> 409",
      st == 409 and "cancelled" in cerr.get("error", ""), (st, cerr))
    st, w2 = client.call("POST", "/licenses/withdraw",
                        {"license_id": "L-MK1"})
    R("repeating withdrawal is idempotent",
      st == 200 and w2.get("status") == "revoked"
      and w2.get("idempotent") is True, (st, w2))
    st, resend = client.call("POST", "/packages", q2_body)
    R("same-id resend of cancelled Q2 returns the cancelled record without "
      "re-occupying",
      st == 200 and resend.get("idempotent") is True
      and resend["package"]["status"] == "cancelled", (st, resend.get("error")))

    # ------------------------------------------------------------ 13. renew
    rep.section("13. new id re-application with added capacity; post-restart claim")
    st, le = license_create(client, "L-MK3", [MK], "10")
    R("L-MK3 added", st == 200, le.get("error"))
    qn_body = pkg_body("PKG-Q2-NEW", req_k, "2026-08-01", "2026-09-01",
                       [("E-Q2N", req_k)])
    st, qn = client.call("POST", "/packages", qn_body)
    R("re-application under new id PKG-Q2-NEW accepted",
      st == 200 and qn.get("status") == "accepted", (st, qn.get("rejection")))
    R("Q2-NEW assigned to new L-MK3; Q1 stays on L-MK2",
      qn["package"]["assignment"] == {MK: "L-MK3"}
      and client.call("GET", "/packages/PKG-Q1")[1]["package"]["assignment"]
      == {MK: "L-MK2"}, qn["package"]["assignment"])
    st, cq = claim(client, "PKG-Q2-NEW")
    cq_mats = cq.get("materials") or []
    R("Q2-NEW claimed after restart with amount 2 and license L-MK3 and "
      "frozen curve",
      st == 200 and cq.get("status") == "claimed"
      and len(cq_mats) == 1 and cq_mats[0]["version_id"] == MK
      and eqq(cq_mats[0]["amount"], "2")
      and cq_mats[0]["license_id"] == "L-MK3"
      and cq["delivery"][0]["delivery"]["status"] == "ok",
      (st, cq.get("error"), cq_mats))
    renew_hash = cq.get("delivery_hash")

    # ------------------------------------------------------------ 14. invariants
    rep.section("14. ledger invariants and final state")
    st, lf = client.call("GET", "/licenses")
    violations = []
    for l in lf["licenses"]:
        b = l["balance"]
        if Q(b["committed"]) + Q(b["reserved"]) > Q(b["quota"]):
            violations.append(f"{l['license_id']}: "
                              f"{Q(b['committed']) + Q(b['reserved'])} > "
                              f"{b['quota']}")
    R("every license respects quota >= committed + reserved (exact)",
      not violations, violations)
    st, lst = client.call("GET", "/packages")
    statuses = {p["id"]: p["status"] for p in lst["packages"]}
    R("final status map coherent",
      statuses.get("PKG-ALPHA") == "claimed"
      and statuses.get("PKG-Q2-NEW") == "claimed"
      and statuses.get("PKG-Q2") == "cancelled"
      and statuses.get("PKG-Q1") == "pending"
      and statuses.get("PKG-MULTI") == "pending"
      and statuses.get("PKG-SWAP-OLD") == "pending"
      and statuses.get("PKG-RACE") == "pending"
      and "PKG-Q3" not in statuses
      and "PKG-BADSHOT" not in statuses
      and "PKG-DELTA" not in statuses, statuses)

    # ------------------------------------------------------------ 15. restart 2
    rep.section("15. second restart proves durable completion")
    client = srv.restart()
    st, got_r = client.call("GET", "/packages/PKG-Q2-NEW")
    R("second restart: Q2-NEW remains claimed with same delivery hash",
      st == 200 and got_r["package"]["status"] == "claimed"
      and got_r["package"]["delivery_hash"] == renew_hash,
      (st, got_r.get("package", {}).get("delivery_hash")))
    st, got_a = client.call("GET", "/packages/PKG-ALPHA")
    R("second restart: ALPHA original delivery still re-fetchable",
      got_a["package"]["status"] == "claimed"
      and got_a["package"]["delivery_hash"] == pre_restart_hash)
    st, got_q2 = client.call("GET", "/packages/PKG-Q2")
    R("second restart: Q2 remains cancelled",
      got_q2["package"]["status"] == "cancelled")
    st, lf2 = client.call("GET", "/licenses")
    rev = next(l for l in lf2["licenses"] if l["license_id"] == "L-MK1")
    R("withdrawn L-MK1 stays revoked after restart", rev["revoked"] is True,
      rev)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--keep", action="store_true",
                    help="keep the temporary state directory after the run")
    args = ap.parse_args()

    state_dir = args.state_dir or tempfile.mkdtemp(prefix="dist-validate-")
    os.makedirs(state_dir, exist_ok=True)
    port = args.port or free_port()
    rep = Report(as_json=args.json)
    if not args.json:
        print(f"distribution HTTP validation  (port {port}, state {state_dir})")
    srv = Server(state_dir, port)
    try:
        client = srv.start()
        run_scenario(rep, client, srv)
    except Exception as exc:  # noqa: BLE001 - harness failure
        import traceback
        rep.check("scenario harness completed without exception", False,
                  f"{exc!r}\n{traceback.format_exc()}")
    finally:
        srv.stop()
        srv.close_log()
        if args.keep or args.state_dir:
            if not args.json:
                print(f"\nstate/logs kept in {state_dir}")
        else:
            shutil.rmtree(state_dir, ignore_errors=True)
    return rep.finish({"state_dir": state_dir, "port": port})


if __name__ == "__main__":
    sys.exit(main())
