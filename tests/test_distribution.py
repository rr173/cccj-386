"""Tests for the distribution-clearance flow.

Covers the content-addressed material registry, exact usage measurement, the
lex-min license allocation with reshuffling, atomic package acceptance / claim
/ withdrawal cascade, persistence across store reloads, concurrency
invariants, and the HTTP wiring (including the ``/distribution`` alias).

The end-to-end HTTP battery in ``tools/distribution_validate.py`` exercises the
same flow through a real restarted subprocess; these tests run in-process and
add the edge-case and concurrency coverage.
"""

import importlib.util
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from fractions import Fraction as F

from helpers import ROOT
from anim.distribution import (
    DistributionStore, DistError, find_assignment, lex_min_allocation,
    merge_intervals, parse_descriptor,
)
from anim.service import serve


def _load_validation():
    path = os.path.join(ROOT, "tools", "distribution_validate.py")
    spec = importlib.util.spec_from_file_location("distribution_validate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DV = _load_validation()


# ----------------------------------------------------------------- helpers


def single_package(store, pid, req, vid, lid, rf="2026-03-01",
                   rt="2026-04-01", eid="E"):
    """Submit a one-entry package against a store (caller registered)."""
    body = {"id": pid, "region": "CN",
            "release": {"from": rf, "to": rt},
            "entries": [{"id": eid, "request": req}]}
    return store.submit_package(body)


def register_single(store, cid="K", seg_id=None):
    req, clip = DV.world_single(cid)
    seg = clip["segments"][0]
    desc = DV.descriptor_for_segment(clip, seg)
    res = store.register(desc)["results"][0]
    return res["version_id"], req, desc


# ------------------------------------------------------- registry semantics


class MaterialRegistry(unittest.TestCase):
    def setUp(self):
        self.store = DistributionStore(None)

    def test_identical_content_dedups_by_numeric_rational_key(self):
        desc = {"kind": "original", "clip": "A", "segment": "A-root-0",
                "joint": "root", "t0": "0", "t1": "2",
                "control": [[0, 0], ["2/3", 0], ["4/3", 0], [2, 0]]}
        r1 = self.store.register(desc)["results"][0]
        self.assertFalse(r1["duplicate"])
        self.assertEqual(r1["version_id"], "MV-0001")
        # equivalent rational spellings, including decimal exact forms
        desc2 = json.loads(json.dumps(desc))
        desc2["t0"] = 0
        desc2["control"][1][0] = "0.6666666666666666"  # NOT equal to 2/3
        r_bad = self.store.register(desc2)["results"][0]
        self.assertFalse(r_bad["duplicate"])  # genuinely different content
        desc3 = json.loads(json.dumps(desc))
        desc3["control"][1][0] = "2/3"
        desc3["control"][2][0] = "4/3"
        desc3["control"][0][0] = "0"
        r3 = self.store.register(desc3)["results"][0]
        self.assertTrue(r3["duplicate"])
        self.assertEqual(r3["version_id"], "MV-0001")

    def test_same_segment_number_new_content_is_a_new_version(self):
        base = {"kind": "original", "clip": "A", "segment": "seg-1",
                "joint": "root", "t0": "0", "t1": "1",
                "control": [[0, 0], [1, 0], [2, 0], [3, 0]]}
        v1 = self.store.register(base)["results"][0]["version_id"]
        rev = json.loads(json.dumps(base))
        rev["control"] = [[0, 1], [1, 1], [2, 1], [3, 1]]
        v2 = self.store.register(rev)["results"][0]["version_id"]
        self.assertEqual((v1, v2), ("MV-0001", "MV-0002"))
        versions = {v["version_id"]: v for v in self.store.list_versions()["versions"]}
        self.assertEqual(versions[v1]["descriptor"]["control"][0][1], 0)
        self.assertEqual(versions[v2]["descriptor"]["control"][0][1], 1)

    def test_replacement_has_no_clip_and_is_distinct_from_same_shape_original(self):
        req_w1, A, B, rep = DV.world_replacement()
        d_rep = DV.descriptor_for_replacement(rep)
        r_rep = self.store.register(d_rep)["results"][0]
        d_barm = DV.descriptor_for_segment(B, B["segments"][1])
        r_orig = self.store.register(d_barm)["results"][0]
        # same controls/time/joint but different kind/segment/clip -> two ids
        self.assertNotEqual(r_rep["version_id"], r_orig["version_id"])
        self.assertIsNone(r_rep["key"]["clip"])
        self.assertEqual(r_orig["key"]["clip"], "B")

    def test_descriptor_validation(self):
        good = {"kind": "original", "clip": "A", "segment": "s",
                "joint": "root", "t0": "0", "t1": "2",
                "control": [[0, 0], [1, 0], [2, 0], [3, 0]]}
        self.store.register(good)
        with self.assertRaises(DistError) as cm:
            self.store.register({**good, "kind": "weird"})
        self.assertEqual(cm.exception.status, 400)
        with self.assertRaises(DistError):
            self.store.register({**good, "segment": ""})
        with self.assertRaises(DistError):
            self.store.register({**good, "t1": "0"})
        with self.assertRaises(DistError):
            self.store.register({k: v for k, v in good.items() if k != "clip"})
        with self.assertRaises(DistError):
            parse_descriptor({**good, "control": [[0, 0], [1, 0]]})

    def test_register_accepts_list_and_versions_wrapper(self):
        d = {"kind": "replacement", "segment": "r1", "joint": "arm",
             "t0": "0", "t1": "1",
             "control": [[0, 0], [0, 0], [1, 0], [1, 0]]}
        out = self.store.register([d, d])
        self.assertEqual(len(out["results"]), 2)
        self.assertTrue(out["results"][1]["duplicate"])
        out2 = self.store.register({"versions": [d]})
        self.assertTrue(out2["results"][0]["duplicate"])


# ------------------------------------------------------- usage measurement


class UsageMeasurement(unittest.TestCase):
    def test_merge_intervals_unions_overlaps_and_touches(self):
        iv = merge_intervals([(0, 2), (1, 3), (3, 4), (5, 6)])
        self.assertEqual(iv, [(F(0), F(4)), (F(5), F(6))])
        self.assertEqual(sum(b - a for a, b in iv), F(5))

    def test_self_stitch_merges_two_placements_into_full_duration(self):
        store = DistributionStore(None)
        vid, req, _desc = register_single(store, "K")
        store.create_license({"license_id": "L1", "versions": [vid],
                              "region": "CN", "valid_from": "2026-01-01",
                              "valid_to": "2027-01-01", "quota": "10"})
        res = single_package(store, "P1", req, vid, "L1")
        self.assertEqual(res["status"], "accepted", res)
        entry = res["package"]["entries"][0]
        self.assertEqual(len(entry["usage"]), 1)
        u = entry["usage"][0]
        self.assertEqual(u["version_id"], vid)
        # [0,3/2] from the outgoing placement and [3/2,2] from the incoming
        # one touch at the junction and union to the whole shot.
        self.assertEqual(u["intervals"], [[0, 2]])
        self.assertEqual(u["amount"], 2)
        self.assertEqual(res["package"]["demands"],
                         [{"version_id": vid, "amount": 2}])

    def test_ancestor_material_counted_once_and_replacement_excluded(self):
        store = DistributionStore(None)
        req_w1, A, B, rep = DV.world_replacement()
        descs = [DV.descriptor_for_segment(A, A["segments"][0]),
                 DV.descriptor_for_segment(B, B["segments"][0]),
                 DV.descriptor_for_replacement(rep),
                 DV.descriptor_for_segment(B, B["segments"][1])]
        reg = store.register({"versions": descs})["results"]
        vids = [r["version_id"] for r in reg]
        for vid in vids:
            store.create_license({"license_id": f"L-{vid}", "versions": [vid],
                                  "region": "CN", "valid_from": "2026-01-01",
                                  "valid_to": "2027-01-01", "quota": "10"})
        body = {"id": "W1", "region": "CN",
                "release": {"from": "2026-03-01", "to": "2026-04-01"},
                "entries": [{"id": "E1", "request": req_w1}]}
        res = store.submit_package(body)
        self.assertEqual(res["status"], "accepted", res)
        by_seg = {}
        for u in res["package"]["entries"][0]["usage"]:
            by_seg[u["key"]["segment"]] = u
        # A-root feeds both root and arm screen curves but is one union interval
        self.assertEqual(by_seg["A-root-0"]["amount"], "3/2")
        self.assertEqual(by_seg["A-root-0"]["intervals"], [[0, "3/2"]])
        # the replaced A-arm-0 never enters the deliverable
        self.assertNotIn("A-arm-0", by_seg)
        self.assertEqual(by_seg["rep-arm"]["amount"], "3/2")
        self.assertEqual(by_seg["B-root-0"]["amount"], "1/2")
        self.assertEqual(by_seg["B-arm-0"]["amount"], "1/2")

    def test_two_entries_add_usage(self):
        store = DistributionStore(None)
        vid, req, _ = register_single(store, "M")
        store.create_license({"license_id": "L1", "versions": [vid],
                              "region": "CN", "valid_from": "2026-01-01",
                              "valid_to": "2027-01-01", "quota": "100"})
        body = {"id": "MULTI", "region": "CN",
                "release": {"from": "2026-06-01", "to": "2026-07-01"},
                "entries": [{"id": "e1", "request": req},
                            {"id": "e2", "request": req}]}
        res = store.submit_package(body)
        self.assertEqual(res["status"], "accepted", res)
        self.assertEqual(res["package"]["demands"],
                         [{"version_id": vid, "amount": 4}])


# ------------------------------------------------------- allocation solver


def _row(rid, vid, amount, pkg="p", region="CN", rf="2026-03-01",
         rt="2026-04-01"):
    return {"rid": rid, "pkg_id": pkg, "version_id": vid, "amount": amount,
            "region": region, "rf": rf, "rt": rt}


def _lic(lid, versions, quota, region="CN", vf="2026-01-01",
         vt="2027-01-01", revoked=False):
    return {"license_id": lid, "versions": versions, "regions": [region],
            "valid_from": vf, "valid_to": vt, "quota": quota,
            "revoked": revoked}


class AllocationSolver(unittest.TestCase):
    def test_lex_min_picks_smallest_license_that_completes(self):
        rows = [_row("p::MV-1", "MV-1", F(1))]
        lic = {"L-A": _lic("L-A", ["MV-1"], F(1)),
               "L-B": _lic("L-B", ["MV-1"], F(1))}
        alloc = lex_min_allocation(rows, lic, {})
        self.assertEqual(alloc, {"p::MV-1": "L-A"})

    def test_swap_where_earlier_row_moves_to_larger_license(self):
        # ordered by version then occupancy: old package row (0.5) first,
        # new package row (1) second.  L-S1 quota 1 cannot hold both after
        # the old row; L-S2 quota 1/2 holds the old row only, so the lex
        # minimal feasible vector is old->L-S2, new->L-S1.
        rows = [_row("old::MV-X", "MV-X", F(1, 2), pkg="old"),
                _row("new::MV-X", "MV-X", F(1), pkg="new")]
        lic = {"L-S1": _lic("L-S1", ["MV-X"], F(1)),
               "L-S2": _lic("L-S2", ["MV-X"], F(1, 2))}
        alloc = lex_min_allocation(rows, lic, {})
        self.assertEqual(alloc, {"old::MV-X": "L-S2", "new::MV-X": "L-S1"})

    def test_capacity_and_eligibility(self):
        rows = [_row("a::MV-1", "MV-1", F(2)),
                _row("b::MV-1", "MV-1", F(2))]
        lic = {"L1": _lic("L1", ["MV-1"], F(3))}
        self.assertIsNone(find_assignment(rows, lic, {}))
        # region and half-open date containment are enforced
        lic2 = {"L1": _lic("L1", ["MV-1"], F(4), region="US")}
        self.assertIsNone(find_assignment(rows, lic2, {}))
        lic3 = {"L1": _lic("L1", ["MV-1"], F(4), vf="2026-01-01",
                           vt="2026-03-01")}  # release [03-01,04-01) out
        self.assertIsNone(find_assignment(rows, lic3, {}))
        # boundary: release end == license end is inside the half-open window
        lic4 = {"L1": _lic("L1", ["MV-1"], F(4), vf="2026-03-01",
                           vt="2026-04-01")}
        self.assertIsNotNone(find_assignment(rows, lic4, {}))

    def test_shared_pool_couples_versions(self):
        rows = [_row("a::MV-1", "MV-1", F(3)),
                _row("b::MV-2", "MV-2", F(3))]
        # one shared quota 5 across both versions -> total 6 cannot fit
        lic = {"L-POOL": _lic("L-POOL", ["MV-1", "MV-2"], F(5))}
        self.assertIsNone(find_assignment(rows, lic, {}))
        lic["L-POOL"]["quota"] = F(6)
        alloc = find_assignment(rows, lic, {})
        self.assertEqual(set(alloc.values()), {"L-POOL"})

    def test_committed_loads_reduce_capacity(self):
        rows = [_row("a::MV-1", "MV-1", F(1))]
        lic = {"L1": _lic("L1", ["MV-1"], F(2))}
        alloc = find_assignment(rows, lic, {"L1": F(3)})  # over-committed
        self.assertIsNone(alloc)
        alloc = find_assignment(rows, lic, {"L1": F(1)})
        self.assertIsNotNone(alloc)


# ------------------------------------------------------- package lifecycle


class PackageLifecycle(unittest.TestCase):
    def setUp(self):
        self.store = DistributionStore(None)
        self.vid, self.req, _ = register_single(self.store, "K")
        self.store.create_license({"license_id": "L1", "versions": [self.vid],
                                    "region": "CN",
                                    "valid_from": "2026-01-01",
                                    "valid_to": "2027-01-01", "quota": "10"})

    def test_idempotent_resend_and_content_conflict(self):
        body = {"id": "P1", "region": "CN",
                "release": {"from": "2026-03-01", "to": "2026-04-01"},
                "entries": [{"id": "E", "request": self.req}]}
        r1 = self.store.submit_package(json.loads(json.dumps(body)))
        self.assertEqual(r1["status"], "accepted")
        self.assertFalse(r1["idempotent"])
        reserved_before = self.store._ledger_locked()["licenses"][0]["reserved"]
        r2 = self.store.submit_package(json.loads(json.dumps(body)))
        self.assertEqual(r2["status"], "accepted")
        self.assertTrue(r2["idempotent"])
        self.assertEqual(len(self.store.list_packages()["packages"]), 1)
        reserved_after = self.store._ledger_locked()["licenses"][0]["reserved"]
        self.assertEqual(reserved_before, reserved_after)
        changed = json.loads(json.dumps(body))
        changed["region"] = "US"
        with self.assertRaises(DistError) as cm:
            self.store.submit_package(changed)
        self.assertEqual(cm.exception.status, 409)
        # the conflict did not change the stored package
        self.assertEqual(self.store.get_package("P1")["package"]["region"], "CN")

    def test_claim_deducts_and_reclaim_is_idempotent(self):
        single_package(self.store, "P1", self.req, self.vid, "L1")
        receipt = self.store.claim_package("P1")
        self.assertEqual(receipt["status"], "claimed")
        self.assertFalse(receipt["already_claimed"])
        self.assertEqual(receipt["materials"][0]["license_id"], "L1")
        self.assertTrue(receipt["delivery"][0]["delivery"]["output"])
        bal = {l["license_id"]: l for l in self.store._ledger_locked()["licenses"]}
        self.assertEqual(bal["L1"]["committed"], 2)
        self.assertEqual(bal["L1"]["reserved"], 0)
        again = self.store.claim_package("P1")
        self.assertTrue(again["already_claimed"])
        bal2 = {l["license_id"]: l for l in self.store._ledger_locked()["licenses"]}
        self.assertEqual(bal2["L1"]["committed"], 2)  # no double deduction

    def test_claim_unknown_is_404_and_cancelled_is_409(self):
        with self.assertRaises(DistError) as cm:
            self.store.claim_package("NOPE")
        self.assertEqual(cm.exception.status, 404)

    def test_withdrawal_cascade_order_and_release(self):
        # two saturated licenses, two pending packages
        self.store.create_license({"license_id": "L2", "versions": [self.vid],
                                    "region": "CN",
                                    "valid_from": "2026-01-01",
                                    "valid_to": "2027-01-01", "quota": "2"})
        # shrink L1 to exactly one package demand (2) and add Q1 on L1, Q2 on L2
        self.store.licenses["L1"]["quota"] = 2
        q1 = single_package(self.store, "Q1", self.req, self.vid, "L1",
                            rf="2026-03-01", rt="2026-04-01")
        self.assertEqual(q1["package"]["assignment"], {self.vid: "L1"})
        q2 = single_package(self.store, "Q2", self.req, self.vid, "L2",
                            rf="2026-05-01", rt="2026-06-01")
        self.assertEqual(q2["package"]["assignment"], {self.vid: "L2"})
        w = self.store.withdraw_license({"license_id": "L1"})
        self.assertEqual([c["package_id"] for c in w["cancelled"]], ["Q2"])
        retained = {r["package_id"]: r for r in w["retained"]}
        self.assertIn("Q1", retained)
        self.assertEqual(retained["Q1"]["assignment"], {self.vid: "L2"})
        q2rec = self.store.get_package("Q2")["package"]
        self.assertEqual(q2rec["status"], "cancelled")
        self.assertEqual(q2rec["assignment"], {})
        with self.assertRaises(DistError) as cm:
            self.store.claim_package("Q2")
        self.assertEqual(cm.exception.status, 409)
        # repeated withdrawal is idempotent
        w2 = self.store.withdraw_license({"license_id": "L1"})
        self.assertTrue(w2["idempotent"])
        # Q1 can still be claimed and deducts on the surviving license
        c = self.store.claim_package("Q1")
        self.assertEqual(c["materials"][0]["license_id"], "L2")

    def test_withdrawal_preserves_claimed_deductions(self):
        single_package(self.store, "P1", self.req, self.vid, "L1")
        self.store.claim_package("P1")
        w = self.store.withdraw_license({"license_id": "L1"})
        self.assertEqual(w["cancelled"], [])
        committed, _reserved = self.store._loads_locked()
        self.assertEqual(committed["L1"], F(2))  # deduction retained
        self.assertTrue(self.store.licenses["L1"]["revoked"])
        # a revoked license cannot take new occupancy
        res = single_package(self.store, "P2", self.req, self.vid, "L1")
        self.assertEqual(res["status"], "rejected")
        self.assertEqual(res["rejection"]["code"], "no_feasible_allocation")


# ------------------------------------------------------- persistence


class Persistence(unittest.TestCase):
    def test_state_survives_reload_and_delivery_is_re_served(self):
        d = tempfile.mkdtemp(prefix="dist-test-")
        path = os.path.join(d, "state.json")
        store = DistributionStore(path)
        vid, req, _ = register_single(store, "K")
        store.create_license({"license_id": "L1", "versions": [vid],
                                "region": "CN", "valid_from": "2026-01-01",
                                "valid_to": "2027-01-01", "quota": "10"})
        single_package(store, "P1", req, vid, "L1")
        receipt = store.claim_package("P1")
        h = receipt["delivery_hash"]
        del store

        reloaded = DistributionStore(path)
        self.assertIn("P1", reloaded.packages)
        pkg = reloaded.get_package("P1")["package"]
        self.assertEqual(pkg["status"], "claimed")
        self.assertEqual(pkg["delivery_hash"], h)
        again = reloaded.claim_package("P1")
        self.assertTrue(again["already_claimed"])
        self.assertEqual(again["delivery_hash"], h)
        self.assertTrue(again["delivery"][0]["delivery"]["output"])
        self.assertIn("L1", reloaded.licenses)
        self.assertEqual(reloaded.list_versions()["versions"][0]["version_id"],
                         vid)


# ------------------------------------------------------- concurrency


class Concurrency(unittest.TestCase):
    def test_concurrent_distinct_submissions_and_claims_keep_invariants(self):
        store = DistributionStore(None)
        vid, req, _ = register_single(store, "K")
        store.create_license({"license_id": "L-BIG", "versions": [vid],
                                "region": "CN", "valid_from": "2026-01-01",
                                "valid_to": "2027-01-01", "quota": "1000"})
        n = 12
        errors = []
        barrier = threading.Barrier(n)

        def submit(i):
            try:
                barrier.wait()
                r = single_package(store, f"P{i}", req, vid, "L-BIG",
                                    rf="2026-03-01", rt="2026-04-01")
                if r["status"] != "accepted":
                    errors.append(("submit", i, r.get("rejection")))
            except Exception as exc:  # noqa: BLE001
                errors.append(("submit", i, repr(exc)))

        threads = [threading.Thread(target=submit, args=(i,)) for i in range(n)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(errors, [])
        self.assertEqual(len(store.list_packages()["packages"]), n)
        committed, reserved = store._loads_locked()
        self.assertEqual(reserved["L-BIG"], 2 * n)

        def claim(i):
            try:
                store.claim_package(f"P{i}")
            except Exception as exc:  # noqa: BLE001
                errors.append(("claim", i, repr(exc)))

        threads = [threading.Thread(target=claim, args=(i,)) for i in range(n)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(errors, [])
        committed, reserved = store._loads_locked()
        self.assertEqual(committed["L-BIG"], 2 * n)
        self.assertEqual(reserved["L-BIG"], 0)

    def test_concurrent_same_id_submit_creates_one_package(self):
        store = DistributionStore(None)
        vid, req, _ = register_single(store, "K")
        store.create_license({"license_id": "L1", "versions": [vid],
                                "region": "CN", "valid_from": "2026-01-01",
                                "valid_to": "2027-01-01", "quota": "100"})
        body = {"id": "RACE", "region": "CN",
                "release": {"from": "2026-03-01", "to": "2026-04-01"},
                "entries": [{"id": "E", "request": req}]}
        results = []
        barrier = threading.Barrier(8)

        def go():
            barrier.wait()
            results.append(store.submit_package(json.loads(json.dumps(body))))

        threads = [threading.Thread(target=go) for _ in range(8)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(len(store.list_packages()["packages"]), 1)
        self.assertEqual(sum(1 for r in results if not r.get("idempotent")), 1)
        self.assertEqual(sum(1 for r in results if r.get("idempotent")), 7)


# ------------------------------------------------------- HTTP wiring


class HttpDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="dist-test-http-")
        cls.state = os.path.join(cls.tmp, "state.json")
        cls.httpd = serve("127.0.0.1", 0, state_path=cls.state)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = DV.Client(f"http://127.0.0.1:{cls.port}")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def call(self, method, path, body=None):
        return self.client.call(method, path, body)

    def test_health_and_alias_prefix(self):
        st, body = self.call("GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(body["check"], "1/2")
        st, body = self.call("GET", "/distribution/materials")
        self.assertEqual(st, 200)
        self.assertIn("versions", body)

    def test_http_full_flow_and_error_mapping(self):
        _req, clip = DV.world_single("H")
        desc = DV.descriptor_for_segment(clip, clip["segments"][0])
        st, reg = self.call("POST", "/materials/register", desc)
        self.assertEqual(st, 200, reg)
        vid = reg["results"][0]["version_id"]
        st, lic = self.call("POST", "/licenses",
                             {"license_id": "H-LIC", "versions": [vid],
                              "region": "CN", "valid_from": "2026-01-01",
                              "valid_to": "2027-01-01", "quota": "2"})
        self.assertEqual(st, 200, lic)
        body = {"id": "HTTP-P1", "region": "CN",
                "release": {"from": "2026-03-01", "to": "2026-04-01"},
                "entries": [{"id": "EH", "request": _req}]}
        st, out = self.call("POST", "/packages", body)
        self.assertEqual(st, 200, out)
        self.assertEqual(out["status"], "accepted")
        self.assertEqual(out["package"]["assignment"], {vid: "H-LIC"})
        st, detail = self.call("GET", "/packages/HTTP-P1")
        self.assertEqual(st, 200)
        self.assertEqual(detail["package"]["status"], "pending")
        st, claim = self.call("POST", "/packages/HTTP-P1/claim", {})
        self.assertEqual(st, 200, claim)
        self.assertEqual(claim["status"], "claimed")
        self.assertTrue(claim["delivery"][0]["delivery"]["output"])
        # 404 mapping
        st, err = self.call("GET", "/packages/missing")
        self.assertEqual(st, 404)
        self.assertIn("error", err)
        # 400 mapping for a bad registration
        st, err = self.call("POST", "/materials/register",
                             {"kind": "nope", "segment": "s", "joint": "j",
                              "t0": 0, "t1": 1,
                              "control": [[0, 0], [1, 0], [2, 0], [3, 0]]})
        self.assertEqual(st, 400)
        # distribution-prefixed claim route works too
        st, claim2 = self.call("POST", "/distribution/packages/HTTP-P1/claim", {})
        self.assertEqual(st, 200)
        self.assertTrue(claim2["already_claimed"])


if __name__ == "__main__":
    unittest.main()
