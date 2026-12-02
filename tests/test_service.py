"""HTTP service: routing, exact fraction I/O, error handling."""

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from fractions import Fraction as F

from anim.service import serve

import fixtures as Fx


J = [Fx.joint("root")]


def line_clip(cid, start, end, x0, x1):
    slope = (F(x1) - F(x0)) / (F(end) - F(start))
    return Fx.clip(cid, start, end,
                   {"root": {0: ([F(x0) - slope * F(start), slope], [0])}},
                   J)


class ServiceCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = serve("127.0.0.1", 0)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def call(self, method, path, body=None):
        url = f"http://127.0.0.1:{self.port}{path}"
        data = None
        headers = {}
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def world(self):
        A = line_clip("A", 0, 2, 0, 2)
        B = line_clip("B", 0, 2, 0, 2)
        return {
            "clips": [Fx_clip_spec(A), Fx_clip_spec(B)],
            "candidates": [Fx.candidate(1, "A", "B", (1, 2), F(3, 2))],
            "shot": {"id": "S", "start": "0", "end": "2", "props": []},
        }


def Fx_clip_spec(clip):
    """Serialise a loaded Clip back to request form (exact rationals)."""
    from anim.rational import json_num

    def poly(p):
        return [json_num(c) for c in p]

    segs = []
    for s in clip.segments:
        piece = s.curve.pieces[0]
        segs.append({
            "id": s.seg_id, "joint": s.joint,
            "t0": json_num(s.t0), "t1": json_num(s.t1),
            "control": _control_points(piece, s.t0, s.t1),
        })
    return {
        "clip_id": clip.clip_id,
        "start": json_num(clip.start), "end": json_num(clip.end),
        "joints": [{"name": j, "parent": clip.joints[j].parent}
                   for j in clip.joints_in_order()],
        "segments": segs,
    }


def _control_points(piece, t0, t1):
    from anim.rational import json_num

    def ev(p, t):
        return sum(c * t ** i for i, c in enumerate(p))

    def dv(p, t):
        return sum(i * c * t ** (i - 1) for i, c in enumerate(p) if i)

    h = t1 - t0
    xs = [ev(piece.x, t0), ev(piece.x, t0) + h * dv(piece.x, t0) / 3,
          ev(piece.x, t1) - h * dv(piece.x, t1) / 3, ev(piece.x, t1)]
    ys = [ev(piece.y, t0), ev(piece.y, t0) + h * dv(piece.y, t0) / 3,
          ev(piece.y, t1) - h * dv(piece.y, t1) / 3, ev(piece.y, t1)]
    return [[json_num(x), json_num(y)] for x, y in zip(xs, ys)]


class Health(ServiceCase):
    def test_health(self):
        status, body = self.call("GET", "/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["check"], "1/2")


class Solve(ServiceCase):
    def test_solves_and_returns_exact_rationals(self):
        status, body = self.call("POST", "/shots/solve", self.world())
        self.assertEqual(status, 200, body)
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["objectives"]["replaced_source_segments"], 0)
        self.assertEqual(body["objectives"]["total_abs_stretch_deviation"], 0)
        self.assertEqual(body["junctions"][0]["junction"], "3/2")
        self.assertIn("output", body)

    def test_infeasible_report_has_joint_period_category(self):
        world = self.world()
        world["candidates"][0]["in"]["clip"] = "B"
        # shift B so position no longer matches
        world["clips"][1]["segments"][0]["control"] = [
            ["5", "0"], ["5", "0"], ["6", "0"], ["6", "0"]]
        status, body = self.call("POST", "/shots/solve", world)
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "infeasible")
        self.assertTrue(body["failures"])
        f = body["failures"][0]
        self.assertIn("category", f)
        self.assertIn("joint", f)
        self.assertIn("period", f)

    def test_bad_json_is_400(self):
        url = f"http://127.0.0.1:{self.port}/shots/solve"
        req = urllib.request.Request(url, data=b"{not json",
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
        else:
            self.fail("expected 400")

    def test_unknown_route_is_404(self):
        status, body = self.call("GET", "/nope")
        self.assertEqual(status, 404)


class Curves(ServiceCase):
    def test_query_returns_exact_position_and_velocity(self):
        body = {"request": self.world(),
                "query": {"joint": "root", "times": ["0", "1", "3/2", "2"]}}
        status, out = self.call("POST", "/curves/query", body)
        self.assertEqual(status, 200, out)
        self.assertEqual(out["joint"], "root")
        # times are echoed in the exact form they were asked for
        times = {str(row["time"]): row for row in out["times"]}
        self.assertEqual(times["1"]["position"], [1, 0])
        self.assertEqual(times["3/2"]["position"], ["3/2", 0])
        self.assertEqual(times["1"]["velocity"], [1, 0])
        self.assertEqual(times["2"]["position"], [2, 0])
        self.assertTrue(out["pieces"])

    def test_query_rejects_irrational_time(self):
        body = {"request": self.world(),
                "query": {"joint": "root", "times": ["1.4142135623730951"]}}
        # a decimal is an exact rational, so this is accepted as 1.414...
        status, out = self.call("POST", "/curves/query", body)
        self.assertEqual(status, 200)
        # a genuinely non-rational literal is refused
        body["query"]["times"] = ["sqrt(2)"]
        status, out = self.call("POST", "/curves/query", body)
        self.assertEqual(status, 400)

    def test_query_outside_output_is_422(self):
        body = {"request": self.world(),
                "query": {"joint": "root", "times": ["5"]}}
        status, out = self.call("POST", "/curves/query", body)
        self.assertEqual(status, 422)

    def test_unknown_joint_is_404(self):
        body = {"request": self.world(),
                "query": {"joint": "nope", "times": ["1"]}}
        status, out = self.call("POST", "/curves/query", body)
        self.assertEqual(status, 404)


class Signoffs(ServiceCase):
    def test_capture_then_check_round_trip(self):
        status, sig = self.call("POST", "/signoffs/capture", {
            "request": self.world(),
            "query": {"joint": "root", "from": "0", "to": "3/2",
                      "signature": "sig-1", "reviewer": "alice",
                      "revision": 1}})
        self.assertEqual(status, 200, sig)
        self.assertEqual(sig["signature"], "sig-1")
        self.assertEqual([s["joint"] for s in sig["segments"]], ["root"])

        status, check = self.call("POST", "/signoffs/check", {
            "request": self.world(), "signatures": [sig]})
        self.assertEqual(status, 200, check)
        self.assertTrue(check["results"][0]["reusable"])

    def test_check_reports_curve_change(self):
        status, sig = self.call("POST", "/signoffs/capture", {
            "request": self.world(),
            "query": {"joint": "root", "from": "0", "to": "2",
                      "signature": "sig-1", "reviewer": "alice",
                      "revision": 1}})
        self.assertEqual(status, 200, sig)
        world2 = self.world()
        # change A's motion but keep it stitching (B matches at the junction)
        # A and B both move as x = 3t/2, so they still stitch exactly at 3/2,
        # but the screen curve over [0,2] differs from the signed one
        # both clips move as x = (3/2)t, so they still stitch exactly at the
        # 3/2 junction, but the screen curve differs from the signed x = t
        A_new = line_clip("A", 0, 2, 0, 3)
        B_new = line_clip("B", 0, 2, 0, 3)
        world2["clips"] = [Fx_clip_spec(A_new), Fx_clip_spec(B_new)]
        world2["candidates"][0]["overlap"] = ["1", "2"]
        world2["candidates"][0]["junction"] = "3/2"
        status, check = self.call("POST", "/signoffs/check", {
            "request": world2, "signatures": [sig]})
        self.assertEqual(status, 200, check)
        row = check["results"][0]
        self.assertFalse(row["reusable"])

    def test_review_confirm_honours_revision(self):
        status, sig = self.call("POST", "/signoffs/capture", {
            "request": self.world(),
            "query": {"joint": "root", "from": "0", "to": "2",
                      "signature": "sig-1", "reviewer": "alice",
                      "revision": 1}})
        self.assertEqual(status, 200, sig)
        status, out = self.call("POST", "/review/confirm", {
            "request": self.world(),
            "review": {"reviewer": "alice", "revision": 2},
            "signature": sig,
            "current_revision": 2})
        self.assertEqual(status, 200, out)
        self.assertFalse(out["confirmed"])

        status, out = self.call("POST", "/review/confirm", {
            "request": self.world(),
            "review": {"reviewer": "alice", "revision": 1},
            "signature": sig,
            "current_revision": 1})
        self.assertEqual(status, 200, out)
        self.assertTrue(out["confirmed"], out)


if __name__ == "__main__":
    unittest.main()
