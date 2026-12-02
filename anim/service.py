"""Local HTTP service exposing the exact animation stitcher.

Endpoints (all JSON, all exact rationals as ``"p/q"`` strings):

``GET  /health``
    Liveness plus an arithmetic self-check.

``POST /shots/solve``
    Body: a full shot request (clips, candidates, shot).
    Response: the optimal plan, or an ``infeasible`` report naming the
    failing joint(s), period(s) and constraint category.

``POST /curves/query``
    Body: a shot request plus a plan (or ``solve: true`` to solve first) and
    a query describing a joint and a set of shot times.
    Response: exact position and velocity at each time, plus the exact
    piecewise polynomials.  Times must be rational literals; nothing is
    evaluated in floating point.

``POST /signoffs/check``
    Body: a new shot request + plan/output, and a list of signatures.
    Response: per signature, whether it is reusable and, if not, whether the
    geometry or the lineage (or both) changed.

``POST /signoffs/capture``
    Body: a shot request, a joint and a period.
    Response: a ready-to-store signature of the current output.

``POST /review/confirm``
    Body: a shot request, a revision, a reviewer and one signature.
    Response: confirmation only if the curve is still equivalent in the
    current output.

Distribution clearance (see ``anim/distribution.py``; also mounted under
``/distribution/...``):

``POST /materials/register``, ``GET /materials``
    Immutable content-addressed material versions (original segments or
    replacement segments), keyed by kind/clip/segment/joint/time/controls.

``POST /licenses``, ``GET /licenses``, ``POST /licenses/withdraw``
    Unique licences covering version ids with region, half-open date range
    and a shared rational shot-duration quota; withdrawal runs the
    occupancy-order cancellation cascade.

``POST /packages``, ``GET /packages``, ``GET /packages/<id>``,
``POST /packages/<id>/claim``
    Distribution packages with frozen solved deliveries and exact usage;
    atomic lex-min quota allocation over pending packages; claim formally
    deducts and re-serves the frozen curves.

The server binds to loopback by default and takes a ``--port``; it is meant
for local verification, not for exposure.  ``serve(..., state_path=...)``
attaches a ``DistributionStore``; ``None`` keeps distribution state in memory.
"""

import json
import sys
import traceback
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import distribution as dist
from . import material, output as out_mod, plan as plan_mod, signing
from .rational import json_num, to_frac


MAX_BODY = 16 * 1024 * 1024


class ApiError(Exception):
    def __init__(self, status, message, detail=None):
        self.status = status
        self.message = message
        self.detail = detail or {}
        super().__init__(message)


# ---------------------------------------------------------------- helpers


def _jsonable(v):
    if isinstance(v, Fraction):
        return json_num(v)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def build_world(request):
    """Parse a shot request into (clips, replacements, shot)."""
    if not isinstance(request, dict):
        raise ApiError(400, "request must be a JSON object")
    if "clips" not in request:
        raise ApiError(400, "request needs 'clips'")
    if "shot" not in request:
        raise ApiError(400, "request needs 'shot'")
    replacements = {}
    for spec in request.get("replacements", []):
        rep = material.load_replacement(spec)
        replacements[rep.rep_id] = rep
    clips = material.load_clips(request["clips"])
    shot = plan_mod.load_shot(request, clips, replacements)
    return clips, replacements, shot


def solve(request):
    clips, replacements, shot = build_world(request)
    solver = plan_mod.Solver(shot)
    result = solver.solve()
    if result is None:
        failures = solver.final_report()
        return {"status": "infeasible",
                "failures": failures}, None, None
    out = out_mod.assemble(result, shot)
    problems = out.failures
    problems += out_mod.verify_overlaps(result, shot)
    problems += out_mod.verify_continuity(result, shot, out)
    if problems:
        # A legal plan always verifies; this indicates an internal error.
        raise ApiError(500, "assembled plan failed verification",
                       {"failures": [f.to_json() for f in problems]})
    body = result.to_json()
    body["output"] = out.to_json()
    return body, result, (shot, out)


def _depths(clips):
    depths = {}
    for clip in clips.values():
        for joint in clip.joints:
            depths.setdefault(joint, 0)
            d = 0
            cur = clip.joints[joint].parent
            while cur is not None:
                d += 1
                cur = clip.joints[cur].parent
            depths[joint] = max(depths[joint], d)
    return depths


# --------------------------------------------------------------- routes


def route(handler, method, path, body):
    if path == "/health":
        return {"status": "ok",
                "check": str(Fraction(1, 3) + Fraction(1, 6))}
    if path == "/shots/solve":
        result, _plan, _ctx = solve(body)
        return result
    if path == "/curves/query":
        return curves_query(body)
    if path == "/signoffs/check":
        return signoffs_check(body)
    if path == "/signoffs/capture":
        return signoffs_capture(body)
    if path == "/review/confirm":
        return review_confirm(body)
    if _is_distribution_path(path):
        store = getattr(handler.server, "distribution", None)
        if store is None:  # direct route() use without serve() wiring
            store = dist.DistributionStore(None)
            try:
                handler.server.distribution = store
            except Exception:  # noqa: BLE001 - server may be a stub
                pass
        return dist.route(store, method, path, body)
    raise ApiError(404, f"no route {path!r}")


def _is_distribution_path(path):
    return (path.startswith("/materials") or path.startswith("/licenses")
            or path.startswith("/packages")
            or path.startswith("/distribution/")
            or path in ("/materials", "/licenses", "/packages",
                        "/distribution"))


def _world_and_output(body):
    request = body.get("request")
    if request is None:
        raise ApiError(400, "body needs 'request'")
    clips, replacements, shot = build_world(request)
    if body.get("solve", True):
        result = plan_mod.Solver(shot).solve()
        if result is None:
            raise ApiError(422, "the request is infeasible")
        out = out_mod.assemble(result, shot)
        if out.failures:
            raise ApiError(500, "assembled plan failed verification",
                           {"failures": [f.to_json() for f in out.failures]})
        return clips, shot, out
    raise ApiError(400, "only solve=true is supported")


def curves_query(body):
    clips, shot, out = _world_and_output(body)
    query = body.get("query") or {}
    joint = query.get("joint")
    if joint is None:
        raise ApiError(400, "query needs 'joint'")
    if joint not in out.joints:
        raise ApiError(404, f"joint {joint!r} is not in the output")
    times = query.get("times", [])
    result_times = []
    for t in times:
        tq = to_frac(t, "query.time")
        try:
            pos, vel = out.value_at(joint, tq)
        except KeyError:
            raise ApiError(422, f"time {tq} is outside the output")
        result_times.append({"time": json_num(tq),
                             "position": [json_num(pos[0]), json_num(pos[1])],
                             "velocity": [json_num(vel[0]), json_num(vel[1])]})
    piece_body = []
    for op in out.joints[joint]:
        piece_body.append({
            "from": json_num(op.piece.t0), "to": json_num(op.piece.t1),
            "x": [json_num(c) for c in op.piece.x],
            "y": [json_num(c) for c in op.piece.y],
            "sources": dict(sorted(op.sources.items())),
        })
    return {"joint": joint, "times": result_times, "pieces": piece_body}


def _parse_signatures(specs):
    return [signing.load_signoff(s) for s in specs]


def signoffs_check(body):
    clips, shot, out = _world_and_output(body)
    sigs = _parse_signatures(body.get("signatures", []))
    depths = _depths(clips)
    rows = []
    for so in sigs:
        ok, report = signing.check_reusable(so, out, shot)
        rows.append({"signature": so.sig_id, "joint": so.joint,
                     "period": [json_num(so.t0), json_num(so.t1)],
                     "reusable": ok, "report": report})
    return {"results": rows}


def signoffs_capture(body):
    clips, shot, out = _world_and_output(body)
    query = body.get("query") or {}
    joint = query.get("joint")
    if joint is None:
        raise ApiError(400, "query needs 'joint'")
    lo = to_frac(query["from"], "query.from")
    hi = to_frac(query["to"], "query.to")
    depths = _depths(clips)
    so = signing.sign_off_from_output(
        out, joint, lo, hi, query.get("signature", "sig"),
        query.get("reviewer"), query.get("revision", 0))
    return so.to_json(depths)


def review_confirm(body):
    clips, shot, out = _world_and_output(body)
    review = body.get("review") or {}
    sig = body.get("signature")
    if sig is None:
        raise ApiError(400, "body needs 'signature'")
    so = signing.load_signoff(sig)
    session = signing.ReviewSession(review.get("reviewer"),
                                    review.get("revision"), out, shot)
    ok, report = session.confirm(so, body.get("current_revision"))
    return {"confirmed": ok, "report": report}


# --------------------------------------------------------------- server


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "ExactStitcher/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise ApiError(413, "body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, f"invalid JSON: {exc}")

    def _send(self, status, payload):
        data = json.dumps(_jsonable(payload)).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method):
        path = self.path.split("?", 1)[0]
        try:
            if method == "POST":
                body = self._read_json()
            else:
                body = {}
            result = route(self, method, path, body)
            self._send(200, result)
        except ApiError as exc:
            self._send(exc.status, {"error": exc.message,
                                    "detail": _jsonable(exc.detail)})
        except dist.DistError as exc:
            self._send(exc.status, {"error": exc.message,
                                    "detail": _jsonable(exc.detail)})
        except (material.MaterialError, plan_mod.PlanError,
                signing.SignatureError, ValueError) as exc:
            self._send(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - report, do not crash
            traceback.print_exc()
            self._send(500, {"error": "internal error",
                             "detail": str(exc)})


def serve(host="127.0.0.1", port=8765, state_path=None):
    """Start the HTTP server.

    ``state_path`` points at the JSON file used to persist the distribution
    registry (versions, licenses, packages).  ``None`` keeps the distribution
    state in memory only (used by the unit tests).
    """
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.distribution = dist.DistributionStore(state_path)
    return httpd
