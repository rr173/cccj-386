# Exact stitching for 2-D animation

A local service and library that assembles a deliverable camera shot out of
authored motion fragments. Everything that decides legality — junction
continuity, prop containment, retiming choice, sign-off reuse — is computed in
exact rational arithmetic. There is no floating-point tolerance anywhere in the
decision path, and no sampling is used to judge a constraint.

## What the input is

* **Clips** — one authored fragment each, with its own time axis. A clip
  animates a set of named joints arranged in a forest (`parent` links), and each
  joint's motion is a contiguous sequence of cubic Bézier pieces (rational time
  and rational control points).
* **Screen space** — a joint is drawn by 2-D translation only, so
  `screen(J) = local(J) + screen(parent(J))`. Screen position is what must be
  continuous and what props constrain.
* **Candidates** — each offers a stitch between an outgoing and an incoming
  clip, with an overlap period, a fixed handover time inside it, and a finite
  set of allowed linear retimings per side. Each side may also offer
  replacement curves for specific joints.
* **Props** — axis-aligned rectangles that a named joint must stay inside, in
  screen space, for the whole of a required time interval (endpoints included).
* **Sign-offs** — a reviewer's approval of one joint's *screen* curve over one
  signed period, together with the exact source segment ids that produced it.

## How a shot is chosen

A plan is a chain of candidates at strictly increasing junction times
`start < j0 < … < end`. The placement between two junctions is driven by one
clip with one retiming; a clip shared by two candidates gets a *single*
retiming that both candidates offer, which is what prevents two adjacent
stitches from giving the same joint different output over the same overlap.
The assembled curves are then re-checked: every junction is verified for exact
position and exact shot-time velocity continuity, and adjacent candidates'
output is compared for exact polynomial equality over their shared overlap.

`retiming` is the affine map `local(t) = offset + stretch * t`, `stretch > 0`.
`stretch == 1` is authored speed; the cost is `|stretch - 1|`.

Selection is lexicographic:
1. fewest replaced source segments,
2. smallest total `|stretch - 1|`,
3. ascending candidate numbers and replacement segment ids.

Criteria 1 and 2 are additive over placements, so a memoised DAG search finds
their exact optimum; criterion 3 is then resolved by taking the smallest
tie-breaking successor that still admits an optimal completion.

When nothing is legal, the response names the failing joint, the exact period,
and the constraint category: `position`, `velocity`, `retiming`/`coverage`,
`prop`, `overlap_output`, `hierarchy`, or `overlap`.

## Prop containment without sampling

On each screen piece, a prop asks four closed-interval polynomial inequalities
(`x - xmin >= 0`, `xmax - x >= 0`, and the same in `y`). A cubic attains its
extrema on a closed interval at an endpoint or at a real root of its
derivative — a quadratic. `anim.polyexact` solves that quadratic exactly: a
rational root is returned as a `Fraction`, an irrational root as an exact surd
plus an exact sign test. So the decision is complete over the finitely many
critical points, endpoints are included, and a dip narrower than any sampling
grid is still caught. The tests include a cubic whose extrema are irrational
and a violation only `10**-12` wide.

## Sign-offs and re-signing

A signature records, over its period, the exact screen polynomial on each
sub-interval **and** the source id of every joint in the ancestor chain (the
signed joint plus each ancestor). A signature is reusable for a new shot only
when, over the whole period, the new output's screen curve is piecewise
mathematically identical *and* the source-id sequence is identical. This is
why a parent change forces the child to be re-signed even when the child's own
local curve is untouched: the child's screen curve is the sum along the chain,
so both its geometry and its recorded sources change. A change that alters
only lineage (a mathematically identical replacement with a different id) also
blocks reuse.

Concurrent review is revision-bound. A confirmation is accepted only when the
session's revision is still current, the signature was made against that same
revision, the curve is still equivalent, and the confirming reviewer is the one
who signed. Anything else is reported as stale / changed and must be re-signed.

## Layout

```
anim/rational.py     exact scalar parsing and JSON number formatting
anim/polyexact.py    polynomials, exact roots of degree <= 3, closed-interval signs
anim/curve.py        piecewise-cubic curves, Bézier input, affine composition
anim/material.py     clips, joints, props, segment validation
anim/placed.py       retiming and placement
anim/candidates.py   candidates, replacements, screen composition + lineage
anim/props.py        exact prop containment
anim/plan.py         candidate decoding and the exact solver
anim/output.py       assembled output, overlap + continuity verification
anim/signing.py      signatures, reuse, concurrent review
anim/service.py      local HTTP API
anim/failures.py     structured failures
tools/serve.py       start the service
tools/validate.py    reproducible end-to-end validation battery
tools/fixturegen.py  helpers for authoring exact fixtures
tests/               unit and integration tests
run_tests.py         run the whole suite
```

## Running

```sh
python3 run_tests.py                 # unit + integration tests
python3 tools/validate.py            # reproducible validation battery
python3 tools/validate.py --json     # same, machine readable

python3 tools/serve.py --port 8765   # start the local service
curl -s localhost:8765/health
curl -s -X POST localhost:8765/shots/solve -d @request.json
```

All endpoints take and return JSON; every rational is written as an exact
`"p/q"` string (integers stay integers), so a client can never receive a
rounded value.

### API

| endpoint | purpose |
| --- | --- |
| `GET /health` | liveness and an arithmetic self-check |
| `POST /shots/solve` | solve a shot; returns the optimal plan or an infeasible report |
| `POST /curves/query` | exact position/velocity at rational times, plus the exact piecewise polynomials |
| `POST /signoffs/check` | whether each signature is still reusable, and why not |
| `POST /signoffs/capture` | capture the current output as a signature |
| `POST /review/confirm` | confirm a signature against the current revision |

## Request shape

```json
{
  "shot": {"id": "S", "start": "0", "end": "2",
           "props": [{"id": "box", "joint": "arm",
                      "box": ["-1", "5", "-1", "5"],
                      "from": "0", "to": "2"}]},
  "clips": [
    {"clip_id": "A", "start": 0, "end": 2,
     "joints": [{"name": "root", "parent": null},
                {"name": "arm", "parent": "root"}],
     "segments": [
       {"id": "A-root-0", "joint": "root", "t0": 0, "t1": 2,
        "control": [[0, 0], [2, 0], [4, 0], [6, 0]]},
       {"id": "A-arm-0", "joint": "arm", "t0": 0, "t1": 2,
        "control": [[0, 1], [1, 1], [1, 1], [0, 1]]}
     ]}
  ],
  "replacements": [
    {"id": "rep-arm", "joint": "arm", "t0": "0", "t1": "2",
     "control": [["-3/2", 0], ["-1/6", 0], ["7/6", 0], ["5/2", 0]]}
  ],
  "candidates": [
    {"candidate": 1,
     "out": {"clip": "A",
             "retimes": [{"stretch": "1", "offset": "0"}],
             "replacements": {"arm": ["rep-arm"]}},
     "in":  {"clip": "B", "retimes": [{"stretch": "1", "offset": "0"}]},
     "overlap": ["1", "2"], "junction": "3/2"}
  ]
}
```

`control` is a cubic Bézier in the clip's own time axis. A retiming is
`local = offset + stretch*shot`; `{"anchor": v}` may be given instead of
`offset`, where `anchor` is the local time reached at the junction.

## Exactness notes

* Source scalars may be integers, exact decimal strings, `"p/q"` strings, or
  JSON floats. A float is read through its decimal spelling (`1.15` → `23/20`),
  never as the nearest binary double. Booleans and non-finite floats are
  rejected rather than coerced.
* Curve equality is polynomial coefficient equality after refining both sides
  at all breakpoints; no tolerance is applied, so `1e-12` differences are real
  differences.
* The only place a rational is produced by search rather than algebra is the
  *reported witness* time for a prop violation. It comes from an exact bisection
  that only ever asks the exact decision predicate, so it is guaranteed to be a
  genuinely violating point; it is diagnostics, never a decision.

## Verification

`run_tests.py` runs 101 tests: the exact polynomial/root core (irrational
extrema, exact touches, sub-grid dips), curve composition and retiming, clip
validation, prop containment (including violations narrower than any sampling
grid and at irrational critical points), junction C0/C1, planner selection
order and tie-breaking, overlap consistency (including a hand-built illegal
plan the verifier must reject), signing and parent-change re-signing,
concurrency/revision rules, the HTTP API, and the validation harness itself.

`tools/validate.py` is the reproducible end-to-end battery. It drives the same
code path as the service across eleven scenarios and, for every feasible shot,
independently re-checks exact continuity, exact overlap agreement, prop
containment by dense rational sampling, and signature reuse; for every
infeasible shot it checks that the report names a joint, an exact period and a
category. `--json` gives a machine-readable result suitable for a CI gate.
