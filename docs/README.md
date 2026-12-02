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
anim/distribution.py material versions, licences, packages, allocation
anim/failures.py     structured failures
tools/serve.py       start the service (--state for durable distribution state)
tools/validate.py    reproducible end-to-end validation battery
tools/distribution_validate.py
                     reproducible HTTP battery for the clearance flow
tools/fixturegen.py  helpers for authoring exact fixtures
tests/               unit and integration tests (incl. test_distribution.py)
run_tests.py         run the whole suite
```

## Running

```sh
python3 run_tests.py                 # unit + integration tests (125 tests)
python3 tools/validate.py            # reproducible stitcher validation battery
python3 tools/distribution_validate.py  # HTTP battery for the clearance flow
python3 tools/validate.py --json     # same, machine readable
python3 tools/distribution_validate.py --json

python3 tools/serve.py --port 8765   # start the local service
curl -s localhost:8765/health
curl -s -X POST localhost:8765/shots/solve -d @request.json
```

`tools/distribution_validate.py` starts its own server on an ephemeral port
with a fresh state file, runs 94 exact HTTP checks (usage accounting, lex-min
licence allocation and quota adjustment, capacity rejection, concurrent
idempotency, withdrawal cascade, two real process restarts and post-restart
claim), and exits non-zero on any failure.  `--state-dir DIR` keeps the state
and server log for inspection; `--json` emits the machine-readable report.

The distribution state defaults to `var/distribution-state.json` next to the
repository (override with `--state PATH` or `DISTRIBUTION_STATE`; pass
`--state ""` for in-memory state).  Every committed mutation is persisted
atomically, so a restart restores versions, licences and packages and can
re-serve the frozen deliveries of claimed packages.

### Distribution API

All endpoints take and return JSON with exact rationals as `"p/q"` strings
(integers stay integers).  The same routes are also mounted under
`/distribution/...` (e.g. `GET /distribution/materials`).

| endpoint | purpose |
| --- | --- |
| `POST /materials/register` | register one immutable material version descriptor, a list, or `{"versions": [...]}`; identical content returns the existing `MV-nnnn` id (`duplicate: true`) |
| `GET /materials` | list registered versions with their identity tuples |
| `POST /licenses` | create a unique licence covering version ids, `region`/`regions`, half-open `[valid_from, valid_to)` dates and a shared rational `quota` of shot seconds |
| `GET /licenses` | list licences with `quota` / `committed` / `reserved` / `available` balances |
| `POST /licenses/withdraw` | withdraw a licence and run the occupancy-order cancellation cascade |
| `POST /packages` | submit a distribution package (`id`, `region`, `release:{from,to}` half-open, `entries:[{id, request:<shot request>}]`); freezes the solved curves and usage, reserves quota atomically, returns `accepted` with the lex-min allocation or a structured `rejected` report |
| `GET /packages` | list packages with status, demands and current assignment |
| `GET /packages/<id>` | full record including frozen deliveries, per-material usage, assignment and events |
| `POST /packages/<id>/claim` | claim a pending package: deliver the frozen curves with per-material amounts and licence ids and formally deduct quota; idempotent for an already claimed package; `409` for a cancelled one |

A rejected package reports one of three clearance failures:
`shot_composition` (which entry/shot and the exact solver failures),
`unregistered_materials` (the full identity descriptor of every used but
unregistered version, plus where and how much it is used), or
`no_feasible_allocation` (the demand/licence capacity picture).  Rejected
requests create no package and change no ledger.  Re-sending the same id with
the same semantic request is idempotent; reusing an id with different content
is `409`.

See the **Distribution clearance** chapter below for the accounting and
allocation rules, and `anim/distribution.py` for the implementation.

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

## Distribution clearance (发行包清权)

On top of the stitcher, the service runs a rights-clearance workflow for
batches of finished shots.  Everything is exact rational arithmetic and every
state change is serialised under one lock and persisted atomically.

### Material versions

An authorised registrar registers an **immutable material version** for one
original clip segment (`"kind": "original"`, with its owning `clip`/片段号) or
one replacement segment (`"kind": "replacement"`).  The version identity is the
tuple

```
(kind, clip?, segment 段号, joint 关节, t0, t1, four Bezier controls)
```

with all rationals compared by numeric value (`"2/3"`, `0.6666…` spellings
that are exactly equal, and integers all coincide).  The server assigns
`MV-0001`, `MV-0002`, … in first-registration order; re-registering the same
tuple returns the same id with `duplicate: true`.  A new content revision under
the same segment number (different time range or controls) is a distinct
version and can be licensed separately.  A descriptor echoed in an
`unregistered_materials` rejection is exactly the body accepted by
`/materials/register`, so the clearance loop is self-serving.

### Usage measurement

When a package is submitted, each entry's shot request is solved with the
existing exact solver and the chosen plan, its assembled delivery curves and
its actual source lineage are **frozen** in the package record.  Usage is read
from the plan's placements: for every composed screen piece, each lineage
source contributes its shot-time interval.  Intervals of the same version are
union-merged, so:

* an ancestor segment feeding several joints' screen curves counts once;
* overlapping or touching uses inside one entry count once;
* a source the optimal plan replaced (e.g. an original arm segment when a
  replacement is chosen) is not counted;
* amounts add across the package's entries and across packages.

The amount is the union length in exact shot-time units (rational seconds),
and the frozen record keeps the per-interval lists and source ids.

### Licences and allocation

A licence has a unique id, covers a set of version ids, one region (or a list),
a half-open validity window `[valid_from, valid_to)` of calendar days and one
shared rational `quota` of shot duration for **all covered versions**.  A
package's total demand for one version is a single indivisible row assigned to
exactly one licence; a package is accepted only when the whole set of pending
packages has a joint feasible assignment under

* version coverage, region membership and release-interval containment
  (`[release.from, release.to) ⊆ [valid_from, valid_to)`);
* `committed (claimed) + Σ reserved rows ≤ quota` per licence.

Submission reserves the package atomically with the global allocation; the
new request may reshuffle the licences of older pending packages.  The
adopted allocation is the **lexicographically smallest licence-id vector**:
demand rows are ordered by version id (then occupancy order), and each row
takes the smallest licence id that still admits a feasible completion of the
remaining rows (an exact rational backtracking solver with MRV and memo).  If
no joint allocation exists the whole submission is rejected and nothing is
occupied.

Claiming a package delivers the frozen plan/curves per entry together with the
per-material amounts and the assigned licence ids, and moves the reservation
into a permanent deduction.  Re-claiming an already claimed package returns
the same receipt; a cancelled package is `409`.

### Withdrawal, cancellation and restart

Withdrawing a licence marks it revoked and keeps every claimed package and
its deduction.  Pending packages are then walked in successful-occupancy order:
a package is retained when the trial set (the packages retained so far plus
this one) still has a feasible joint allocation with the surviving licences;
otherwise it is cancelled and all its reservations are released.  The retained
set receives the canonical lex-min re-allocation.  Cancelled packages cannot
be claimed; the caller re-applies with a new package id (the old id stays
queryable and a same-id resend returns the cancelled record).  Withdrawing an
already revoked licence is idempotent.

Because all state is persisted as JSON (rationals as `"p/q"` strings), a
restart restores package statuses and assignments and can re-serve the exact
frozen deliveries of claimed packages.  Concurrent claim/submit/withdraw
requests are linearised by the store lock; each operation is all-or-nothing,
and the HTTP battery exercises concurrent same-id submission and concurrent
claim to prove exactly-once occupancy and deduction.

A compact HTTP walkthrough covering usage numbers, the pending-package
quota swap, the withdrawal cascade and restart claim is
`tools/distribution_validate.py` (94 assertions; spawns and restarts its own
server).

## Verification

`run_tests.py` runs 125 tests: the exact polynomial/root core (irrational
extrema, exact touches, sub-grid dips), curve composition and retiming, clip
validation, prop containment (including violations narrower than any sampling
grid and at irrational critical points), junction C0/C1, planner selection
order and tie-breaking, overlap consistency (including a hand-built illegal
plan the verifier must reject), signing and parent-change re-signing,
concurrency/revision rules, the HTTP API, the validation harness itself, and
the distribution registry/allocation/withdrawal/persistence/concurrency
module and its HTTP wiring (`tests/test_distribution.py`, 24 tests).

`tools/validate.py` is the reproducible end-to-end battery. It drives the same
code path as the service across eleven scenarios and, for every feasible shot,
independently re-checks exact continuity, exact overlap agreement, prop
containment by dense rational sampling, and signature reuse; for every
infeasible shot it checks that the report names a joint, an exact period and a
category. `--json` gives a machine-readable result suitable for a CI gate.

`tools/distribution_validate.py` is the matching HTTP battery for the
clearance flow: it registers versions and licences, submits packages, asserts
exact usage and the lex-min allocation including a pending-package licence
swap, verifies atomic capacity rejection and concurrent exactly-once
submission/claim, restarts the server twice from the persisted state, drives
the withdrawal cascade (order-based cancellation and release), and
re-applies with a new id before a final restart check. It exits non-zero on
any failed assertion and supports `--json` and `--state-dir`.
