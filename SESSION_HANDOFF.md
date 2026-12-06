# Resume AI digital twin

The user requested saving the session before exiting and retrying Docker later.
Resume from the repository root.

## Working agreement

The user authorized agent writers and separate reviewers. Continue that workflow.
No paid API is required. Dataset files belong to UPC and stay git-ignored.
The user approved the M5 pilot. Calibration and the preregistered held-out M5
comparison are complete. Continue with the findings and decide whether to add
a separately preregistered low-load block.

M6's Project 4 integration dry run is now complete. Docker/Batfish access was restored, and the
local twin `/predict` endpoint was exercised with the frozen `m3-full.pt` SHA. The 30 ms
illustrative profile passed all five candidate flows; the 20 ms profile breached on four flows
and was rejected; an unavailable twin endpoint was inconclusive and rejected. Project 4's full
suite passed 54 tests. No network config was applied. Continue to M7; do not describe the
illustrative Project 4 link/traffic assumptions as calibrated or the point prediction as an SLA.

## Completed work

- M1 has sample conversion, batching, archive diagnostics, atomic versioned caches,
  and a complete census. All 543 archives reconciled to 12,666 samples and
  38,305,060 active flows, with nine masked delay labels.
- M2 has M/M/1, M/D/1, and a learned histogram gradient-boosted path baseline,
  plus pooled and graph-macro evaluation with own and shared coverage.
- M3 has the PyTorch flow/queue/link GNN, training and restricted checkpoint
  loading, and a full frozen held-out comparison. Eight CPU epochs selected
  epoch 1 at 17.0925% validation MAPE. GNN test MAPE was 19.295% on all eligible
  flows and 16.630% on shared flows. Learned baseline scored 11.855% on all
  eligible flows and 9.585% on shared flows. The original TensorFlow checkpoint
  has not been evaluated. MPS was unavailable in this assistant session.
- M4 has immutable native-unit scenarios, traffic scaling, directed capacity
  changes, link removal with deterministic rerouting, both predictors and
  POST /what-if. Actual fitted predictors matched direct and in-process ASGI
  responses. Sandbox socket binding prevented a live HTTP server check.
  Latency results are in runs/m4-latency.json.
- M5 has timestamped UDP tooling, isolated Containerlab orchestration,
  upstream pcap capture, periodic queue snapshots, clock/route evidence,
  validity checks, preflight reporting, and tests. Three calibration repeats
  are complete; held-out model-to-lab evaluation has been scored.

## Current M5 status

Docker is responding from the project terminal (Docker 29.10.1,
desktop-linux). Three valid five-flow calibration manifests completed all six
trials and cleanup:

- `runs/m5-calibration/twin-pilot-beb9a3742e16/manifest.json`
- `runs/m5-calibration/twin-pilot-70214bafe7b7/manifest.json`
- `runs/m5-calibration/twin-pilot-d8638111fe13/manifest.json`

The `5dea47623e38` attempt is preserved as rejected after a realtime clock
step invalidated a pcap delay. Freeze 0.1 seconds/native unit, 20,000 capacity
bits/native, and 1,040-bit packets for held-out evaluation. Isolated service
was 5.294–5.376 ms and backlogged median spacing 5.165–5.250 ms versus 5.200 ms
expected. Queue fill repeatedly showed 30 admitted probes, but capture taps
cannot distinguish waiting from in-service occupancy; the nominal 31,200-bit
buffer mapping remains approximate.

The frozen GNN checkpoint is `checkpoints/m3-full.pt`, SHA-256
`29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df`.
The model scenario, code hashes, score rules, and five-block load order are in
`runs/m5-heldout/plan.json`; original scored outcomes are in
`runs/m5-heldout/results.json`. The separate low-load supplement passed and is
combined in `runs/m5-heldout/low-supplement-results.json`. Router-delay MAE is
0.608 ms low (four original valid blocks plus supplement), 0.106 ms mid (5/5),
and 21.361 ms near (5/5). All 15,359 attempted packets were delivered. The
supplement was collected after the randomized blocks, so its combined low
estimate is exploratory. The original block-01 low trial remains invalid under
the runner's 4.68 ms minimum (observed 4.473 ms); the parent plan omitted this
gate from its acceptance list. See `docs/M5_HELDOUT_FINDINGS.md`.

## Resume commands

Run from the repository root if checking Docker or reproducing calibration.

```bash
docker context show
docker info
.venv/bin/python scripts/run_lab_pilot.py --preflight
.venv/bin/python scripts/run_lab_pilot.py --live
```

Only run the last command after preflight is ready. The runner reuses local
netchange-host:1 and ghcr.io/srl-labs/clab:0.83.0 images. Project 4, adjacent at
`../AI network-change assistant with pre-deployment verification`, has the
host image Dockerfile in lab/host. The pilot has a unique name and dedicated
sender/router/receiver containers. Its cleanup targets that pilot.

Review the actual script and docs before live execution. Most checks so far
used injected socket, clock, capture and Docker fixtures because live access
was denied. Verify container creation, image binaries, kernel qdisc support,
clock identities, actual routes and packet delivery on the first live run.

## Pilot boundaries

The bottleneck is TBF at 2 Mbit/s with a 4,096-byte burst and child bfifo
limited to 16,000 bytes. It runs low and near-capacity CBR cases using a
1,000-byte UDP payload. That size is outside the model training packet range.
This pilot checks instrumentation. Before transfer evaluation, choose
compatible packet sizes with explicit header accounting and freeze a
validated time conversion. Time scaling cannot change packet size.
No simulator-to-lab mapping is calibrated yet.

The sender skips missed slots and distinguishes local send failures from
path loss. One-way delay is application timestamp before UDP submission to
application timestamp after receive, gated on matching Linux boot and time
namespace evidence. Negative event ordering suppresses timing summaries.
Invalid trial evidence prevents a successful measurement status.

## Files and validation

- PLAN.md has milestone definitions and review gates.
- README.md has current results and run commands.
- docs/DATA.md has the complete census.
- docs/LAB_PILOT.md has pilot instructions. A separate docs/LAB-PILOT.md also
  exists from agent work. Inspect both before reconciling any overlap.
- runs/m1-census.json, m2-baselines.json, m3-training.json,
  m3-comparison.json, m3-smoke.json, and m4-latency.json hold local reports.
- checkpoints/m3-full.pt is the frozen GNN, with SHA-256
  29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df.
- Latest complete test run passed 89 tests with one MPS skip.
  Ruff and git diff --check passed.
- Existing warnings concern vendored NumPy matrices and joblib core detection.

Use the refreshed M3 comparison's pooled R² values. The earlier M2 report's
pooled R² values were superseded. Shared learned R² is 0.738 and GNN is 0.621.
MAE, MAPE, graph-macro metrics and coverage match the earlier M2 comparison.

## Repository state

Implementation remains local and uncommitted. Many source and test files are
untracked, and PLAN.md, README.md and third_party/datanetAPI.py are modified.
Preserve all of them. No implementation commit or GitHub push has been made.
Reports under runs/ and model checkpoints are git-ignored and remain on disk.
The user previously stopped to refresh the app. Work subsequently resumed.

## Latest pilot follow-up

A Docker-accessible terminal completed
`runs/m5-pilot/twin-pilot-8fc40f662b9a` with both trials measured and cleanup
completed. The assistant still gets Docker socket permission denied.
The independent review in `docs/PILOT_REVIEW.md` found actual loads of 9.5%
and 77.5%, zero queue backlog/drop/throttle evidence, and measured delays below
the serialization time at configured capacity. The original pilot validates
collection, while simulator-equivalent service and the unit mapping remain
unvalidated.

A revised optional profile uses netem, 86-byte UDP payloads and a fixed
31-packet waiting limit at 200 kbit/s. It checks ingress/egress packet identity,
FIFO order, isolated and backlogged serialization, plus actual sustained load.
The profile records a proposed 0.1-second native-unit scale.

```bash
.venv/bin/python scripts/run_lab_pilot.py --live --profile serialization --output runs/m5-serialization
```

Latest live run `runs/m5-serialization/twin-pilot-7cb34a2c1aca/manifest.json`
completed with all five cases measured and cleanup completed. The service train
delivered all 16 packets with no missed slots or capture drops, ingress rate
error 0.097%, median egress spacing 5.115 ms; min spacing 4.137 ms is retained
as a jitter diagnostic under the median-based gate. Low/mid/near rates were all
within 0.11% of target with all packets matched. Clock evidence shows the same
boot ID, `CLOCK_MONOTONIC`, and zero monotonic/boottime offsets across three
distinct time namespace IDs. Qdisc evidence confirms netem 200 kbit/s, limit
31, overhead 0. Time conversion is still proposed, not calibrated; offload
state is unavailable because ethtool is missing from the image. See
`docs/PILOT_REVIEW.md` for the evidence and decision boundaries.

## Historical calibration notes (superseded by current status above)

The adjacent Project 4 `lab/host/Dockerfile` now installs `ethtool`; rebuild
from that repository root:

```bash
docker build -t netchange-host:1 lab/host
```

The new serialization profile uses five staggered source-port streams, 88-byte
UDP payloads / 116-byte IPv4 packets / 130-byte Ethernet frames, a 200 kbit/s
netem cap, and a 30-packet limit. It records offloads, common 2-second warmup
and 10-second ingress cohorts, per-flow and aggregate rate/pacing, router and
receiver loss separately, qdisc counters, and drain/backlog evidence.

Calibration repeat 1 completed successfully at
`runs/m5-calibration/twin-pilot-beb9a3742e16/manifest.json`, with all six cases
measured and cleanup completed. Offload settings were readable on all four
interfaces. Single-packet delay was 5.294 ms and service-train median spacing
5.206 ms against 5.200 ms expected. Queue-fill reconciled 54 drops from 96
ingress probes and estimated a peak of 30 admitted packets between capture
taps; waiting-versus-in-service remains unresolved. Sustained loads and pacing
passed. The 0.1 second/native conversion remains proposed. Run
`.venv/bin/python scripts/run_lab_pilot.py --live --profile serialization --output runs/m5-calibration`
from a Docker-capable terminal. One invocation is one calibration repeat per
load; collect two more. Queue-fill admission is measured but its waiting versus
service interpretation is unresolved. Keep these repeats out of the locked
held-out set. Full transfer protocol is in `docs/M5_TRANSFER_PROTOCOL.md`.

The writer implemented the multi-stream instrumentation and queue-fill
diagnostic with 26 targeted lab tests passing, lint and diff checks clean.
Independent review approved the runner and audited repeat 1. Do not claim a
calibrated mapping or model-transfer result yet.

Calibration attempt 2 is `runs/m5-calibration/twin-pilot-5dea47623e38/manifest.json`;
preserve it as invalid. The near-capacity pcap delay for sequence 1258 was
2.260 ms while application monotonic delay was 5.238 ms, and realtime-minus-
monotonic shifted backward about 2.950 ms during the run. Review confirmed a
clock-step signature, not a netem service failure; counter deltas showed zero
qdisc drops and an empty final queue. Do not post-correct the sample. Repeat
with the same gates. Only repeat 1 currently counts as valid calibration.

The next run `runs/m5-calibration/twin-pilot-70214bafe7b7/manifest.json`
passes as calibration repeat 2: all six trials measured, cleanup completed,
and the clock alignment was stable (maximum uncertainty about 0.123 ms). The
near-capacity router minimum delay was 5.207 ms. Queue-fill again reconciled
54 qdisc drops; the mid sender skipped 12 slots but its measured rate stayed
within tolerance. Two valid repeats now count; collect one more. The scale is
still proposed, and the 30-packet waiting-vs-service interpretation is open.
