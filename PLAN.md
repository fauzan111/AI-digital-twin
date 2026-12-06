# Project 6: AI-native network digital twin, with a measured twin-to-network gap

## Goal

Build a **performance twin**: a graph neural network that predicts per-flow **delay** from the
topology, routing, traffic and queue configuration in milliseconds, instead of minutes or hours of
packet-level simulation. Then answer the question most digital-twin demos skip: **how far is the
twin from a real network, and why?**

The second half reuses the live Containerlab lab from project 4 and the method from the SO-101
sim-to-sim study: gap attribution, a failure taxonomy and confidence intervals. In the last step the
twin plugs into project 4 as a **latency check**, which rejects changes that keep reachability but
break a latency target.

**Who this speaks to:**
- Fastweb + Vodafone (Digital Network & AI);
- TIM;
- Nokia and Ericsson (network digital twins);
- Keysight and VIAVI;
- NVIDIA telecom;
- Forward Networks;
- research labs (UPC Barcelona, PoliTo, PoliMi).

## What already exists (verified 2026-11-25)

- **Reference model:** [RouteNet-Fermi](https://arxiv.org/abs/2212.12070) (Ferriol-Galmés et al., UPC). Official code is TensorFlow, [github.com/BNN-UPC/RouteNet-Fermi](https://github.com/BNN-UPC/RouteNet-Fermi), Apache-2.0. Architecture:
  - three entity types (flows, queues, links), each with an MLP embedding;
  - 8 rounds of GRU message passing: flow ← (queue, link) along the path, queue ← flows, link ← queues;
  - a readout of per-link occupancy, giving delay = Σ occupancy/capacity + transmission delay.
- **Data:** the "all mixed" dataset (`dataset-v6-all-mixed`), 1.68 GB, already downloaded to `data/raw/`. It was generated with OMNeT++.
  - Train: 7 topology folders of **10 nodes**, 474 result archives.
  - Validation: 5 topology folders (100, 150, 200, 260 and 300 nodes), 25 archives.
  - Test: 22 topology folders of **50 to 300 nodes**, 44 archives.
  - The local All Mixed census found constant-rate, exponential interarrival and on-off traffic, with FIFO, SP, WFQ and DRR scheduling. See `docs/DATA.md` for split coverage.
  - Per-flow labels: mean delay, p10–p90, jitter, losses.
  - Units are consistent but abstract (bits, time units).
- **Reference score:** UPC's All Mixed README includes `44-4.62` in example output. Confirm the released checkpoint and score it on the same split with the same metric and flow filtering as the PyTorch model before adopting a numerical target.
- **Larger optional datasets**, not needed: traffic models (13 GB), scalability (7.6 GB).

## Milestones

| # | Milestone | Output | Done when |
|---|---|---|---|
| **M0** | Setup | env, data, vendored dataset reader, this plan | ✅ in this commit |
| **M1** | Data pipeline | `twin.data`: samples → padded tensors (flows, queues, links, index maps), cached `.pt` shards; dataset stats report | unit tests pass; stats in `docs/DATA.md` |
| **M2** | Baselines | queueing theory (M/M/1, M/D/1 per link, summed along the path); a non-graph MLP/GBM on path features | MAPE by topology size and traffic model |
| **M3** | RouteNet-Fermi in PyTorch | `twin.model` with padded GRU message passing, trained on MPS; checkpoints; error by topology size, traffic model and scheduling policy | trained on 10-node graphs; reported on 50–300 nodes; compared with the reference score and the baselines |
| **M4** | What-if twin | `twin.whatif` + FastAPI: given topology, routing, traffic → per-flow delay; scenarios such as link failure with shortest-path reroute, traffic ×k, capacity change | tested API; inference time vs simulation |
| **M5** | Twin-to-network gap (live lab) | Lab extensions: per-link capacity and queue shaping with `tc`, a timestamped UDP traffic generator (Poisson, constant-rate, on-off), per-flow one-way delay (all containers share one kernel clock), routing exported from FRR → the same sample format. Then compare **zero-shot** predictions with measured delay | gap with 95 % CIs; attribution by factor; a failure taxonomy |
| **M5b** | Closing the gap | few-shot fine-tuning on N lab samples, plus input calibration | gap vs N curve |
| **M6** | Project 4 integration | a `latency` invariant kind in the change pipeline: the twin predicts the candidate's flow delays and rejects target breaches (e.g. an OSPF cost change that moves traffic onto a congested link) | demo plus a test in the project 4 repo |
| **M7** | Docs and demo | README with results, `docs/FINDINGS.md`, figures, demo GIF, LinkedIn post (IT/EN) | published |

**Estimated effort:** about 2–3 weeks of sessions. M1–M3 are the core, M5 is the differentiator, and M6 connects the portfolio.

## Evaluation (what goes in the README)

- **Accuracy:** per-flow mean-delay MAPE (also MAE and R²), split by topology size (generalisation from 10 to 300 nodes), traffic model and scheduling policy, against queueing theory and a non-graph model.
- **Speed:** milliseconds per network for twin inference; simulation time where the dataset or our own measurement gives it.
- **Twin-to-network gap:** zero-shot error on the live lab, with 95 % intervals over repeated runs; how much each factor contributes; error after few-shot fine-tuning.
- **Usefulness:** latency-target breaches caught by the project 4 latency check that the reachability checks miss.

## Execution and review

M0 is complete. Begin with the first M1 slice below. M2 and M3 can proceed in parallel once the
M1 tensor and evaluation contracts are agreed. M4 needs a reviewed model checkpoint. A small
lab pilot can run in parallel with M1–M3. M5 needs the pilot, the frozen simulator checkpoint,
and the shared inference path. M6 uses the calibrated input contract and evidence from M5.
M5b follows the zero-shot evaluation and informs M6 if an adapted checkpoint is selected.
Prepare M7 materials as results land and finalize them after the integration trial.

For each slice, assign one author agent and a separate reviewer agent. The author gets the
scope, expected outputs, and acceptance checks. They report the changes, commands, results, and
remaining limitations. The reviewer inspects the diff against those checks, reruns relevant
verification, and reports findings with file references and severity. The author resolves
blocking findings and the reviewer checks the fixes. The lead agent owns shared interfaces,
integrates reviewed work, and records the milestone outcome and evidence. Parallel authors use
isolated changes and agree on shared contracts first.

### M1. Data pipeline

1. Start with one real training sample and a hand-built three-node fixture. Document flow,
   directed-link and egress-queue identity, path order, traffic and scheduling fields,
   target validity, and raw units. Keep stable sample and flow IDs and source provenance through
   conversion. Check feature availability at inference time and keep simulator outcomes such as
   observed port utilization and delay out of input features.
2. Implement conversion and batching. Test a shared bottleneck, multiple queues, and padding.
   Verify path order, queue selection, delivered-flow label alignment, utilization, and
   transmission delay by hand. Define how invalid samples and missing labels are reported.
3. Verify the reader on a real sample from each split. Reproduce the archive-selection defect
   in a regression test and fix or wrap it. Snapshot graph inputs during iteration and report
   skipped archives and records.
4. Stream split-specific, versioned cache shards with a manifest and atomic writes. Verify a cold
   build and warm reload reproduce the same IDs, tensors and masks. Check archive and topology
   overlap while preserving the official split. Document archive and sample counts, flow coverage,
   feature ranges, and delay distributions in `docs/DATA.md`. Fit normalization on training data only.

### M2. Baselines and evaluation

1. Implement M/M/1 and M/D/1 path baselines from routed offered load. Include transmission
   time once. Define overloaded-link handling and report prediction coverage. Train a
   non-graph baseline from inputs available at inference time.
2. Freeze a shared evaluator before comparing models. Specify flow eligibility, near-zero
   targets, averages and subgroup membership. Report MAPE, MAE and R² with counts, including
   topology size and traffic class. Show per-flow and per-network averages and report comparisons
   on a shared set of predicted flows alongside coverage. Choose models on validation and reserve test outcomes for
   final comparisons. Record seeds, split manifests and model configurations.

### M3. PyTorch RouteNet-Fermi

1. Map the official implementation's feature engineering, message passing and delay readout
   to the M1 contract. Verify finite positive delays and gradients, masked padding behavior,
   and invariance to reindexing. Overfit a tiny fixture as a training smoke test.
2. Check an actual forward and backward pass on MPS from the training shell and compare with CPU
   on a small batch. Use CPU if MPS is unavailable. Train with saved configurations, validation
   selection and reproducible checkpoints.
3. Evaluate the frozen model against M2 on the official held-out test split. Report errors by
   topology size, traffic and scheduling, with subgroup counts. Re-score the UPC checkpoint
   with the shared evaluator if the original runtime can be reproduced. Record any remaining
   differences in evaluation protocol.

### M4. What-if service

1. Define a typed scenario with stable flow IDs, explicit units, directed topology and an
   explicit routing policy. Reuse M1 conversion and the selected M3 checkpoint for inference.
2. Test an unchanged scenario, traffic scaling, capacity change, and link removal with
   rerouting. Verify the chosen path and report disconnected flows explicitly. Expose per-flow
   baseline and candidate mean delay, their difference, and scenario validation through FastAPI.
   Check parity with direct inference and verify candidate changes leave the baseline input intact.
3. Measure p50 and p95 warm end-to-end latency and model inference latency, with graph size,
   device and trial counts. Compare with simulation timing for matching cases where available.

### M5. Containerlab pilot and transfer evaluation

1. Pilot a constant-rate flow through one shaped FIFO bottleneck. Log the rate and inter-packet
   spacing before the bottleneck, low-load delay, achieved throughput, backlog and drops.
   Verify queue limits, packet-size accounting, and the timestamp clock across containers. Select
   rates that the sender can sustain.
2. Freeze the time-unit conversion, route capture, packet timestamp boundaries, and lab scenario
   manifest before evaluating held-out runs. Use one conversion for rates and delay and verify
   that it preserves utilization. Confirm observed forwarding paths agree with model inputs.
3. Pin lab images and configurations. Use the pilot to set the repeat count, run exclusion rules,
   and warm-up and steady-state windows before evaluation. Run paired scenarios at several loads
   with repeated trials. Change one factor at a time
   where possible, including traffic burstiness and queue configuration. Estimate signed gap
   and absolute error with 95% intervals over independent runs, and report delay together with
   delivery and loss. Record cases where the evidence cannot isolate a cause.

**Status (2026-12-06):** Three valid five-flow calibration repeats completed
all six trials and cleanup; one realtime-step attempt is preserved as rejected.
Across valid runs, isolated service measured 5.294–5.376 ms and backlogged
median spacing 5.165–5.250 ms against 5.200 ms expected. Freeze 0.1 seconds per
native time unit, 20,000 capacity bits/native and 1,040-bit packets for held-out
evaluation under the locked rate, pacing, clock, and capture gates. Queue-fill
consistently showed 30 admitted probes, but captures cannot separate waiting
from service occupancy; the nominal 31,200-bit buffer mapping remains an
approximation. The preregistered held-out comparison is complete: router-delay
MAE was 0.608 ms low (4 original valid blocks plus a separately registered
supplement), 0.106 ms mid (5/5), and 21.361 ms
near (5/5). The GNN overpredicted near-load delay by about 21.36 ms. All
15,359 attempted packets were delivered. The excluded low trial fell below the
runner's 90%-serialization minimum; that gate was missing from the plan's
explicit acceptance list and is documented as a limitation. See
`docs/M5_HELDOUT_FINDINGS.md` and `docs/M5_TRANSFER_PROTOCOL.md`. The
supplement's combined low-load estimate is exploratory because it was collected
after the original randomized blocks. M5 transfer measurement is complete;
M5b adaptation analysis remains separate.

### M5b. Calibration and few-shot adaptation

Split lab data by scenario or run group into a calibration pool and a locked final holdout.
Choose calibration and adaptation settings from the pool. Compare the frozen simulator
checkpoint, input calibration, and few-shot adaptation on the holdout once settings are frozen.
Use several training-set sizes and repeated draws for the gap-versus-sample-count curve.
Record uncertainty and the cost of collecting calibration data.

### M6. Project 4 latency check

Agree on the interface, traffic assumptions, per-flow delay budget in milliseconds and decision
statuses before touching Project 4. Add the latency evidence to `Pipeline.check` before approval
and apply. Use the structured intent path and local reference compiler so the trial requires
no paid API. Pass candidate routing and traffic to the twin. Report a threshold breach
with the affected flow and prediction. Report an inconclusive outcome for missing or unsupported
inputs, including ambiguous routes and model unavailability. Required latency checks must pass
before a candidate can advance to approval. Exercise a candidate that passes reachability and
violates the latency budget, a candidate that passes both, and an unavailable-prediction case.
Run the existing verification suite in Project 4 and limit the initial integration trial to its lab.

**Completed:** Project 4 now has a required, fail-closed latency gate backed by the local twin's
`/predict` endpoint. A Batfish-backed dry run passed all five business flows at the illustrative
30 ms budget (four core-routed flows predicted at about 21.99 ms; the local web-to-db flow at
10.76 ms). With an illustrative 20 ms budget, four flows breached and the candidate was rejected.
An unavailable twin endpoint also produced an inconclusive rejection. Project 4 verification
reported 54 passed tests. No network configuration was applied. The profiles are explicitly
unvalidated for Project 4 and do not establish an operational SLA; transfer calibration remains
future work.

### M7. Findings and demo

Publish the results in the README and `docs/FINDINGS.md` with reproduction commands, model and
dataset provenance, comparison coverage and uncertainty. Generate figures and the demo GIF from
verified runs. Draft the English and Italian LinkedIn posts against those results, with external
posting subject to separate authorization.

## Risks and how I'll handle them

| Risk | Mitigation |
|---|---|
| The dataset's units are abstract | Map the lab with one time-scale factor so its capacities and loads fall inside the training range. Report the mapping explicitly. |
| The lab's Python traffic generator tops out at about 10–20 k packets/s | Shape lab links to low capacities (1–10 Mbit/s) so queues build at modest packet rates. |
| Virtual links add their own noise (veth, Docker VM scheduling) | Measure an idle-path baseline and report it as a gap component. |
| Linux queueing (tc qdiscs) ≠ OMNeT++ queues | Start with FIFO (`pfifo`/`bfifo`) and match the buffer size in bytes. Treat scheduling-policy mismatch as one attribution factor. |
| Training time on a laptop GPU | Train set is 10-node graphs. Cache tensors; batch several graphs into one padded tensor. Fallback: fewer epochs with early stopping, documented. |
| Re-implementation bugs | Unit-test the index maps on a hand-built 3-node network. Check the transmission-delay term analytically. Compare with the authors' checkpoint score. |

## Licences and attribution

- `third_party/datanetAPI.py` is the dataset reader from RouteNet-Fermi (Apache-2.0); its header is kept.
- The model is a re-implementation; cite the RouteNet-Fermi paper.
- The dataset belongs to BNN-UPC: download it, don't redistribute it. `data/raw/` is git-ignored.
