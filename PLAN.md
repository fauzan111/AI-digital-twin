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
  - Validation: 5 topology folders (sizes 200–260), 25 archives.
  - Test: 22 topology folders of **50 to 300 nodes**, 44 archives.
  - Mixed traffic models (constant bitrate, Poisson, on-off, autocorrelated, modulated) and scheduling policies (FIFO, SP, WFQ, DRR).
  - Per-flow labels: mean delay, p10–p90, jitter, losses.
  - Units are consistent but abstract (bits, time units).
- **Reference score:** the authors' released checkpoint for this experiment is named `44-4.62`, which suggests a validation error of about 4.6 % (MAPE). I take this as the score to reproduce, to be confirmed by running their model or reading the paper's table.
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
