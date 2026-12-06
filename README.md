# AI digital twin

The project predicts per-flow network delay from routing, link, queue, and
traffic configuration. See [the project plan](PLAN.md) and [the dataset census](docs/DATA.md).

## Architecture

![Architecture of the AI digital twin, from RouteNet-Fermi data through model training and lab validation to Project 4's latency gate](docs/architecture.svg)

The diagram covers the M1–M6 flow, including the measured twin-to-lab gap and the
fail-closed Project 4 integration. See the [M5 findings](docs/M5_HELDOUT_FINDINGS.md)
and the [M6 latency-gate contract](https://github.com/fauzan111/AI-network-change-assistant-with-pre-deployment-verification/blob/main/docs/M6_LATENCY_GATE.md)
for the evidence and pilot limits.

## Delay baselines

All three baselines take configured traffic rates and mean packet sizes as
inputs. M/M/1 and M/D/1 approximate a directed link as a single FIFO server,
sum the hop waiting times, and add the flow's transmission delay. A flow
through any link at or above capacity has no analytical prediction.

The learned baseline fits a fixed histogram gradient-boosted regressor on
training data. It uses path summaries such as configured offered load, queue
settings, and transmission delay. It predicts the log ratio of measured delay
to transmission delay, then converts the result to native simulator time units.
Validation and test are scored after the model is frozen.

```bash
.venv/bin/python -m twin.baselines --workers 4 --output runs/m2-baselines.json
```

The report contains MAPE, MAE and R² over individual flows and averages of
per-network scores. It includes each model's coverage and scores on the common
set of eligible flows with finite predictions from all three models. Eligibility
starts with the M1 active-flow cohort and requires a valid, finite delay label
above `1e-12` native time units. The report breaks results down by incident-node
count, traffic type and the set of scheduling policies on each route. It uses
the official splits, which can reuse traffic configurations across different
simulated networks. The run records SHA-256 hashes of the result archives.

### All Mixed test results

The test split contains 878 network samples and 36,100,934 eligible flows.
The shared comparison includes 33,872,626 flows, or 93.83% of the eligible set.
The learned model fitted 1,058,667 delay labels from the 11,763 training samples.

| Baseline | Eligible test coverage | Shared per-flow MAPE | Shared per-flow MAE |
| --- | ---: | ---: | ---: |
| M/M/1 | 93.83% | 68.25% | 0.01752 |
| M/D/1 | 93.83% | 25.70% | 0.007405 |
| Learned path features | 100% | 9.59% | 0.001995 |

On its full eligible set, the learned model's test MAPE was 11.86%. The M3
comparison recomputed the baseline's shared pooled test R² as 0.738 and its
mean per-network R² as 0.848. Use the M3 report for pooled test R².
MAE values are in native simulator time units. The JSON report includes results
for validation and for each test subgroup.

## PyTorch GNN

`twin.model.RouteNetFermi` predicts one mean delay per flow from an M1 sample
or batch. It passes messages through ordered route hops, sums flow messages
at the queues, and updates each directed link in queue priority order.
Following the upstream TensorFlow code, queues receive the pre-hop flow state
and the delay readout uses the post-hop state. [Upstream delay model](https://github.com/BNN-UPC/RouteNet-Fermi/blob/main/delay_model.py)

This implementation uses configured traffic features, retains the full egress
queue inventory, and gives the occupancy head a nonnegative output scaled by
the total configured port buffer. On each hop it divides effective occupancy
plus configured packet size by link capacity. The result is in native simulator
time units. The port buffer sets the scale of the prediction and the head can
estimate occupancy above that scale. [RouteNet-Fermi paper](https://arxiv.org/html/2212.12070#S4.SS3)

Run `.venv/bin/python -m pytest -q tests/test_model.py` for the analytical
readout, message alignment, padding, and tiny-batch fitting checks. The MPS
parity test runs when PyTorch has access to that backend.

### Training smoke run

Use one archive from train and one from validation to check the training and
checkpoint path before a full fit.

```bash
.venv/bin/python -m twin.train --device auto --epochs 3 --batch-size 8 \
  --limit-archives 1 --checkpoint checkpoints/m3-smoke.pt \
  --report runs/m3-smoke.json
```

Training minimizes Smooth L1 loss on log delays over eligible labels. The
checkpoint stores the weights from the epoch with the lowest validation
per-flow MAPE. The runner uses the train and validation directories and
records their archive selection in the report. `twin.train.load_checkpoint`
reloads the selected model for inference without opening the dataset.

In the three-epoch CPU smoke run, each epoch fitted 2,250 flows from 25
training samples. The log-delay loss fell from 0.453 to 0.306. The selected
checkpoint was epoch 3 with 32.84% MAPE on the single validation graph, and
reloading reproduced the validation scores exactly. MPS was unavailable in
the training session. These figures describe the one-archive smoke run.

### Full training and held-out comparison

```bash
.venv/bin/python -m twin.train --device auto --epochs 8 --batch-size 32 \
  --cpu-threads 4 --checkpoint checkpoints/m3-full.pt --report runs/m3-training.json
.venv/bin/python -m twin.baselines --checkpoint checkpoints/m3-full.pt \
  --workers 6 --output runs/m3-comparison.json
```

The training run selects the checkpoint by validation MAPE. The comparison
loads that checkpoint, refits the fixed M2 learned baseline on train, and
scores all four models on the official test split. It records the checkpoint
and input archive hashes, the results for each model's supported flows, and
paired scores on the common set of eligible flows.

The full run used 32 hidden units, eight message-passing rounds and four CPU
threads. MPS was unavailable in that session. It fitted 1,058,667 eligible
training flows per epoch and took about 11 minutes 40 seconds including
validation. Epoch 1 had the lowest validation MAPE (17.09%) and was selected.
Training loss fell from 0.1603 in epoch 1 to 0.0191 in epoch 8, when validation
MAPE was 21.52%.

The GNN predicted all 36,100,934 eligible test flows and scored 19.29% MAPE
on that set. The paired comparison covers 33,872,626 flows (93.83%) across
all 878 test graphs.

| Model | Shared per-flow MAPE | Shared per-flow MAE | Shared pooled R² |
| --- | ---: | ---: | ---: |
| M/M/1 | 68.25% | 0.01752 | −3120.705 |
| M/D/1 | 25.70% | 0.007405 | −777.304 |
| Learned path features | 9.59% | 0.001995 | 0.738 |
| PyTorch GNN | 16.63% | 0.002891 | 0.621 |

The learned baseline had the lowest shared MAPE in every size group. The
GNN outscored M/M/1 in all ten size groups and M/D/1 in nine. On 300-node
graphs the shared MAPE was 16.36% for the GNN and 10.14% for learned path
features. The refreshed M2 scores in the comparison match the earlier MAPE,
MAE and coverage; the pooled R² values supersede the earlier report.

The RouteNet-Fermi paper reports 6.24% error for its 1,000-sample evaluation.
Our experiment uses 878 test samples and a PyTorch reimplementation with
configured traffic features. The original TensorFlow checkpoint was outside
the local comparison because this environment has no TensorFlow runtime.
[RouteNet-Fermi paper](https://arxiv.org/html/2212.12070#S5.SS2) ·
[Upstream evaluation script](https://github.com/BNN-UPC/RouteNet-Fermi/blob/main/all_mixed/predict.py)

## Local what-if API

Start the service from the project root. At startup it fits the fixed learned
baseline on the training split and loads the optional frozen GNN.

```bash
.venv/bin/python -m twin.service --gnn-checkpoint checkpoints/m3-full.pt
```

Open `http://127.0.0.1:8000/docs` for the interactive request schema. Send a
`POST /what-if` with a `scenario`, an optional `operation`, and a model name.
The default is `learned`. Select `route_net_fermi` to use the frozen GNN.
For integrations that already have a fully specified candidate route, `POST /predict`
accepts a `scenario` and model name and returns one native-unit prediction per flow.
Its response includes the loaded checkpoint SHA-256 when the GNN is selected, so
callers can reject predictions from an unexpected artifact.

A scenario supplies directed links, the queues on each link, configured traffic,
and an explicit route per flow. Set `units` to `native`. Link capacities and
traffic rates are in bits per simulator time unit, packet and buffer sizes are
in bits, and predicted delays and deltas are in simulator time units.

| Operation | Effect |
| --- | --- |
| Omit `operation` | Compare the scenario with itself |
| `traffic_multiplier` | Scale offered traffic for all flows or selected flow IDs |
| `capacity_change` | Change the capacity of one directed link while preserving routes |
| `link_removal` | Remove one directed link and reroute affected flows by shortest hop count |

The response keeps the original flow IDs. Each row gives the before and after
routes, delay estimates, and the change in delay. A disconnected flow has null
candidate route, delay, and delta. Rerouting uses links with a queue that
accepts the flow's traffic class. Equal-hop reroutes use lexicographic node-ID
order. The engine evaluates changes on a separate candidate scenario.

To repeat the latency measurement with both predictors, run the benchmark from
the project root.

```bash
.venv/bin/python scripts/benchmark_whatif.py --output runs/m4-latency.json
```

Both fitted predictors produced the same direct and API responses for the
four three-node scenarios. The table shows warm in-process ASGI request
latency for a 1.2× traffic change, in milliseconds. Each row uses 15 requests
after two warmups, on CPU with two PyTorch threads.

| Nodes | Flows | Learned p50 / p95 | GNN p50 / p95 |
| --- | ---: | ---: | ---: |
| 10 | 90 | 3.5 / 4.1 | 18.8 / 27.3 |
| 50 | 1,000 | 35.1 / 92.4 | 166.8 / 250.3 |
| 300 | 3,000 | 137.2 / 149.1 | 514.1 / 724.1 |

The JSON report also times the two predictor calls together, including feature
preparation. The request times cover validation and JSON response serialization.
The sandbox blocked socket binding, so the run used in-process ASGI. Simulator
timings for these synthetic scenarios are unavailable.

## Live network pilot

The original serialization pilot validated packet timing, then a feature-range
review found that its single-flow 50% and 90% targets were outside the training
range. The rebuilt image and five-flow calibration profile address those gaps.
Calibration repeat 1, `runs/m5-calibration/twin-pilot-beb9a3742e16/manifest.json`,
completed with six measured trials and cleanup. The 5.294 ms isolated service
and 5.206 ms median backlogged spacing are close to the 5.200 ms expectation.
The queue-fill diagnostic reconciled 54 netem drops with 54 missing probes.
Five-stream low, mid and near-capacity rates and pacing met the current gates,
with no sustained-trial losses.

Offload readings are available on all four measured interfaces. Three valid
calibration repeats completed all six trials and cleanup; one separate attempt
was rejected because realtime alignment stepped backward about 2.95 ms and
invalidated a router pcap interval. The valid repeats measured isolated service
at 5.294–5.376 ms and backlogged median spacing at 5.165–5.250 ms, against
5.200 ms expected. Freeze 0.1 seconds/native time unit, 20,000 capacity
bits/native and 1,040-bit packets for held-out evaluation. Queue-fill consistently
showed 30 admitted probes, but capture taps cannot tell waiting from service;
the 31,200-bit buffer mapping remains an explicit approximation. See
[the pilot instructions](docs/LAB_PILOT.md),
[the evidence review](docs/PILOT_REVIEW.md), and
[the transfer protocol](docs/M5_TRANSFER_PROTOCOL.md).

Held-out runs are complete. Against router ingress-to-egress pcap means, the
GNN's mean absolute gap was 0.608 ms at low load (5/5 blocks scored), 0.106 ms
at mid load (5/5), and 21.361 ms at near load (5/5). Low uses four original
valid blocks plus a separately registered supplement; its estimate is
exploratory because the supplemental run followed the original randomized
schedule. The GNN slightly underpredicted low/mid delay and strongly
overpredicted near-load delay. All 15,359 attempted packets were delivered.
The low-load exclusion and an acceptance-list documentation mismatch are recorded in
[`docs/M5_HELDOUT_FINDINGS.md`](docs/M5_HELDOUT_FINDINGS.md); intervals with
five blocks are exploratory. Full per-flow and uncertainty results are in
`runs/m5-heldout/results.json` and the low-load supplement report is in
`runs/m5-heldout/low-supplement-results.json`.
