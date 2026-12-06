# M5 held-out transfer findings

## Result

The frozen GNN was evaluated against per-stream router ingress-to-egress pcap
mean delay. Predictions used each stream's measured ingress rate, converted by
the frozen 0.1-second/native scale. Application send-to-receive delay is shown
as a secondary system-level check. Calibration data were not scored.

| Load | Scored blocks | GNN prediction | Router observation | Signed gap (predicted − observed) | Mean absolute gap (95% block bootstrap) | Flow coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Low (10%) | 5/5 | 5.423 ms | 6.030 ms | −0.608 ms | 0.608 ms (0.593–0.620) | 25/25 (100%) |
| Mid (50%) | 5/5 | 5.943 ms | 6.049 ms | −0.106 ms | 0.106 ms (0.095–0.118) | 25/25 (100%) |
| Near (90%) | 5/5 | 27.062 ms | 5.702 ms | +21.361 ms | 21.361 ms (20.978–21.554) | 25/25 (100%) |

Negative gaps mean the model underpredicted; positive gaps mean it overpredicted.
At low and mid load, the mean absolute errors were about 10.1% and 1.8% of
the corresponding observed router means. At near load, the GNN predicted
roughly 4.7 times the observed mean. With only four or five independent blocks,
the percentile bootstrap intervals are exploratory and coarse.

The secondary application-delay means were 6.206 ms, 6.165 ms, and 5.814 ms
at low, mid, and near load. Across every attempted held-out trial, all
15,359 ingress packets reached router egress and receiver; observed packet
loss was zero.

## Excluded trial and protocol caveat

Block 01 low load was retained but not scored. Its minimum router pcap delay was
4.473 ms, below the runner's 90%-of-serialization floor of 4.680 ms. Its mean
router delay was 6.017 ms; aggregate rate error was 0.171%, pacing p95 error
9.16%, clock uncertainty 0.417 ms, and all 192/192 packets reached the
receiver. This exclusion leaves four scored low-load blocks.

The floor was enforced by the frozen, hashed runner, so the trial remains
invalid under runner behavior. However, the held-out plan's explicit acceptance
list did not state this per-packet minimum-delay floor. Preserve this
documentation mismatch in interpreting the low-load result; do not relabel or
silently replace the trial after observing its outcome. Any extra collection
requires a separately registered addendum with its criteria stated in advance.

The separately preregistered low-load supplement passed the explicit 4.680 ms
minimum gate. Manifest `runs/m5-heldout/twin-pilot-eb5d70ada6e4/manifest.json`
completed cleanup; the low trial had no issues. Its minimum router delay was
5.219 ms, mean router delay 6.045 ms, mean application delay 6.219 ms, and
192/192 packets were delivered. The additional GNN prediction averaged
5.423 ms, for a −0.623 ms run-level router gap. Combining it with the original
four valid low blocks produces the five-run low estimates in the table above.
The original parent plan and results report remain unchanged; the combined
result is in `runs/m5-heldout/low-supplement-results.json`.

This supplements the original randomized five-block schedule with a separate
deployment added after one low trial failed its validity gate. Treat the
combined five-run low estimate as supplemented and exploratory: its bootstrap
interval does not account for the post-schedule supplement decision. Keep the
original excluded attempt and plan-acceptance documentation mismatch visible
in any report.

## Interpretation limits

The near-load overprediction is a measured transfer gap, not an identified
cause. The pcap interval includes router forwarding and qdisc-path effects,
and the 31,200-bit simulator queue mapping remains approximate because the
capture taps cannot distinguish waiting packets from a packet in service. The
fixture is a two-node bottleneck graph with five same-route CBR flows; results
do not establish generalization across arbitrary topologies or traffic
processes.

## Reproduction and evidence

- Frozen scenario and schedule: `runs/m5-heldout/plan.json`
- Scored report: `runs/m5-heldout/results.json`
- Combined low-load supplement: `runs/m5-heldout/low-supplement-results.json`
- Supplement plan and manifest: `runs/m5-heldout/low-supplement-plan.json`
- Excluded low-load evidence: `runs/m5-heldout/twin-pilot-d0307a1ae379/low/summary.json`
- Scorer: `scripts/score_m5_heldout.py`
- Protocol: `docs/M5_TRANSFER_PROTOCOL.md`
