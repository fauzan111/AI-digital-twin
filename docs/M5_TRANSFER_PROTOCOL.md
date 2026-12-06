# M5 calibration and held-out transfer protocol

The one-flow serialization pilot reconciled all five cases. It measured 5.151 ms from router ingress to egress for an isolated packet and 5.115 ms median backlogged departure spacing, against a nominal 5.12 ms. Sustained ingress rates were within 0.11% of their targets. Mean application delay was 6.233 ms at low load, 6.020 ms at middle load, and 5.721 ms near capacity. Each load had one run. These results validate the instrumentation for that fixture and leave the transfer mapping provisional. [Pilot review](PILOT_REVIEW.md) · [Run manifest](../runs/m5-serialization/twin-pilot-7cb34a2c1aca/manifest.json)

## Proposed packet accounting and workload

| Boundary | Validated pilot | Proposed calibration |
| --- | ---: | ---: |
| UDP payload, including probe header | 86 bytes | 88 bytes |
| IPv4 packet, with 8 UDP and 20 IPv4 header bytes | 114 bytes, 912 bits | 116 bytes, 928 bits |
| Untagged Ethernet frame, excluding FCS and wire overhead | 128 bytes, 1,024 bits | 130 bytes, 1,040 bits |
| Assumed netem charge, with overhead set to zero | 128 bytes | 130 bytes, to revalidate |

Let `B` be the verified charged bytes per packet, `C = 200,000` charged bit/s, and `s = 0.1` seconds per native time unit. Configure the model's directed bottleneck link with capacity `C_native = s × C`, packet size `S = 8 × B` bits, and nominal per-flow rate `r_native = s × r_UDP × B / B_UDP`. For inference use `s × 8 × B × N / T`, where `N` is the flow's ingress count in the common `T`-second measurement window. Convert predicted delay to seconds by multiplying by `s`. This preserves utilization and serialization because `s × S / C_native = 8 × B / C`.

Use the Ethernet-charge assumption for the initial calibration. For the original 128-byte fixture this gives 5.12 ms. Expressing the same service with 912-bit IP packets would also require scaling **both** capacity and traffic rates by 114/128, giving 17,812.5 bits/native of capacity. Combining 912-bit packets with 20,000 bits/native implies 4.56 ms. If measurements show that netem itself charges IP bytes, recompute the laboratory rate targets, serialization expectation, and queue mapping before locking any convention.

The proposed 130-byte fixture would give 20,000 bits/native of capacity, 1,040-bit packets, and nominal serialization of 5.20 ms. Run five equal concurrent CBR flows with stable stream IDs. Stagger the flows by one-fifth of their common CBR period, and record their actual phase and spacing. The sender's integer payload targets below use nearest-integer rounding.

| Aggregate load | Aggregate Ethernet bit/s | Per-flow Ethernet bit/s | Per-flow UDP payload bit/s | Per-flow bits/native | Per-flow packets/native |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10% | 20,000 | 4,000 | 2,707.692 → 2,708 | 400 | 0.384615 |
| 50% | 100,000 | 20,000 | 13,538.462 → 13,538 | 2,000 | 1.923077 |
| 90% | 180,000 | 36,000 | 24,369.231 → 24,369 | 3,600 | 3.461538 |

One flow would require 2,000, 10,000, or 18,000 bits/native at those loads. A scan of 11,763 training samples found configured CBR bitrate values (EqLambda) of 82.2212–3,979.71 bits/native and configured CBR packet rates (AvgPktsLambda) of 0.0766989–5.00079 packets/native. The configured packet means were 790, 1,040, 1,047, 1,057, and 1,072 bits. The proposed 1,040-bit mean occurs in 70,491 CBR training flows; within this size-conditioned subset, EqLambda is 83.2035–3,948.18 bits/native and packet rate is 0.0800034–3.79633 packets/native. The proposed 400/2,000/3,600 bits/native per-flow inputs, even with 5% rate variation, fit these joint ranges. The earlier 912-bit pilot mean is inside the full range but not an observed configured mean. The one-link topology, fixed packet size, and five flows sharing one route still differ from the training workloads. [Data conventions](DATA.md)

## Run and lock the protocol

The calibration runner measured three valid invocations across all loads, plus single-packet, service-train, and queue-fill probes. The realtime-step attempt was rejected under the clock gate. Queue-fill sent 96 probes at 1 Mbit/s UDP payload and verified that netem drops agree with the captured ingress-to-egress deficit. The taps sit outside the qdisc, so they cannot distinguish waiting slots from a packet in service. Calibration supports freezing the 0.1-second/native conversion and the listed packet/rate/clock conventions for held-out evaluation. Keep the 30-slot buffer mapping explicit as an approximation. The 5% rate gate, 20% p95 pacing-deviation gate, 1 ms clock-alignment limit, two-second warmup, ten-second common measurement window, and 0.5-second drain are locked for held-out runs.

1. **Completed in calibration:** The rebuilt Project 4 host image includes ethtool. Each run records image digest, forwarding paths, clocks, qdisc settings and offload states on sender eth1, router eth1/eth2 and receiver eth1. Offloads remain read-only; captures retained individual 130-byte frames. Packet identities, rates and qdisc byte/packet deltas reconcile.
2. **Queue convention:** The queue-fill trials verified that the 4,000-byte budget rounds down to 30 charged 130-byte packets (3,900 bytes or 31,200 bits). Use that as the nominal model buffer for the one shared FIFO queue. The external capture taps cannot determine whether those 30 admitted packets include the one receiving service, so document this as a queue-semantics limitation rather than an exact equivalence.
3. Calibration is complete with three valid runs per load, preserved in `runs/m5-calibration/`; the clock-step run remains excluded. Freeze the 0.1-second/native scale and measurement gates above for held-out evaluation. The calibrated serialization check measured 5.294–5.376 ms for an isolated packet and 5.165–5.250 ms median spacing under backlog, against 5.200 ms expected. The frozen GNN checkpoint is `checkpoints/m3-full.pt`, SHA-256 `29eacd5a27b6308fd81cb5de65445875854d6a9093c1547423f06373b4e025df`. Retain this exact artifact for held-out scoring.
4. The preregistered held-out plan is `runs/m5-heldout/plan.json`. It freezes the two-node `router -> receiver` bottleneck-only graph, one FIFO queue, five deterministic 1,040-bit flows, target per-flow rates of 400/2,000/3,600 bits/native unit at 10/50/90% load, the checkpoint hash, and the run-order seed (`20261206`). Execute five independent lab deployments as paired blocks; each block runs all three loads once, in this fixed order:

   | Block | Load order |
   | --- | --- |
   | 1 | near, low, mid |
   | 2 | low, mid, near |
   | 3 | mid, low, near |
   | 4 | mid, near, low |
   | 5 | low, near, mid |

   Calibration probes are omitted from held-out blocks. This gives five independent invocation-level observations per load while controlling deployment conditions within each block.

   Compare the GNN's per-flow predictions first with each stream's router ingress-to-egress pcap mean, the closest available observation of the modelled bottleneck. This interval includes router forwarding and qdisc-path effects; it is not pure queue residence. Report sender-to-receiver application mean as a secondary system-level measure. Derive each flow's inference rate from its own ingress packet count in the common ten-second cohort using 1,040 Ethernet bits per frame and the frozen 0.1-second/native scale. Never use observed delay, egress count or outcomes as model inputs. Retain invalid invocations and reasons; do not quietly substitute a result. Report eligible and delivered-flow coverage, loss for scored and all attempted runs, run-level signed and absolute gaps, and 95% bootstrap intervals by resampling the five independent blocks within load. With five blocks, percentile intervals are coarse and should be presented as exploratory. Calibration runs are excluded.

   Prepare the plan and inspect its predictions and order before collecting measurements:

   ```bash
   .venv/bin/python scripts/run_m5_heldout.py --prepare
   cat runs/m5-heldout/plan.json
   ```

   The plan is frozen and the checkpoint hash rechecked before collection. Continue the remaining pre-registered blocks with:

   ```bash
   .venv/bin/python scripts/run_m5_heldout.py --live
   ```

   Score completed runs without refitting or changing the checkpoint:

   ```bash
   .venv/bin/python scripts/score_m5_heldout.py --plan runs/m5-heldout/plan.json --output runs/m5-heldout/results.json
   ```
