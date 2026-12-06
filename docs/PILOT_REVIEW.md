# First live pilot review

The completed run is `runs/m5-pilot/twin-pilot-8fc40f662b9a`.
The audit recomputed the application summaries from raw sender and receiver
records. A separate reviewer checked the raw pcap rates, packet counts, delay
statistics and queue evidence. The structured audit is
`runs/m5-pilot-audit.json`.

| Measurement | Low | Near |
| --- | ---: | ---: |
| Planned datagrams | 120 | 1,080 |
| Submitted, captured and delivered | 114 | 931 |
| Missed sender slots | 6 | 149 |
| Achieved Ethernet rate | 190.0 kbit/s | 1,550.3 kbit/s |
| Achieved load against 2 Mbit/s | 9.50% | 77.51% |
| Target load | 10.00% | 90.03% |
| Mean application delay | 0.149 ms | 0.093 ms |
| p95 application delay | 0.236 ms | 0.207 ms |
| Sampled queue backlog | 0 bytes | 0 bytes |
| Queue drops and TBF overlimits | 0 | 0 |

Every successfully submitted datagram arrived. The endpoints share the Linux
boot ID, clock implementation and zero monotonic/boottime offsets. Their time
namespace IDs differ. No negative delays or capture-kernel drops were recorded.
Queue counters include three additional packets in low and one in near, so
filtered pcap and application records provide the probe-specific rates.
Offload settings remain unknown because the image lacks ethtool.

## Transfer readiness

The capture contains 1,042-byte Ethernet frames. Serialization alone at
2 Mbit/s would take 4.168 ms. Even the maximum measured application delays
(0.659 ms and 1.031 ms) are lower. These runs demonstrate successful delivery
through a token-bucket shaper with available credits. They do not establish
the packet-service delay expected by the simulator-trained predictor.

TBF releases packets when tokens are available and can transmit bursts at
the underlying interface speed. A unit conversion preserves serialization
time, so scaling cannot resolve this discrepancy. A rate-emulation pilot
must check single-packet delay and a sustained packet train before transfer
evaluation. Netem rate emulates delay from packet size, but it also needs
live verification of timing, overhead and queue behavior.
[TBF manual](https://man7.org/linux/man-pages/man8/tc-tbf.8.html) ·
[Netem manual](https://man7.org/linux/man-pages/man8/tc-netem.8.html)

The sender's achieved rate also fell below the target, particularly at the
near load. The lower mean delay in that trial describes these two runs only.
Repeated trials are required to estimate variability.

## Proposed next pilot

The following values are provisional. They were chosen from training input
ranges, before collecting a new comparison dataset.

| Quantity | Lab value | Native model value |
| --- | ---: | ---: |
| Seconds per native time unit | 0.1 | 1 |
| Capacity | 200,000 bit/s | 20,000 bits/time unit |
| Packet, assuming 42 bytes of overhead | 86-byte UDP payload, 128-byte frame | 1,024 bits |
| Queue limit | 4,000 bytes | 32,000 bits |

Multiply lab bit rates by 0.1 to obtain native rates and multiply predicted
native delay by 0.1 to obtain seconds. Packet sizes and buffers retain their
bit counts. At 10%, 50% and 90% Ethernet load, the payload-rate targets are
13,437.5, 67,187.5 and 120,937.5 bit/s. The sender currently accepts integer
bit rates, so the executed targets must record their rounding explicitly.
The predicted one-link serialization is 5.12 ms under this proposal.

Before freezing the mapping, verify charged packet lengths, queue limits,
actual pacing and serialization on the live link. Capture both ingress and
egress for service-spacing checks. Adjust emulation from pilot evidence and
record the final configuration before held-out comparisons.

After those checks, use five independent runs per load with a two-second
warmup, ten-second measurement window and a drain interval sufficient for
the configured queue. Exclude runs with invalid clocks, incomplete captures,
local send failures, or more than 5% rate deviation from their recorded
target. Preserve every rejected run and reason. Model inputs must describe
the actual offered traffic. Report losses alongside delay so surviving
packets cannot hide overload.

Use the independent run as the uncertainty unit. Report signed mean-delay
gap, MAE and bootstrap 95% intervals across runs. Keep calibration runs
separate from the locked final comparison set. The current two runs provide
instrumentation evidence and are outside that final set.

## Serialization profile

The revised instrumentation runner provides a separate profile. Run it from
the repository root in a Docker-accessible session.

```bash
.venv/bin/python scripts/run_lab_pilot.py --live --profile serialization --output runs/m5-serialization
```

It uses netem rate emulation at 200 kbit/s with overhead 0 and a limit of 31
packets. At the expected 128-byte frame size, this represents 3,968 bytes or
31,744 bits. This is a fixed-packet queue approximation. Netem's waiting queue
has its own packet limit; a child FIFO would receive packets after their
emulated departure time and would not impose the intended waiting-buffer limit.
[Linux netem implementation](https://github.com/torvalds/linux/blob/master/net/sched/sch_netem.c)

The profile records ingress and egress packet captures. It first measures an
isolated packet and a short train offered above link rate, then checks the
sustained low, middle and near-capacity loads. A low-rate single packet checks
serialization delay. A queued short train checks departure spacing. The
profile rejects sustained cases outside 5% of the recorded rate target and
requires the isolated service time and median backlogged spacing to fall
between 90% and 120% of the expected 5.12 ms. It checks FIFO packet order and
checks every packet's ingress-to-egress delay against the service-time floor.
It records the minimum egress spacing as a jitter diagnostic; the median is
used for the backlogged service-time gate. Kernel timer jitter and offloads
still require assessment from live evidence.

The profile retains the proposed time scale in its manifest. Passing the
instrumentation checks is followed by review of those artifacts before the
mapping is frozen for held-out model comparisons.

## Pacing follow-up

Run `twin-pilot-691aaf18a919` passed the isolated-packet, service-train and
low-load checks, with cleanup completed. Middle and near loads fell 5.80%
and 6.50% below their rounded targets, exceeding the existing 5% tolerance.
The trial artifacts remain preserved as invalid evidence.

The sender previously required a full nominal period after each actual
attempt. Ordinary wake-up jitter therefore accumulated into underdelivery.
It now retains absolute nominal deadlines, skips expired slots, and permits
timing recovery with a minimum gap of 80% of the nominal period. Both the
policy and gap are recorded in sender configuration. A controlled-clock
regression verifies that repeated 10% wake-up jitter does not accumulate.
The ingress capture remains the authority for actual arrival spacing and load.
This fix still requires the live profile to verify behavior on Docker's kernel.

## Service-train timing follow-up

Run `twin-pilot-0db1cd176db2` passed the single-packet, sustained low, middle
and near-capacity checks, and cleanup completed. The service train reconciled
all 16 packets with no capture drops and drove ingress above capacity. Its
median backlogged spacing was 5.164 ms, inside the 4.608–6.144 ms gate; the
minimum of 15 spacings was 4.358 ms and alone tripped the previous lower-bound
check. All measured ingress-to-egress packet delays were above the 4.608 ms
floor. The gate now evaluates median spacing while retaining the per-packet
delay floor and above-capacity/queue evidence requirements. The prior manifest
remains invalid; a new live run is required to exercise the revised gate.

Run `twin-pilot-7cb34a2c1aca` completed with all five cases measured and
cleanup completed. The service train had 16 matched packets, zero missed
slots, zero capture drops, a 0.097% ingress-rate error, and 5.115 ms median
backlogged spacing. Its minimum spacing was 4.137 ms; this is retained as a
jitter diagnostic and did not fail the median-based gate. Low, middle and
near-capacity rates were within 0.11% of target, and all packets were matched
in those trials. Application one-way mean delays were 6.233 ms at low,
6.020 ms at middle and 5.721 ms near-capacity; this single run does not show
monotonic delay growth with load. The short above-capacity service train, rather
than these at-or-below-capacity cases, provides the queued-service evidence.
Independent review of the
pcaps and application records found FIFO identity reconciliation in all five
cases; application-minus-router timing was 0.056–0.207 ms on average by case.
The sustained loads were at or below 90% utilization, so they do not establish
steady-state queue saturation; queue service was tested by the short burst.

Clock evidence reports a shared Linux boot ID, identical zero monotonic and
boottime offsets, and `CLOCK_MONOTONIC` across sender, router and receiver;
the time namespace IDs differ. The qdisc reports netem at 25,000 bytes/s
(200,000 bit/s), limit 31, overhead 0. The run's time conversion remains
proposed, not calibrated. Interface offload state is unavailable because
`ethtool` is absent from the lab image. This is a valid instrumentation pilot,
not yet a simulator-to-lab transfer result. Preserve the offload limitation
and evaluate whether to add `ethtool` or document a packet-capture based
alternative before the repeated comparison.

## Transfer workload and image follow-up

The audit of `docs/DATA.md` found that training per-flow generated traffic is
79.354–4,187.88 bits per native unit, and mean generated packet size is
769.309–1,095.249 bits. At the proposed 0.1 second/native unit, the current
single-flow 50% and 90% Ethernet-rate cases correspond to about 6,719 and
12,094 payload bits/native unit, outside the training per-flow rate range.
Those measurements validate the traffic generator and shaping, but they are
not suitable as in-range per-flow transfer inputs. A multi-flow workload
should preserve the aggregate link utilization while keeping each flow and its
packet size within the training ranges. See `docs/M5_TRANSFER_PROTOCOL.md` for
the proposed mapping and acceptance plan.

The Project 4 host image definition now includes `ethtool`. Rebuild
`netchange-host:1` and rerun the pilot before treating offload state as known.
The current successful pilot remains valid instrumentation evidence with
uncontrolled/unknown offload flags; it does not retroactively resolve them.

## Five-flow calibration repeat 1

`runs/m5-calibration/twin-pilot-beb9a3742e16/manifest.json` completed six
measured cases and cleanup. The rebuilt host image made `ethtool` readable on
sender eth1, router eth1/eth2 and receiver eth1. GSO/TSO report on while GRO,
LRO and UDP segmentation report off; settings were recorded, not changed.
Ingress and egress captures preserve individual 130-byte frames in this run.

The isolated router delay was 5.294 ms; the 16-packet service train's median
egress spacing was 5.206 ms against 5.200 ms expected. The queue-fill trial
sent 96 probes: 42 matched router egress and 54 netem drops exactly matched the
54-probe ingress-egress deficit. The capture-derived admitted in-system peak
was 30 packets. It does not distinguish packets waiting from one under service;
the 250 ms qdisc sampling interval also missed this short burst. No queue
waiting/service interpretation is frozen.

Aggregate captured rates were 19.968, 99.944 and 180.024 kbit/s against 20,
100 and 180 kbit/s targets. Maximum per-flow rate deviation was 1.39%; the
largest aggregate p95 spacing deviation was 15.54%, within the provisional
20% gate. Sustained trials had no send misses, packet loss, or capture drops.
This is calibration repeat 1 of 3; repeat twice before deciding whether the
time conversion is stable enough to freeze. The 0.1-second scale remains
proposed and no model transfer score has been measured.

## Calibration attempt 2: rejected clock evidence

`runs/m5-calibration/twin-pilot-5dea47623e38/manifest.json` completed cleanup
but is invalid. The low, middle, queue-fill, isolated and service cases passed;
near-capacity failed the clock-alignment and router-delay floors. The sender's
realtime-minus-monotonic anchor shifted backward by about 2.950 ms during the
12-second run, and the pcap ingress-to-egress delay for sequence 1258 was
2.260 ms while its application monotonic delay was 5.238 ms. Adjacent packet
timestamps show the corresponding offset jump across ingress and egress.
This evidence is consistent with a realtime clock step corrupting that pcap
interval; the netem counters reconciled with zero drops and an empty final
queue, so it does not point to a service-rate failure. Keep the trial as
rejected evidence; do not correct or exclude its outlier after the fact. The
1 ms alignment gate correctly rejects the run. Calibration still has one
valid repeat at that point; rerun the same command under unchanged gates.

## Five-flow calibration repeat 2

`runs/m5-calibration/twin-pilot-70214bafe7b7/manifest.json` completed all six
trials with cleanup. It qualifies as repeat 2. Isolated delay was 5.376 ms and
service-train median spacing was 5.250 ms against 5.200 ms expected. The
queue-fill test again reconciled 54 netem drops from 96 ingress probes, with
42 egressed and a 30-packet admitted in-system peak between capture taps.

Aggregate captured rates were 19.968, 98.696 and 179.920 kbit/s against 20,
100 and 180 kbit/s. The middle sender skipped 12 slots, but its captured rate
was 1.30% below target and within the 5% gate. Per-flow deviations stayed
within 1.72%, and aggregate p95 spacing deviations were 9.55%, 9.61% and
16.77%, within the provisional 20% limit. Sustained trials had no receiver
loss or capture drops. Maximum realtime/monotonic alignment uncertainty was
0.123 ms, below the 1 ms gate. Offloads were readable and unchanged on all four
interfaces; the pcap and qdisc byte counters reconciled.

The two valid repeats give similar low/mid/near router mean delays: 6.026,
6.039 and 5.700 ms in repeat 1; 6.047, 6.012 and 5.703 ms in repeat 2. The
clock-step attempt remains excluded under the predeclared validity gate.

## Five-flow calibration repeat 3

`runs/m5-calibration/twin-pilot-d8638111fe13/manifest.json` completed all six
trials and cleanup. Isolated delay was 5.365 ms; service-train median spacing
was 5.165 ms against 5.200 ms expected. Queue-fill again had 96 probes enter,
42 egress, and 54 netem drops; the capture-derived peak was 30 concurrently
admitted probes, without resolving waiting-versus-in-service occupancy.

Aggregate captured rates were 19.968, 99.840 and 179.920 kbit/s against 20,
100 and 180 kbit/s. Maximum per-flow rate deviation was 1.39%; aggregate p95
spacing deviations were 9.49%, 8.83% and 16.80%, within the 20% gate. One
middle-load sender slot was missed, while measured rate stayed within the 5%
gate. There was no receiver loss or capture drop. Maximum clock alignment
uncertainty was 0.051 ms; offload state was readable and unchanged.

This is the third valid repeat; the separate realtime-step attempt remains
excluded. Freeze 0.1 seconds/native time unit, 20,000 capacity bits/native,
1,040-bit packets and the existing held-out gates for transfer evaluation.
The 31,200-bit nominal buffer remains an explicit approximation: the taps
cannot distinguish waiting packets from a packet in service. At calibration
close there was no model transfer score; held-out results are reviewed below.

## Held-out transfer and low-load supplement

The original five-block held-out schedule scored 5/5 mid and near trials and
4/5 low trials. Block-01 low was invalid because its minimum router pcap delay
(4.473 ms) fell below the runner's 4.680 ms floor, even though its rate,
pacing, clock, and delivery evidence otherwise passed. The frozen plan omitted
that floor from its explicit acceptance list; retain this protocol mismatch in
the interpretation.

A separate one-attempt low-load supplement was registered with the 4.680 ms
minimum stated explicitly. Manifest `runs/m5-heldout/twin-pilot-eb5d70ada6e4/manifest.json`
completed cleanup and passed all gates: minimum router delay 5.219 ms, clock
uncertainty 0.000802 ms, pacing p95 below 20%, and 192/192 packets delivered.
Combining it with the original four valid low blocks yields 5/5 low flow
coverage and 0.608 ms mean absolute router-delay gap (95% block bootstrap
interval 0.593–0.620 ms). Since the added run followed the original randomized
schedule, present the combined low estimate as supplemented and exploratory.
Full results and limits are in `docs/M5_HELDOUT_FINDINGS.md`.
