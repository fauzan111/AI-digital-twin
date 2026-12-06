# Live network pilot

The first M5 pilot checks the measurement system using the Project 4 host image
in a dedicated Containerlab topology. It creates a sender, a Linux forwarding
router and a receiver. The router shapes its receiver-facing interface to
2 Mbit/s using TBF with a child byte-limited FIFO queue.

## Run

Run these commands from this project directory in a session with access to
the local Docker Desktop socket. Preflight checks for the existing images
`netchange-host:1` and `ghcr.io/srl-labs/clab:0.83.0`.

```bash
.venv/bin/python scripts/run_lab_pilot.py --preflight
.venv/bin/python scripts/run_lab_pilot.py --live
```

Build the host image from Project 4's `lab/host` directory if preflight reports
it missing. The live command creates a uniquely named lab, verifies image and
container ownership, and attempts to destroy that lab on completion or failure.
Each run retains its topology, image IDs, logs and measurement artifacts under
`runs/m5-pilot/twin-pilot-*/`. A failed cleanup is recorded in its manifest.

## Measurements

The low and near-capacity cases request 192 kbit/s and 1.728 Mbit/s of UDP
payload for about five seconds each. UDP payload is 1,000 bytes, including
the timestamp header. The estimated Ethernet frame size is 1,042 bytes.
Capture evidence verifies the actual frame size and arrival spacing.

The sender skips overdue pacing slots and records local submission failures
separately. The receiver records unique sequence IDs, duplicates and the
monotonic timestamp immediately after each read. Loss is calculated against
successful local submissions. One-way delay starts immediately before UDP
submission and includes application and kernel scheduling overhead.

The runner records routes, Linux boot and time namespace identities, optional
offload information, queue configuration and counters, periodic queue snapshots,
and a tcpdump capture at the router's ingress. One-way delay requires matching
Linux clock evidence. Any negative matched delay suppresses the timing summary.
Missing traffic, unusable capture or clock evidence makes a trial invalid.

The TBF burst is 4,096 bytes and the child FIFO limit is 16,000 bytes. TBF can
release bursts, and periodic samples can miss short backlog peaks. The raw
capture and queue counters are needed to judge the shaper's behavior.
[TBF documentation](https://man7.org/linux/man-pages/man8/tc-tbf.8.html) ·
[FIFO documentation](https://man7.org/linux/man-pages/man8/tc-bfifo.8.html)

## Current validation and remaining work

The measurement and orchestration tests use controlled clock, socket,
capture and Docker fixtures. The preflight in this workspace reports permission
denied at the local Docker socket and records `measurements: false`.
Container deployment, kernel queue support and real packet delivery remain
unverified in this session.

The two cases establish instrumentation readiness. This payload is larger
than the model's training packet sizes. Time scaling alone cannot change packet
size, so subsequent transfer experiments must select compatible packet sizes,
account for headers and measure sustained pacing before freezing the mapping.
The run manifest records `time_conversion: pending_calibration`.

After a usable live pilot, choose repeated-run and steady-state windows, verify
rates and buffer accounting, and freeze the unit conversion. Then compare both
predictors against repeated lab measurements and estimate the delay gap.
