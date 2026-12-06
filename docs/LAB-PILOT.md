# Containerlab measurement pilot

The pilot checks whether one paced UDP flow can be measured through an isolated
Linux bottleneck. It uses Project 4's `netchange-host:1` image with two endpoints
and one forwarding container. Each run has its own lab name and topology file.
The three containers have no Docker management interfaces. The topology contains
only the two point-to-point data links, with explicit routes between the endpoints.

## Run the readiness check

```bash
.venv/bin/python scripts/run_lab_pilot.py --preflight
```

Preflight checks the local Docker socket and the locally installed
`netchange-host:1` and `ghcr.io/srl-labs/clab:0.83.0` images. It saves
`runs/m5-pilot/preflight.json` without deploying a lab or pulling images.
The workspace sandbox denied access to the Docker socket during preflight.
The current report has `status: blocked` and `measurements: false`.

With Docker access and both images present, start the disposable lab explicitly.

```bash
.venv/bin/python scripts/run_lab_pilot.py --live
```

The live run saves the topology, exact image IDs, tool hash, and trial records to
a new directory under `runs/m5-pilot/`. The runner destroys that specific lab on
exit and records cleanup status. Results from a failed or invalid trial remain
available for diagnosis in the run directory.

## Measurement setup

The router shapes traffic toward the receiver on `eth2`. The token-bucket
shaper uses 2 Mbit/s and a 4,096-byte burst, with a child FIFO queue limited to
16,000 bytes. The two five-second trials target UDP payload rates of 192 kbit/s and
1,728 kbit/s with 1,000-byte payloads. Their estimated Ethernet rates include
28 bytes for IPv4 and UDP and 14 bytes for Ethernet. The ingress capture records
actual frame lengths and spacing. Rate targets and captured rates both appear
in the trial output so pacing shortfalls are visible. [Linux TBF manual](https://man7.org/linux/man-pages/man8/tc-tbf.8.html) · [Linux FIFO manual](https://man7.org/linux/man-pages/man8/tc-pfifo.8.html)

The run records forwarding routes, the Linux boot ID and time namespace for
each container, and available offload settings. Qdisc and link statistics
bracket each trial. The runner also samples the qdisc while traffic is active,
so the maximum observed backlog describes the sampled instants. Sender and
receiver timestamps bracket application submission and reception. The upstream
capture uses its own timestamp domain for inter-arrival spacing.

The first trial establishes the low-load delay. The second exercises pacing
closer to the shaped rate. The pilot records losses among successfully submitted
packets and flags incomplete captures, failed submissions, and incompatible
clock evidence. The 1,000-byte payload is a pacing-fixture choice. The mapping
from lab units and packet sizes to the training distribution is pending
calibration.
