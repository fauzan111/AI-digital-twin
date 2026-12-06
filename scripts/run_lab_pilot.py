"""Preflight or run the isolated M5 constant-rate UDP pilot."""

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from uuid import UUID, uuid4

CLAB_IMAGE = "ghcr.io/srl-labs/clab:0.83.0"
NODE_IMAGE = "netchange-host:1"
NODES = ("sender", "router", "receiver")
SOURCE, DESTINATION = "192.0.2.1", "198.51.100.2"
PORT = 49152
CAPACITY_BPS = 2_000_000
TBF_BURST_BYTES = 4096
FIFO_LIMIT_BYTES = 16_000
PAYLOAD_BYTES = 1000
LAB_TOOL = Path(__file__).resolve().parents[1] / "src" / "twin" / "lab.py"
REMOTE_TOOL = "/tmp/twin-lab.py"
TRIALS = (("low", 192_000, 120), ("near", 1_728_000, 1080))
_ETHERNET_OVERHEAD_BYTES = 42
_PROBE_HEADER = struct.Struct("!4s16sIQ")
_RATE_TOLERANCE = 0.05
_SERVICE_MINIMUM_FRACTION = 0.9
_SERVICE_MAXIMUM_FRACTION = 1.2
_STREAM_COUNT = 5
_SOURCE_PORT_BASE = 40_000
_WARMUP_SECONDS = 2
_MEASUREMENT_SECONDS = 10
_DRAIN_SECONDS = 0.5
_PROVISIONAL_PACING_TOLERANCE = 0.2


@dataclass(frozen=True)
class PilotProfile:
    name: str
    capacity_bps: int
    payload_bytes: int
    buffer_budget_bytes: int
    trials: tuple[tuple[str, int, int], ...]

    @property
    def frame_bytes(self) -> int:
        return self.payload_bytes + _ETHERNET_OVERHEAD_BYTES

    @property
    def serialization_ns(self) -> int:
        return self.frame_bytes * 8 * 10**9 // self.capacity_bps

    @property
    def packet_limit(self) -> int:
        return self.buffer_budget_bytes // self.frame_bytes


LEGACY = PilotProfile("legacy", CAPACITY_BPS, PAYLOAD_BYTES, FIFO_LIMIT_BYTES, TRIALS)
SERIALIZATION = PilotProfile(
    "serialization",
    200_000,
    88,
    4_000,
    (
        ("single_packet", 13_538, 1),
        ("service_train", 500_000, 16),
        ("queue_fill", 1_000_000, 96),
        ("low", 2_708, 0),
        ("mid", 13_538, 0),
        ("near", 24_369, 0),
    ),
)
_PROFILES = {profile.name: profile for profile in (LEGACY, SERIALIZATION)}
_TARGET_LOAD = {"low": 0.1, "mid": 0.5, "near": 0.9}


def _docker(*args: str, timeout: int = 30, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(["docker", *args], check=False, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"docker {args[0]} failed ({result.returncode}): {detail}")
    return result


def preflight() -> dict:
    """Check the local Docker socket and images without deploying or pulling."""
    report = {"status": "blocked", "measurements": False}
    try:
        host = os.environ.get("DOCKER_HOST")
        if not host or os.environ.get("DOCKER_CONTEXT"):
            host = _docker(
                "context", "inspect", "--format", "{{.Endpoints.docker.Host}}", timeout=10
            ).stdout.strip()
        if not host.startswith("unix://"):
            raise RuntimeError("The pilot requires a local Docker Unix socket")
        report["docker"] = _docker(
            "info",
            "--format",
            "{{.ServerVersion}} {{.KernelVersion}} {{.Architecture}}",
            timeout=10,
        ).stdout.strip()
        report["images"] = {
            image: _docker("image", "inspect", "--format", "{{.Id}}", image, timeout=10).stdout.strip()
            for image in (CLAB_IMAGE, NODE_IMAGE)
        }
        if not LAB_TOOL.is_file():
            raise RuntimeError(f"Lab tool is missing at {LAB_TOOL}")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        return {**report, "reason": str(error)}
    report["status"] = "ready"
    return report


def _topology(name: str) -> dict:
    return {
        "name": name,
        "mgmt": {"network": name, "ipv4-subnet": "auto", "ipv6-subnet": "auto"},
        "topology": {
            "defaults": {
                "kind": "linux",
                "image": NODE_IMAGE,
                "image-pull-policy": "Never",
                "network-mode": "none",
                "labels": {"org.twin.pilot": name},
            },
            "nodes": {node: {} for node in NODES},
            "links": [
                {"endpoints": ["sender:eth1", "router:eth1"]},
                {"endpoints": ["router:eth2", "receiver:eth1"]},
            ],
        },
    }


def _save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _verify_clocks(clocks: dict) -> None:
    for key in ("boot_id", "time_namespace_offsets"):
        values = [clock.get(key) for clock in clocks.values()]
        missing = any(value is None or value == "" for value in values)
        if not values or missing or any(value != values[0] for value in values):
            raise RuntimeError(f"Unable to verify shared Linux clock domain for {key}")


class PilotLab:
    def __init__(self, directory: Path, profile: PilotProfile = LEGACY):
        self.directory = directory
        self.name = directory.name
        self.topology = directory / "pilot.clab.yml"
        self.profile = profile

    def node(self, role: str) -> str:
        return f"clab-{self.name}-{role}"

    def clab(self, action: str, *options: str) -> None:
        directory = str(self.directory)
        result = _docker(
            "run",
            "--rm",
            "--pull=never",
            "--privileged",
            "--network",
            "host",
            "--pid",
            "host",
            "-v",
            "/var/run/docker.sock:/var/run/docker.sock",
            "-v",
            "/var/run/netns:/var/run/netns",
            "-v",
            "/var/lib/docker/containers:/var/lib/docker/containers",
            "-v",
            f"{directory}:{directory}",
            "-w",
            directory,
            CLAB_IMAGE,
            "containerlab",
            action,
            "-t",
            self.topology.name,
            *options,
            timeout=180,
            check=False,
        )
        (self.directory / f"{action}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Containerlab {action} failed. See {action}.log")

    def execute(self, role: str, *args: str, **options) -> subprocess.CompletedProcess:
        return _docker("exec", self.node(role), *args, **options)

    def setup(self, image_id: str) -> dict:
        for role in NODES:
            info = json.loads(_docker("inspect", self.node(role)).stdout)[0]
            if (
                info["Config"]["Labels"].get("org.twin.pilot") != self.name
                or info["HostConfig"]["NetworkMode"] != "none"
                or info["Image"] != image_id
            ):
                raise RuntimeError(f"Unexpected ownership, network mode or image on {self.node(role)}")
            _docker("cp", str(LAB_TOOL), f"{self.node(role)}:{REMOTE_TOOL}")

        self.execute("router", "sysctl", "-w", "net.ipv4.ip_forward=1")
        for role, interface, address in (
            ("sender", "eth1", f"{SOURCE}/30"),
            ("router", "eth1", "192.0.2.2/30"),
            ("router", "eth2", "198.51.100.1/30"),
            ("receiver", "eth1", f"{DESTINATION}/30"),
        ):
            self.execute(role, "ip", "link", "set", interface, "up")
            self.execute(role, "ip", "addr", "replace", address, "dev", interface)
        self.execute("sender", "ip", "route", "replace", "198.51.100.0/30", "via", "192.0.2.2", "dev", "eth1")
        self.execute(
            "receiver", "ip", "route", "replace", "192.0.2.0/30", "via", "198.51.100.1", "dev", "eth1"
        )

        routes = {
            "sender": self.execute("sender", "ip", "-j", "route", "get", DESTINATION, "from", SOURCE),
            "router": self.execute(
                "router", "ip", "-j", "route", "get", DESTINATION, "from", SOURCE, "iif", "eth1"
            ),
            "receiver": self.execute("receiver", "ip", "-j", "route", "get", SOURCE, "from", DESTINATION),
        }
        routes = {role: json.loads(result.stdout)[0] for role, result in routes.items()}
        _save(self.directory / "routes.json", routes)
        if (
            routes["sender"].get("dev") != "eth1"
            or routes["sender"].get("gateway") != "192.0.2.2"
            or routes["router"].get("dev") != "eth2"
            or routes["receiver"].get("dev") != "eth1"
            or routes["receiver"].get("gateway") != "198.51.100.1"
        ):
            raise RuntimeError("Observed routes differ from the pilot topology")

        clocks = {
            role: json.loads(self.execute(role, "python3", REMOTE_TOOL, "clock").stdout) for role in NODES
        }
        _save(self.directory / "clocks.json", clocks)
        _verify_clocks(clocks)

        offloads = {}
        for role, interface in (
            ("sender", "eth1"),
            ("router", "eth1"),
            ("router", "eth2"),
            ("receiver", "eth1"),
        ):
            result = self.execute(role, "ethtool", "-k", interface, check=False)
            offloads[f"{role}:{interface}"] = {
                "available": result.returncode == 0,
                "output": result.stdout or result.stderr,
            }
        _save(self.directory / "offloads.json", offloads)
        if self.profile.name == "serialization" and not all(
            evidence["available"] and evidence["output"].strip() for evidence in offloads.values()
        ):
            raise RuntimeError("The calibration profile requires readable ethtool offload evidence")
        # Resolve neighbor entries before the recorded traffic.
        self.execute("sender", "ping", "-c", "1", "-W", "2", DESTINATION)
        return {"routes": "routes.json", "clocks": "clocks.json", "offloads": "offloads.json"}

    def shape(self) -> None:
        if self.profile.name == "serialization":
            # The egress skb already includes the Ethernet header. Netem's own
            # time queue holds waiting packets, so limit it directly.
            self.execute(
                "router",
                "tc",
                "qdisc",
                "replace",
                "dev",
                "eth2",
                "root",
                "handle",
                "10:",
                "netem",
                "limit",
                str(self.profile.packet_limit),
                "rate",
                f"{self.profile.capacity_bps}bit",
                "0",
            )
            return
        self.execute(
            "router",
            "tc",
            "qdisc",
            "replace",
            "dev",
            "eth2",
            "root",
            "handle",
            "10:",
            "tbf",
            "rate",
            f"{CAPACITY_BPS}bit",
            "burst",
            str(TBF_BURST_BYTES),
            "limit",
            str(FIFO_LIMIT_BYTES),
        )
        self.execute(
            "router",
            "tc",
            "qdisc",
            "replace",
            "dev",
            "eth2",
            "parent",
            "10:1",
            "handle",
            "20:",
            "bfifo",
            "limit",
            str(FIFO_LIMIT_BYTES),
        )

    def qdisc_snapshot(self) -> dict:
        command = ("tc", "-s", "-d", "-j", "qdisc", "show", "dev", "eth2")
        if self.profile.name == "serialization":
            # Use the router's pcap clock domain to bracket the counter read.
            raw = self.execute(
                "router",
                "python3",
                "-c",
                "import json,subprocess,sys,time; start=time.time_ns(); "
                "data=subprocess.check_output(sys.argv[1:]); end=time.time_ns(); "
                "print(json.dumps({'router_realtime_start_ns':start,'router_realtime_end_ns':end,"
                "'qdisc':json.loads(data)}))",
                *command,
            )
            clocked = json.loads(raw.stdout)
            qdisc = clocked["qdisc"]
        else:
            qdisc = json.loads(self.execute("router", *command).stdout)
        by_handle = {q["handle"]: q for q in qdisc}
        if self.profile.name == "serialization":
            root = by_handle.get("10:", {})
            options = root.get("options", {})
            rate = options.get("rate", {})
            if (
                root.get("kind") != "netem"
                or options.get("limit") != self.profile.packet_limit
                or not isinstance(rate, dict)
                or rate.get("rate") != self.profile.capacity_bps // 8
                or rate.get("packetoverhead", 0) != 0
                or rate.get("cellsize", 0) != 0
                or rate.get("celloverhead", 0) != 0
            ):
                raise RuntimeError("The live netem rate, packet limit or overhead differs from the profile")
            return {"monotonic_ns_host": time.monotonic_ns(), **clocked}
        root, fifo = by_handle.get("10:", {}), by_handle.get("20:", {})
        if root.get("kind") != "tbf" or fifo.get("kind") != "bfifo" or fifo.get("parent") != "10:1":
            raise RuntimeError("The bottleneck requires the configured TBF and child bfifo qdiscs")
        if fifo.get("options", {}).get("limit") != FIFO_LIMIT_BYTES:
            raise RuntimeError("The active bfifo limit does not match the configured byte limit")
        return {"monotonic_ns_host": time.monotonic_ns(), "qdisc": qdisc}

    def snapshot(self) -> dict:
        snapshot = self.qdisc_snapshot()
        interfaces = {
            role: json.loads(self.execute(role, "ip", "-j", "-s", "-d", "link", "show").stdout)
            for role in NODES
        }
        return {**snapshot, "interfaces": interfaces}

    @contextmanager
    def background(self, role: str, directory: Path, name: str, *args: str):
        with (
            (directory / f"{name}.json").open("w", encoding="utf-8") as out,
            (directory / f"{name}.log").open("w", encoding="utf-8") as err,
        ):
            process = subprocess.Popen(["docker", "exec", self.node(role), *args], stdout=out, stderr=err)
            try:
                yield process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def _wait_ready(process: subprocess.Popen, log_file: Path, text: str) -> None:
    deadline = time.monotonic() + 8
    while process.poll() is None and time.monotonic() < deadline:
        if text in log_file.read_text(encoding="utf-8"):
            return
        time.sleep(0.05)
    raise RuntimeError(f"Readiness check failed. See {log_file}")


def summarize_capture(path: Path, *, probe_run: UUID | None = None, account_background: bool = False) -> dict:
    """Summarize the original frame lengths and timestamps in a tcpdump pcap."""
    formats = {
        b"\xd4\xc3\xb2\xa1": ("<", 1000),
        b"\xa1\xb2\xc3\xd4": (">", 1000),
        b"\x4d\x3c\xb2\xa1": ("<", 1),
        b"\xa1\xb2\x3c\x4d": (">", 1),
    }
    timestamps = []
    frame_bytes_after_first = 0
    lengths = set()
    probes = {}
    probe_ports = {}
    background = []
    unrecognized = duplicates = 0
    with path.open("rb") as capture:
        header = capture.read(24)
        if len(header) != 24 or header[:4] not in formats:
            raise ValueError("Expected a classic pcap capture")
        order, fractional_ns = formats[header[:4]]
        if struct.unpack(order + "I", header[20:])[0] & 0xFFFF != 1:
            raise ValueError("Expected an Ethernet capture at the router ingress")
        packet_header = struct.Struct(order + "IIII")
        while frame := capture.read(packet_header.size):
            if len(frame) != packet_header.size:
                raise ValueError("Truncated pcap packet header")
            seconds, fraction, included, original = packet_header.unpack(frame)
            data = capture.read(included)
            if included > original or len(data) != included:
                raise ValueError("Invalid pcap frame lengths")
            timestamp = seconds * 1_000_000_000 + fraction * fractional_ns
            if probe_run is not None:
                # This fixture uses untagged Ethernet and IPv4 without options or fragmentation.
                if (
                    len(data) < _ETHERNET_OVERHEAD_BYTES + _PROBE_HEADER.size
                    or data[12:15] != b"\x08\x00\x45"
                    or data[23] != 17
                    or int.from_bytes(data[20:22], "big") & 0x3FFF
                ):
                    magic, token = None, None
                else:
                    magic, token, sequence, stamp = _PROBE_HEADER.unpack_from(data, _ETHERNET_OVERHEAD_BYTES)
                if magic != b"TWN1" or token != probe_run.bytes:
                    if account_background:
                        background.append((timestamp, original))
                        continue
                    unrecognized += 1
                elif sequence in probes:
                    duplicates += 1
                else:
                    probes[sequence] = (stamp, timestamp)
                    probe_ports[sequence] = int.from_bytes(data[34:36], "big")
            if timestamps:
                frame_bytes_after_first += original
            timestamps.append(timestamp)
            lengths.add(original)

    intervals = sorted(after - before for before, after in pairwise(timestamps))
    valid_spacing = bool(intervals) and intervals[0] >= 0 and sum(intervals) > 0
    result = {
        "frames": len(timestamps),
        "original_ethernet_frame_sizes_bytes": sorted(lengths),
        "spacing_ns": {
            "p50": statistics.median(intervals),
            "p95": intervals[math.ceil(0.95 * len(intervals)) - 1],
        }
        if valid_spacing
        else None,
        "ethernet_capture_bps": frame_bytes_after_first * 8e9 / sum(intervals) if valid_spacing else None,
    }
    if probe_run is not None:
        result.update(
            probes=probes,
            unrecognized_frames=unrecognized,
            duplicate_probe_frames=duplicates,
            minimum_spacing_ns=intervals[0] if valid_spacing else None,
        )
    if account_background:
        result.update(probe_ports=probe_ports, background=background)
    return result


def _trial_issues(
    application: dict,
    capture: dict,
    qdisc_samples: list,
    *,
    profile: PilotProfile = LEGACY,
    single: bool = False,
    require_queue_samples: bool = True,
    require_delivery: bool = True,
) -> list[str]:
    traffic = application["traffic"]
    problems = []
    if application["sender_status"] != "complete" or traffic["send_failed_packets"]:
        problems.append("The sender reported submission errors")
    if application["receiver_status"] not in {"complete", "timeout"} or (
        require_delivery and not traffic["matched_packets"]
    ):
        problems.append("The receiver produced no usable matched traffic")
    if application["one_way_delay_ns"] is None or traffic["negative_delay_records"]:
        problems.append("The one-way timestamps did not reconcile in a verified clock domain")
    if (not single and capture["spacing_ns"] is None) or capture["frames"] != traffic["sent_packets"]:
        problems.append("Upstream capture spacing or frame counts did not reconcile")
    if capture["original_ethernet_frame_sizes_bytes"] != [profile.frame_bytes]:
        problems.append("Observed Ethernet frame lengths differ from the fixture size")
    if not single and require_queue_samples and not qdisc_samples:
        problems.append("No queue snapshots were collected during traffic")
    return problems


def _kernel_drops(log: Path) -> int | None:
    match = re.search(r"(?m)^(\d+) packets? dropped by kernel\s*$", log.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else None


def _counter_checks(before: dict, after: dict, downstream: dict, frame_bytes: int) -> tuple[list[str], dict]:
    start = before["router_realtime_end_ns"]
    end = after["router_realtime_start_ns"]
    background = [size for stamp, size in downstream["background"] if start <= stamp < end]
    ambiguous = sum(
        before["router_realtime_start_ns"] <= stamp < start or end <= stamp < after["router_realtime_end_ns"]
        for stamp, _ in downstream["background"]
    )
    initial, final = (
        next(q for q in snapshot["qdisc"] if q["handle"] == "10:") for snapshot in (before, after)
    )
    fields = ("bytes", "packets", "drops")
    delta = {key: final[key] - initial[key] if key in final and key in initial else None for key in fields}
    expected = {
        "bytes": downstream["frames"] * frame_bytes + sum(background),
        "packets": downstream["frames"] + len(background),
    }
    issues = []
    if final.get("backlog") != 0 or final.get("qlen") != 0:
        issues.append("Netem did not report zero backlog and queue length after drain")
    if start >= end or ambiguous or any(delta[key] != value for key, value in expected.items()):
        issues.append("Netem byte/packet delta did not reconcile with probe and background egress frames")
    return issues, {
        "delta": delta,
        "expected_bytes_and_packets": expected,
        "non_probe_packets_in_counter_window": len(background),
        "non_probe_bytes_in_counter_window": sum(background),
        "ambiguous_non_probe_packets": ambiguous,
        "final_backlog_bytes": final.get("backlog"),
        "final_queue_packets": final.get("qlen"),
    }


def _outstanding_peak(ingress_ns: list[int], egress_ns: list[int]) -> dict:
    """Bound the peak event balance when the two taps share a timestamp."""
    events = {}
    for stamps, column in ((ingress_ns, 0), (egress_ns, 1)):
        for stamp in stamps:
            events.setdefault(stamp, [0, 0])[column] += 1
    outstanding = lower = upper = 0
    for _, (arrivals, departures) in sorted(events.items()):
        upper = max(upper, outstanding + arrivals)
        outstanding += arrivals - departures
        lower = max(lower, outstanding)
    return {"lower_packets": lower, "upper_packets": upper, "final_packets": outstanding}


def _queue_fill_checks(
    profile: PilotProfile,
    upstream: dict,
    downstream: dict,
    before: dict,
    counters: dict,
    samples: list,
) -> tuple[list[str], dict]:
    ingress = upstream["probes"]
    egress = downstream["probes"]
    admitted = {seq for seq, (stamp, _) in egress.items() if seq in ingress and ingress[seq][0] == stamp}
    unexplained = len(ingress) - len(admitted)
    drops = counters["delta"]["drops"]
    initial = next(q for q in before["qdisc"] if q["handle"] == "10:")
    start = min((stamp for _, stamp in ingress.values()), default=None)
    end = max((stamp for _, stamp in [*ingress.values(), *egress.values()]), default=None)
    competing = (
        sum(start <= stamp <= end for capture in (upstream, downstream) for stamp, _ in capture["background"])
        if start is not None
        else 0
    )
    ordered = all(egress[seq][1] >= ingress[seq][1] for seq in admitted)
    issues = []
    if (
        len(ingress) <= profile.packet_limit
        or (upstream["ethernet_capture_bps"] or 0) <= profile.capacity_bps
    ):
        issues.append("Queue-fill offered traffic did not exceed the fixed queue limit and service rate")
    if not drops or drops != unexplained or len(admitted) != len(egress):
        issues.append("Queue-fill ingress/egress deficit did not reconcile with positive netem drops")
    if initial.get("backlog") != 0 or initial.get("qlen") != 0 or competing:
        issues.append("Queue-fill admission was not isolated from initial backlog or competing frames")
    if not ordered:
        issues.append("Queue-fill captures showed an admitted probe leaving before ingress")

    qlens = [q["qlen"] for sample in samples for q in sample["qdisc"] if q["handle"] == "10:" and "qlen" in q]
    return issues, {
        "configured_packet_limit": profile.packet_limit,
        "ingress_probes": len(ingress),
        "matched_egress_probes": len(admitted),
        "ingress_without_matching_egress": unexplained,
        "netem_drop_delta": drops,
        "competing_capture_frames_during_probe_span": competing,
        "raw_ingress_minus_egress_peak": _outstanding_peak(
            [stamp for _, stamp in ingress.values()], [stamp for _, stamp in egress.values()]
        ),
        "admitted_probe_in_system_peak_estimate": (
            _outstanding_peak(
                [ingress[seq][1] for seq in admitted],
                [egress[seq][1] for seq in admitted],
            )
            if admitted and ordered
            else None
        ),
        "sampled_max_qdisc_qlen": max(qlens, default=None),
        "waiting_vs_in_service": "unresolved",
        "interpretation": (
            "The raw balance retains drops because their timestamps are unknown. "
            "The admitted balance spans router ingress through egress. The taps sit outside qdisc "
            "admission, scheduling and service boundaries, so neither peak distinguishes waiting slots "
            "from a packet in service."
        ),
    }


def _cohort_checks(
    sender: dict,
    receiver: dict,
    upstream: dict,
    downstream: dict,
    frame_bytes: int,
) -> tuple[list[str], dict]:
    from twin.lab import _spacing_and_rate, _stats

    config = sender["config"]
    streams = config["streams"]
    before, after = sender["clock_anchors"]
    offsets = [anchor["realtime_ns"] - anchor["monotonic_ns"] for anchor in (before, after)]
    offset = sum(offsets) // 2
    uncertainty = (abs(offsets[1] - offsets[0]) + max(a["read_span_ns"] for a in (before, after))) // 2
    start = config["window"]["measurement_start_ns"] + offset
    end = config["window"]["measurement_end_ns"] + offset
    duration = (end - start) / 1e9
    issues = []
    if uncertainty > 1_000_000:
        issues.append("Clock alignment uncertainty exceeded one millisecond")
    sent = {packet["sequence"]: packet for packet in sender["records"]}
    received = {packet["sequence"]: packet for packet in receiver["records"]}
    for sequence, packet in sent.items():
        expected = streams[sequence % len(streams)]
        if (
            packet["stream_id"] != expected["id"]
            or packet["source_port"] != expected["source_port"]
            or upstream["probe_ports"].get(sequence) != expected["source_port"]
            or (
                sequence in downstream["probes"]
                and downstream["probe_ports"].get(sequence) != expected["source_port"]
            )
            or (
                sequence in received
                and (
                    received[sequence].get("stream_id") != expected["id"]
                    or received[sequence]["source_port"] != expected["source_port"]
                )
            )
        ):
            issues.append("Stream assignment failed application/probe source-port reconciliation")
            break
    in_window = {seq: capture for seq, capture in upstream["probes"].items() if start <= capture[1] < end}
    target_rate = config["per_stream_payload_bps"] * frame_bytes / config["payload_bytes"]

    def report(cohort: dict, target: float, period: float) -> dict:
        egress = {seq: downstream["probes"][seq] for seq in cohort if seq in downstream["probes"]}
        delivered = {
            seq: received[seq]
            for seq, (stamp, _) in cohort.items()
            if seq in received and received[seq]["send_ns"] == stamp
        }
        ingress_rate = 8 * frame_bytes * len(cohort) / duration
        stamps = sorted(stamp for _, stamp in cohort.values())
        pacing = _stats(abs((right - left) / period - 1) for left, right in pairwise(stamps))
        phase = _stats(
            stamp - (sent[seq]["scheduled_ns"] + offset) for seq, (_, stamp) in cohort.items() if seq in sent
        )
        return {
            "target_ingress_ethernet_bps": target,
            "ingress_ethernet_bps": ingress_rate,
            "ingress_rate_relative_error": abs(ingress_rate - target) / target,
            "ingress_packets": len(cohort),
            "egress_packets": len(egress),
            "delivered_packets": len(delivered),
            "missing_from_receiver": len(cohort) - len(delivered),
            "missing_from_router_egress": len(cohort) - len(egress),
            "missing_after_router_egress": len(egress.keys() - delivered.keys()),
            "nominal_ingress_packet_period_ns": period,
            "ingress_spacing_relative_error": pacing,
            "ingress_phase_error_from_scheduled_ns": phase,
            "ingress_spacing_ns": _spacing_and_rate((stamp for _, stamp in cohort.values()), frame_bytes)[
                "spacing_ns"
            ],
            "egress_spacing_ns": _spacing_and_rate((stamp for _, stamp in egress.values()), frame_bytes)[
                "spacing_ns"
            ],
            "router_delay_ns": _stats(timestamp - cohort[seq][1] for seq, (_, timestamp) in egress.items()),
            "application_delay_ns": _stats(
                packet["receive_ns"] - packet["send_ns"] for packet in delivered.values()
            ),
        }

    per_stream = {}
    for stream in streams:
        cohort = {
            seq: capture for seq, capture in in_window.items() if seq % len(streams) + 1 == stream["id"]
        }
        per_stream[str(stream["id"])] = {**stream, **report(cohort, target_rate, config["slot_period_ns"])}
    aggregate = report(in_window, target_rate * len(streams), config["slot_period_ns"] / len(streams))
    if any(
        item["ingress_rate_relative_error"] > _RATE_TOLERANCE for item in (aggregate, *per_stream.values())
    ):
        issues.append("Fixed-window aggregate or per-stream ingress rate differed by more than 5%")
    if any(
        item["ingress_spacing_relative_error"]["p95"] is None
        or item["ingress_spacing_relative_error"]["p95"] > _PROVISIONAL_PACING_TOLERANCE
        for item in (aggregate, *per_stream.values())
    ):
        issues.append("Ingress pacing exceeded the provisional 20% p95 spacing deviation")
    if any(
        item["missing_from_receiver"] or item["missing_from_router_egress"] or item["missing_after_router_egress"]
        for item in (aggregate, *per_stream.values())
    ):
        issues.append("Multistream load traffic had packet loss between measurement boundaries")
    return issues, {
        "warmup_seconds": _WARMUP_SECONDS,
        "measurement_seconds": duration,
        "minimum_drain_seconds": _DRAIN_SECONDS,
        "measurement_start_router_realtime_ns": start,
        "measurement_end_router_realtime_ns": end,
        "clock_alignment_uncertainty_ns": uncertainty,
        "aggregate": aggregate,
        "streams": per_stream,
        "provisional_p95_spacing_relative_error_limit": _PROVISIONAL_PACING_TOLERANCE,
    }


def _serialization_checks(
    label: str,
    rate: int,
    profile: PilotProfile,
    application: dict,
    upstream: dict,
    downstream: dict,
    sender: dict,
    receiver: dict,
    samples: list,
) -> tuple[list[str], dict]:
    single = label == "single_packet"
    multistream = bool(sender.get("config", {}).get("streams"))
    issues = _trial_issues(
        application,
        upstream,
        samples,
        profile=profile,
        single=single,
        require_queue_samples=label in _TARGET_LOAD,
        require_delivery=not multistream,
    )
    if any(
        capture["kernel_drops"] != 0 or capture["unrecognized_frames"] or capture["duplicate_probe_frames"]
        for capture in (upstream, downstream)
    ):
        issues.append("A capture reported drops, unknown frames or duplicate sequence IDs")
    if downstream["original_ethernet_frame_sizes_bytes"] != [profile.frame_bytes]:
        issues.append("Egress Ethernet frame lengths differ from the fixture size")

    sent = {packet["sequence"]: packet["send_ns"] for packet in sender["records"]}
    delivered = {packet["sequence"]: packet["send_ns"] for packet in receiver["records"]}
    ingress = {sequence: stamp for sequence, (stamp, _) in upstream["probes"].items()}
    egress = {sequence: stamp for sequence, (stamp, _) in downstream["probes"].items()}
    receivers_match_egress = (
        all(
            egress.get(packet["sequence"]) == packet["send_ns"]
            and downstream["probe_ports"].get(packet["sequence"]) == packet["source_port"]
            for packet in receiver["records"]
        )
        if multistream
        else egress == delivered
    )
    if (
        ingress != sent
        or not receivers_match_egress
        or any(sent.get(seq) != stamp for seq, stamp in egress.items())
    ):
        issues.append("Capture, submitted and delivered probe identities did not reconcile")
    if list(egress) != [sequence for sequence in ingress if sequence in egress]:
        issues.append("Egress probe order differed from FIFO ingress order for delivered packets")
    delays = sorted(
        timestamp - upstream["probes"][sequence][1]
        for sequence, (stamp, timestamp) in downstream["probes"].items()
        if ingress.get(sequence) == stamp
    )
    expected_ns = profile.serialization_ns
    minimum_ns = math.ceil(expected_ns * _SERVICE_MINIMUM_FRACTION)
    maximum_ns = math.floor(expected_ns * _SERVICE_MAXIMUM_FRACTION)
    if not delays or delays[0] < minimum_ns:
        issues.append("Router ingress-to-egress delay did not meet the serialization lower bound")
    application_delay = application["one_way_delay_ns"]
    if (
        application_delay is not None
        and (not multistream or application["traffic"]["matched_packets"])
        and (application_delay["min"] is None or application_delay["min"] < minimum_ns)
    ):
        issues.append("Application one-way delay fell below the serialization lower bound")
    if single:
        if len(delays) != 1:
            issues.append("Single-packet serialization requires exactly one matched probe")
        elif delays[0] > maximum_ns:
            issues.append("Single-packet router delay exceeded the serialization upper bound")

    achieved_rate = upstream["ethernet_capture_bps"]
    rate_target = rate * profile.frame_bytes / profile.payload_bytes
    relative_error = abs(achieved_rate - rate_target) / rate_target if achieved_rate is not None else None
    if (
        label in _TARGET_LOAD
        and not sender.get("config", {}).get("streams")
        and (relative_error is None or relative_error > _RATE_TOLERANCE)
    ):
        issues.append("Achieved ingress Ethernet rate differed from the rounded target by more than 5%")
    if label == "service_train":
        if achieved_rate is None or achieved_rate <= profile.capacity_bps:
            issues.append("Service train did not drive the bottleneck above capacity")
        # A true service-train probe must enqueue another packet before the previous ends.
        backlogged_pairs = [
            after[1] - before[1]
            for (prev, before), (sequence, after) in pairwise(downstream["probes"].items())
            if prev in upstream["probes"]
            and sequence in upstream["probes"]
            and upstream["probes"][sequence][1] <= before[1]
        ]
        if (
            not backlogged_pairs
            or statistics.median(backlogged_pairs) > maximum_ns
            or statistics.median(backlogged_pairs) < minimum_ns
        ):
            issues.append("Backlogged egress spacing fell outside the service-train tolerance")
    else:
        backlogged_pairs = []
    return issues, {
        "expected_serialization_ns": expected_ns,
        "minimum_accepted_serialization_ns": minimum_ns,
        "maximum_accepted_single_probe_or_median_spacing_ns": maximum_ns,
        "delay_capture_clock": "same router software pcap timestamp domain",
        "matched_probe_delay_ns": {
            "count": len(delays),
            "min": delays[0] if delays else None,
            "median": statistics.median(delays) if delays else None,
            "max": delays[-1] if delays else None,
        },
        "backlogged_egress_spacing_count": len(backlogged_pairs),
        "minimum_backlogged_egress_spacing_ns": min(backlogged_pairs, default=None),
        "median_backlogged_egress_spacing_ns": statistics.median(backlogged_pairs)
        if backlogged_pairs
        else None,
        "rounded_target_ethernet_bps": rate_target,
        "ingress_ethernet_rate_relative_error": relative_error,
    }


def _trial(lab: PilotLab, label: str, rate: int, packets: int) -> dict:
    from twin.lab import stream_plan, summarize_trial

    directory = lab.directory / label
    directory.mkdir()
    run = uuid4()
    run_id = str(run)
    profile = lab.profile
    serialization = profile.name == "serialization"
    multistream = serialization and label in _TARGET_LOAD
    stream_args = ()
    if multistream:
        _, packets = stream_plan(
            profile.payload_bytes, rate, _STREAM_COUNT, _WARMUP_SECONDS, _MEASUREMENT_SECONDS
        )
        stream_args = ("--streams", str(_STREAM_COUNT), "--source-port-base", str(_SOURCE_PORT_BASE))
    common = [
        "--port",
        str(PORT),
        "--run-id",
        run_id,
        "--packets",
        str(packets),
        "--payload-bytes",
        str(profile.payload_bytes),
    ]
    capture_filter = (
        ()
        if serialization
        else (f"udp and src host {SOURCE} and dst host {DESTINATION} and dst port {PORT}",)
    )
    lab.shape()
    interfaces = [("tcpdump", "eth1", "in", "upstream")]
    if serialization:
        interfaces.append(("tcpdump-egress", "eth2", "out", "downstream"))
    captures = {}
    with ExitStack() as stack:
        for name, interface, direction, tag in interfaces:
            pcap = f"/tmp/twin-{run_id}-{tag}.pcap"
            pid = f"/tmp/twin-{run_id}-{tag}.pid"
            process = stack.enter_context(
                lab.background(
                    "router",
                    directory,
                    name,
                    "sh",
                    "-c",
                    'printf "%s\n" "$$" > "$1" && shift && exec "$@"',
                    "capture",
                    pid,
                    "tcpdump",
                    "--immediate-mode",
                    "-nn",
                    "-i",
                    interface,
                    "-Q",
                    direction,
                    "-U",
                    "-s",
                    str(max(128, profile.frame_bytes) if serialization else 128),
                    "-w",
                    pcap,
                    *capture_filter,
                )
            )
            captures[tag] = (name, pcap, pid, process)
        receiver = stack.enter_context(
            lab.background(
                "receiver",
                directory,
                "receiver",
                "python3",
                REMOTE_TOOL,
                "receive",
                "--bind",
                DESTINATION,
                "--timeout",
                "18",
                *common,
                *stream_args,
            )
        )
        for name, interface, _, tag in interfaces:
            _wait_ready(captures[tag][3], directory / f"{name}.log", f"listening on {interface}")
        _wait_ready(receiver, directory / "receiver.log", f"ready {DESTINATION}:{PORT}")
        before = lab.snapshot()
        _save(directory / "before.json", before)
        samples = []
        deadline = time.monotonic() + (15 if multistream else 12)
        sender_timing = (
            (
                *stream_args,
                "--warmup",
                str(_WARMUP_SECONDS),
                "--measurement",
                str(_MEASUREMENT_SECONDS),
            )
            if multistream
            else ()
        )
        with lab.background(
            "sender",
            directory,
            "sender",
            "python3",
            REMOTE_TOOL,
            "send-streams" if multistream else "send",
            "--source",
            SOURCE,
            "--destination",
            DESTINATION,
            "--payload-bps",
            str(rate),
            *common,
            *sender_timing,
        ) as sender:
            while sender.poll() is None and time.monotonic() < deadline:
                samples.append(lab.qdisc_snapshot())
                time.sleep(0.25)
            _save(directory / "qdisc-during.json", samples)
            if sender.wait(timeout=1):
                raise RuntimeError(f"Sender failed. See {directory / 'sender.log'}")
        if serialization:
            time.sleep(_DRAIN_SECONDS)
        if receiver.wait(timeout=20):
            raise RuntimeError(f"Receiver failed. See {directory / 'receiver.log'}")
        after = lab.snapshot()
        _save(directory / "after.json", after)
        for name, _, pid, process in captures.values():
            lab.execute("router", "sh", "-c", 'kill -INT "$(cat "$1")"', "capture", pid)
            if process.wait(timeout=5):
                raise RuntimeError(f"tcpdump failed. See {directory / f'{name}.log'}")

    raw_captures = {}
    for tag, (name, pcap, _, _) in captures.items():
        local = directory / f"{tag}.pcap"
        _docker("cp", f"{lab.node('router')}:{pcap}", str(local))
        capture = summarize_capture(
            local, probe_run=run if serialization else None, account_background=serialization
        )
        if serialization:
            capture["kernel_drops"] = _kernel_drops(directory / f"{name}.log")
        raw_captures[tag] = capture

    sender_report = json.loads((directory / "sender.json").read_text())
    receiver_report = json.loads((directory / "receiver.json").read_text())
    application = summarize_trial(sender_report, receiver_report)
    upstream = raw_captures["upstream"]
    profile_summary = {}
    aggregate_target = rate * _STREAM_COUNT if multistream else rate
    if serialization:
        downstream = raw_captures["downstream"]
        issues, timing = _serialization_checks(
            label,
            aggregate_target,
            profile,
            application,
            upstream,
            downstream,
            sender_report,
            receiver_report,
            samples,
        )
        counter_issues, counters = _counter_checks(before, after, downstream, profile.frame_bytes)
        issues.extend(counter_issues)
        profile_summary = {
            "downstream_capture": downstream,
            "serialization": timing,
            "netem_counters": counters,
        }
        if label == "queue_fill":
            admission_issues, admission = _queue_fill_checks(
                profile,
                upstream,
                downstream,
                before,
                counters,
                samples,
            )
            issues.extend(admission_issues)
            profile_summary["queue_fill_admission"] = admission
        if multistream:
            cohort_issues, cohort = _cohort_checks(
                sender_report,
                receiver_report,
                upstream,
                downstream,
                profile.frame_bytes,
            )
            issues.extend(cohort_issues)
            profile_summary.update(cohort=cohort, per_stream_payload_target_bps=rate)
        for capture in (upstream, downstream):
            background = capture.pop("background")
            capture["non_probe_frames"] = len(background)
            capture["non_probe_bytes"] = sum(size for _, size in background)
            capture.pop("probe_ports")
            capture.pop("probes")
        if label in _TARGET_LOAD:
            target = profile.capacity_bps * _TARGET_LOAD[label]
            profile_summary.update(
                target_ethernet_bps_unrounded=target,
                payload_target_bps_unrounded=target * profile.payload_bytes / profile.frame_bytes,
            )
    else:
        issues = _trial_issues(application, upstream, samples)
    status = "invalid" if issues else "measured"
    summary = {
        "run_id": run_id,
        "status": status,
        "issues": issues,
        "payload_target_bps": aggregate_target,
        "packets_planned": packets,
        "target_ethernet_utilization_estimate": aggregate_target
        * profile.frame_bytes
        / profile.payload_bytes
        / profile.capacity_bps,
        "upstream_capture": upstream,
        "application": application,
        **profile_summary,
    }
    _save(directory / "summary.json", summary)
    return {"case": label, "status": status, "summary": f"{label}/summary.json"}


def run_pilot(
    output: Path,
    preflight_report: dict,
    *,
    profile: PilotProfile = LEGACY,
    trial_order: tuple[str, ...] | None = None,
    include_diagnostics: bool = True,
    run_metadata: dict | None = None,
) -> Path:
    trials = list(profile.trials)
    if profile.name == "serialization":
        load_trials = {label: trial for trial in trials if (label := trial[0]) in _TARGET_LOAD}
        if trial_order is not None:
            if len(trial_order) != len(_TARGET_LOAD) or set(trial_order) != set(_TARGET_LOAD):
                raise ValueError("trial_order must contain low, mid and near exactly once")
            selected_loads = [load_trials[label] for label in trial_order]
        else:
            selected_loads = [trial for trial in trials if trial[0] in _TARGET_LOAD]
        diagnostics = [trial for trial in trials if trial[0] not in _TARGET_LOAD]
        trials = (diagnostics if include_diagnostics else []) + selected_loads
    elif trial_order is not None or not include_diagnostics:
        raise ValueError("Load ordering and diagnostic selection require the serialization profile")

    directory = output.resolve() / f"twin-pilot-{uuid4().hex[:12]}"
    directory.mkdir(parents=True)
    lab = PilotLab(directory, profile)
    _save(lab.topology, _topology(lab.name))
    manifest = {
        "schema_version": 1,
        "lab": lab.name,
        "status": "started",
        "preflight": preflight_report,
        "tool_sha256": hashlib.sha256(LAB_TOOL.read_bytes()).hexdigest(),
        "bottleneck": {
            "role": "router",
            "interface": "eth2",
            "capacity_bps": CAPACITY_BPS,
            "tbf_burst_bytes": TBF_BURST_BYTES,
            "fifo_limit_bytes": FIFO_LIMIT_BYTES,
        },
        "payload_bytes": PAYLOAD_BYTES,
        "time_conversion": (
            "frozen_for_heldout" if profile.name == "serialization" else "pending_calibration"
        ),
        "trials": [],
        "trial_plan": [label for label, _, _ in trials],
    }
    if run_metadata is not None:
        manifest["experiment"] = run_metadata
    if profile.name == "serialization":
        manifest.update(
            profile=profile.name,
            bottleneck={
                "role": "router",
                "interface": "eth2",
                "qdisc": "netem",
                "capacity_bps": profile.capacity_bps,
                "netem_limit_packets": profile.packet_limit,
                "netem_packet_overhead_bytes": 0,
                "packet_charge_assumption": "egress qdisc length includes Ethernet; no extra rate overhead",
                "target_buffer_budget_bytes": profile.buffer_budget_bytes,
                "effective_budget_for_fixture_frames_bytes": profile.packet_limit * profile.frame_bytes,
            },
            payload_bytes=profile.payload_bytes,
            calibration={
                "repeats_per_load": 1,
                "streams_per_load": _STREAM_COUNT,
                "warmup_seconds": _WARMUP_SECONDS,
                "measurement_seconds": _MEASUREMENT_SECONDS,
                "minimum_drain_seconds": _DRAIN_SECONDS,
                "offload_inspection": "required_read_only",
                "valid_calibration_repeats": 3,
                "valid_calibration_labs": [
                    "twin-pilot-beb9a3742e16",
                    "twin-pilot-70214bafe7b7",
                    "twin-pilot-d8638111fe13",
                ],
                "excluded_calibration_labs": ["twin-pilot-5dea47623e38"],
                "queue_fill_validation": "admission_diagnostic_only",
                "waiting_vs_in_service_semantics": "unresolved_without_qdisc_boundary_instrumentation",
            },
            time_conversion={
                "status": "frozen_for_heldout",
                "seconds_per_native_time_unit": 0.1,
                "capacity_bits_per_native_time_unit": profile.capacity_bps // 10,
                "packet_size_bits": profile.frame_bytes * 8,
                "effective_buffer_bits_for_fixture_frames": profile.packet_limit * profile.frame_bytes * 8,
                "buffer_semantics": "30 admitted netem slots; equivalence to simulator waiting/service occupancy remains unresolved",
            },
        )
    path = directory / "manifest.json"
    _save(path, manifest)
    try:
        lab.clab("deploy")
        manifest.update(lab.setup(preflight_report["images"][NODE_IMAGE]))
        for label, rate, packets in trials:
            manifest["trials"].append(_trial(lab, label, rate, packets))
            _save(path, manifest)
        manifest["status"] = (
            "completed" if all(t["status"] == "measured" for t in manifest["trials"]) else "invalid"
        )
    except BaseException as error:
        manifest.update(status="failed", failure=str(error))
        raise
    finally:
        try:
            lab.clab("destroy", "--cleanup")
            manifest["cleanup"] = "completed"
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            manifest.update(status="failed", cleanup=str(error))
        _save(path, manifest)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Check readiness without deploying (default)")
    mode.add_argument("--live", action="store_true", help="Deploy and measure in a disposable local lab")
    parser.add_argument("--output", type=Path, default=Path("runs/m5-pilot"))
    parser.add_argument("--profile", choices=_PROFILES, default="legacy")
    args = parser.parse_args()
    report = preflight()
    print(json.dumps(report), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    _save(args.output / "preflight.json", report)
    if report["status"] != "ready":
        return 2
    if not args.live:
        return 0
    try:
        manifest = run_pilot(args.output, report, profile=_PROFILES[args.profile])
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"Pilot failed. Inspect {args.output}: {error}", file=sys.stderr)
        return 1
    print(manifest)
    return int(json.loads(manifest.read_text())["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
