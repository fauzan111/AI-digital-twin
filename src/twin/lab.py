"""Run and summarize a bounded IPv4 UDP constant-rate measurement in the local lab."""

import argparse
import ipaddress
import json
import math
import os
import socket
import struct
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import ExitStack
from itertools import pairwise
from pathlib import Path

SCHEMA_VERSION = 1
_MAGIC = b"TWN1"
_HEADER = struct.Struct("!4s16sIQ")
_IPV4_UDP_HEADERS = 28
_MAX_PAYLOAD_BYTES = 1472
_MAX_PACKETS = 100_000
_NS_PER_S = 1_000_000_000
_SPIN_NS = 100_000


def clock_identity() -> dict:
    """Identify the Linux boot and monotonic offsets used by this process."""
    boot_id = time_namespace = None
    time_namespace_offsets = None
    if sys.platform == "linux":
        try:
            boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
            time_namespace = os.readlink("/proc/self/ns/time") or None
            offsets = Path("/proc/self/timens_offsets").read_text().splitlines()
            time_namespace_offsets = {
                fields[0]: [int(fields[1]), int(fields[2])]
                for line in offsets
                if len(fields := line.split()) == 3
            }
            if not time_namespace_offsets:
                time_namespace_offsets = None
        except (OSError, ValueError):
            pass
    clock = time.get_clock_info("monotonic")
    return {
        "platform": sys.platform,
        "boot_id": boot_id,
        "time_namespace": time_namespace,
        "time_namespace_offsets": time_namespace_offsets,
        "monotonic_implementation": clock.implementation,
        "resolution_seconds": clock.resolution,
    }


def _validate_common(run_id: str, port: int, packets: int, payload_bytes: int) -> uuid.UUID:
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if type(packets) is not int or not 1 <= packets <= _MAX_PACKETS:
        raise ValueError(f"packets must be between 1 and {_MAX_PACKETS}")
    if type(payload_bytes) is not int or not _HEADER.size <= payload_bytes <= _MAX_PAYLOAD_BYTES:
        raise ValueError(f"payload_bytes must be between {_HEADER.size} and {_MAX_PAYLOAD_BYTES}")
    return uuid.UUID(run_id)


def _wait_until(deadline: int) -> None:
    while (remaining := deadline - time.monotonic_ns()) > 0:
        if remaining > _SPIN_NS:
            time.sleep((remaining - _SPIN_NS) / _NS_PER_S)


def send_trial(
    *,
    destination: str,
    port: int,
    run_id: str,
    packets: int,
    payload_bytes: int,
    payload_bps: int,
    source: str | None = None,
) -> dict:
    """Submit one stamped UDP datagram per live pacing slot and record send boundaries."""
    identity = _validate_common(run_id, port, packets, payload_bytes)
    destination = str(ipaddress.IPv4Address(destination))
    source = str(ipaddress.IPv4Address(source)) if source is not None else None
    if type(payload_bps) is not int or payload_bps < 1:
        raise ValueError("payload_bps must be a positive integer")
    period = (8 * payload_bytes * _NS_PER_S + payload_bps - 1) // payload_bps
    # Keep absolute slots while allowing bounded recovery from normal wake-up
    # jitter. A full-period gap from every late attempt accumulates that jitter.
    minimum_gap = (4 * period + 4) // 5
    config = {
        "destination": destination,
        "source": source,
        "port": port,
        "run_id": str(identity),
        "packets": packets,
        "payload_bytes": payload_bytes,
        "payload_bps": payload_bps,
        "slot_period_ns": period,
        "minimum_attempt_gap_ns": minimum_gap,
        "pacing_policy": "absolute slots; skip expired slots; minimum gap is 80% of a slot",
    }
    payload = bytearray(payload_bytes)
    run_bytes = identity.bytes
    records = []
    missed_slots = []
    failures = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        if source is not None:
            udp.bind((source, 0))
        udp.setblocking(False)
        first_slot = time.monotonic_ns()
        next_attempt = first_slot
        for sequence in range(packets):
            scheduled = first_slot + sequence * period
            _wait_until(max(scheduled, next_attempt))
            sent = time.monotonic_ns()
            if sent >= scheduled + period:
                missed_slots.append(sequence)
                continue
            next_attempt = sent + minimum_gap
            _HEADER.pack_into(payload, 0, _MAGIC, run_bytes, sequence, sent)
            record = {"sequence": sequence, "scheduled_ns": scheduled, "send_ns": sent}
            try:
                submitted = udp.sendto(payload, (destination, port))
                completed = time.monotonic_ns()
                if submitted != payload_bytes:
                    raise OSError(f"UDP send accepted {submitted} of {payload_bytes} bytes")
            except OSError as error:
                failures.append({**record, "error": str(error)})
                continue
            records.append({**record, "send_complete_ns": completed})
    return {
        "schema_version": SCHEMA_VERSION,
        "role": "sender",
        "config": config,
        "clock": clock_identity(),
        "status": "send_error" if failures else "complete",
        "records": records,
        "missed_slots": missed_slots,
        "send_failures": failures,
    }


def stream_plan(
    payload_bytes: int, payload_bps: int, streams: int, warmup: int, measurement: int
) -> tuple[int, int]:
    """Return each stream's nominal period and the total planned slots."""
    if not 1 <= streams <= 32 or min(payload_bps, measurement) < 1 or warmup < 0:
        raise ValueError("Invalid stream count, rate, or measurement window")
    period = (8 * payload_bytes * _NS_PER_S + payload_bps - 1) // payload_bps
    if period < streams:
        raise ValueError("The aggregate slot spacing must be at least one nanosecond")
    packets = ((warmup + measurement) * _NS_PER_S * streams + period - 1) // period
    return period, packets


def _clock_anchor() -> dict:
    before = time.monotonic_ns()
    realtime = time.time_ns()
    after = time.monotonic_ns()
    return {"monotonic_ns": (before + after) // 2, "realtime_ns": realtime, "read_span_ns": after - before}


def send_streams(
    *,
    destination: str,
    source: str,
    port: int,
    run_id: str,
    packets: int,
    payload_bytes: int,
    payload_bps: int,
    streams: int,
    source_port_base: int,
    warmup: int,
    measurement: int,
) -> dict:
    """Send equal CBR streams on a single clock and distinct UDP source ports."""
    run = _validate_common(run_id, port, packets, payload_bytes)
    period, planned = stream_plan(payload_bytes, payload_bps, streams, warmup, measurement)
    if planned != packets:
        raise ValueError(f"Expected {planned} aggregate slots for this window")
    ports = _stream_ports(streams, source_port_base)
    destination = str(ipaddress.IPv4Address(destination))
    source = str(ipaddress.IPv4Address(source))
    minimum_gap = (4 * (period // streams) + 4) // 5
    payload = bytearray(payload_bytes)
    records, missed_slots, failures = [], [], []
    with ExitStack() as stack:
        sockets = []
        for source_port in ports:
            udp = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            udp.bind((source, source_port))
            udp.setblocking(False)
            sockets.append(udp)
        first_anchor = _clock_anchor()
        epoch = time.monotonic_ns()
        measure_from = epoch + warmup * _NS_PER_S
        end = measure_from + measurement * _NS_PER_S
        next_attempt = epoch
        for sequence in range(packets):
            stream = sequence % streams
            scheduled = epoch + sequence * period // streams
            expires = min(end, epoch + (sequence + 1) * period // streams)
            _wait_until(min(max(scheduled, next_attempt), expires))
            sent = time.monotonic_ns()
            if sent >= expires:
                missed_slots.append(sequence)
                continue
            next_attempt = sent + minimum_gap
            _HEADER.pack_into(payload, 0, _MAGIC, run.bytes, sequence, sent)
            record = {
                "sequence": sequence,
                "stream_id": stream + 1,
                "source_port": ports[stream],
                "scheduled_ns": scheduled,
                "send_ns": sent,
            }
            try:
                submitted = sockets[stream].sendto(payload, (destination, port))
                completed = time.monotonic_ns()
                if submitted != payload_bytes:
                    raise OSError(f"UDP send accepted {submitted} of {payload_bytes} bytes")
            except OSError as error:
                failures.append({**record, "error": str(error)})
                continue
            records.append({**record, "send_complete_ns": completed})
        _wait_until(end)
        last_anchor = _clock_anchor()
    return {
        "schema_version": SCHEMA_VERSION,
        "role": "sender",
        "clock": clock_identity(),
        "status": "send_error" if failures else "complete",
        "records": records,
        "missed_slots": missed_slots,
        "send_failures": failures,
        "clock_anchors": [first_anchor, last_anchor],
        "config": {
            "destination": destination,
            "source": source,
            "port": port,
            "run_id": str(run),
            "packets": packets,
            "payload_bytes": payload_bytes,
            "payload_bps": payload_bps * streams,
            "per_stream_payload_bps": payload_bps,
            "slot_period_ns": period,
            "minimum_attempt_gap_ns": minimum_gap,
            "pacing_policy": "staggered absolute slots; skip expired slots; minimum gap is 80% of an aggregate slot",
            "streams": [
                {"id": i + 1, "source_port": p, "phase_ns": i * period // streams}
                for i, p in enumerate(ports)
            ],
            "window": {"epoch_ns": epoch, "measurement_start_ns": measure_from, "measurement_end_ns": end},
        },
    }


def _stream_ports(streams: int, source_port_base: int) -> range:
    if not 1 <= streams <= 32 or not 1 <= source_port_base <= 65536 - streams:
        raise ValueError("The stream count and source ports must identify distinct valid ports")
    return range(source_port_base, source_port_base + streams)


def receive_trial(
    *,
    bind: str,
    port: int,
    run_id: str,
    packets: int,
    payload_bytes: int,
    timeout: float,
    on_ready: Callable[[str, int], None] | None = None,
    streams: int | None = None,
    source_port_base: int | None = None,
) -> dict:
    """Capture the first arrival for each expected sequence until complete or timeout."""
    identity = _validate_common(run_id, port, packets, payload_bytes)
    bind = str(ipaddress.IPv4Address(bind))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if (streams is None) != (source_port_base is None):
        raise ValueError("Specify both streams and source_port_base")
    ports = _stream_ports(streams, source_port_base) if streams is not None else None
    config = {
        "bind": bind,
        "port": port,
        "run_id": str(identity),
        "packets": packets,
        "payload_bytes": payload_bytes,
        "timeout": timeout,
    }
    if ports is not None:
        config["streams"] = [{"id": i + 1, "source_port": p} for i, p in enumerate(ports)]
    run_bytes = identity.bytes
    records = []
    received = set()
    ignored: Counter[str] = Counter()
    receive_error = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.bind((bind, port))
        if on_ready:
            on_ready(bind, port)
        deadline = time.monotonic_ns() + math.ceil(timeout * _NS_PER_S)
        while len(received) < packets:
            remaining = deadline - time.monotonic_ns()
            if remaining <= 0:
                break
            udp.settimeout(remaining / _NS_PER_S)
            try:
                payload, source = udp.recvfrom(payload_bytes + 1)
                arrived = time.monotonic_ns()
            except TimeoutError:
                break
            except OSError as error:
                receive_error = str(error)
                break
            if arrived >= deadline:
                ignored["late_arrival"] += 1
                break
            if len(payload) != payload_bytes:
                ignored["unexpected_size"] += 1
                continue
            magic, token, sequence, sent = _HEADER.unpack_from(payload)
            if magic != _MAGIC or token != run_bytes:
                ignored["other_run_or_protocol"] += 1
                continue
            if sequence >= packets:
                ignored["unexpected_sequence"] += 1
                continue
            stream = sequence % len(ports) if ports is not None else None
            if stream is not None and source[1] != ports[stream]:
                ignored["unexpected_stream_port"] += 1
                continue
            if sequence in received:
                ignored["duplicate_sequence"] += 1
                continue
            received.add(sequence)
            records.append(
                {
                    "sequence": sequence,
                    "send_ns": sent,
                    "receive_ns": arrived,
                    "source_address": source[0],
                    "source_port": source[1],
                    **({"stream_id": stream + 1} if stream is not None else {}),
                }
            )
    status = (
        "receive_error"
        if receive_error is not None
        else "complete"
        if len(received) == packets
        else "timeout"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "role": "receiver",
        "config": config,
        "clock": clock_identity(),
        "status": status,
        "records": records,
        "ignored_datagrams": dict(ignored),
        "receive_error": receive_error,
    }


def _stats(values: Iterable[int | float]) -> dict:
    ordered = sorted(values)
    count = len(ordered)
    return {
        "count": count,
        "min": ordered[0] if count else None,
        "mean": sum(ordered) / count if count else None,
        **{f"p{p}": ordered[math.ceil(count * p / 100) - 1] if count else None for p in (50, 95, 99)},
        "max": ordered[-1] if count else None,
    }


def _spacing_and_rate(timestamps: Iterable[int], payload_bytes: int) -> dict:
    events = sorted(timestamps)
    span = events[-1] - events[0] if len(events) >= 2 else 0
    intervals_per_second = (len(events) - 1) * _NS_PER_S / span if span > 0 else None
    return {
        "spacing_ns": _stats(after - before for before, after in pairwise(events)),
        "span_ns": span or None,
        "udp_payload_bps": 8 * payload_bytes * intervals_per_second
        if intervals_per_second is not None
        else None,
        "estimated_ipv4_bps": (
            8 * (payload_bytes + _IPV4_UDP_HEADERS) * intervals_per_second
            if intervals_per_second is not None
            else None
        ),
    }


def _same_linux_clock(sender: dict, receiver: dict) -> bool:
    return (
        sender.get("platform") == receiver.get("platform") == "linux"
        and all(
            sender.get(key) is not None and sender.get(key) == receiver.get(key)
            for key in ("boot_id", "time_namespace_offsets", "monotonic_implementation")
        )
        and bool(sender.get("boot_id"))
        and bool(sender.get("time_namespace_offsets"))
    )


def _by_sequence(report: dict) -> dict:
    records = report["records"]
    indexed = {record["sequence"]: record for record in records}
    if len(indexed) != len(records) or any(
        type(sequence) is not int or not 0 <= sequence < report["config"]["packets"] for sequence in indexed
    ):
        raise ValueError(f"Invalid sequence records in the {report['role']} report")
    return indexed


def summarize_trial(sender: dict, receiver: dict) -> dict:
    """Reconcile application send/receive records for one run without assuming clock sync."""
    for expected_role, report in (("sender", sender), ("receiver", receiver)):
        if report.get("schema_version") != SCHEMA_VERSION or report.get("role") != expected_role:
            raise ValueError(f"Unsupported or mismatched {expected_role} report")
    send_config, receive_config = sender["config"], receiver["config"]
    if any(send_config[key] != receive_config[key] for key in ("run_id", "packets", "payload_bytes", "port")):
        raise ValueError("Sender and receiver reports describe different trials")
    if [
        {"id": item["id"], "source_port": item["source_port"]} for item in send_config.get("streams", ())
    ] != receive_config.get("streams", []):
        raise ValueError("Sender and receiver reports describe different stream assignments")
    sent, received = _by_sequence(sender), _by_sequence(receiver)
    matched = {
        sequence: record
        for sequence, record in received.items()
        if sequence in sent
        and record["send_ns"] == sent[sequence]["send_ns"]
        and (
            not send_config.get("streams")
            or all(record.get(key) == sent[sequence].get(key) for key in ("stream_id", "source_port"))
        )
    }
    payload_bytes = send_config["payload_bytes"]
    timing_allowed = _same_linux_clock(sender["clock"], receiver["clock"])
    delays = (
        [record["receive_ns"] - record["send_ns"] for record in matched.values()] if timing_allowed else []
    )
    negative_delays = sum(delay < 0 for delay in delays)
    one_way = _stats(delays) if timing_allowed and not negative_delays else None
    clock_status = "verified_linux_boot_and_time_namespace" if timing_allowed else "unverified"
    if negative_delays:
        clock_status = "invalid_event_order"
    missing = len(sent) - len(matched)
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": send_config["run_id"],
        "sender_status": sender["status"],
        "receiver_status": receiver["status"],
        "clock_compatibility": clock_status,
        "timing_boundaries": "sender monotonic timestamp before UDP submit, receiver after UDP read",
        "rate_definition": (
            "Unique application events, bytes for one packet per inter-event interval, divided by first-to-last span. "
            "IPv4 estimate includes 28 header bytes and excludes IP options and link-layer overhead."
        ),
        "percentile_method": "nearest rank",
        "traffic": {
            "planned_packets": send_config["packets"],
            "payload_bytes": payload_bytes,
            "requested_udp_payload_bps": send_config["payload_bps"],
            "sent_packets": len(sent),
            "received_packets": len(received),
            "matched_packets": len(matched),
            "missed_slots": len(sender["missed_slots"]),
            "send_failed_packets": len(sender["send_failures"]),
            "sent_not_received": missing,
            "send_to_receive_loss_fraction": missing / len(sent) if sent else None,
            "unmatched_receive_packets": len(received) - len(matched),
            "duplicate_receive_packets": receiver["ignored_datagrams"].get("duplicate_sequence", 0),
            "negative_delay_records": negative_delays,
        },
        "sender": {
            **_spacing_and_rate((record["send_ns"] for record in sent.values()), payload_bytes),
            "pacing_lateness_ns": _stats(
                record["send_ns"] - record["scheduled_ns"] for record in sent.values()
            ),
        },
        "receiver": _spacing_and_rate((record["receive_ns"] for record in matched.values()), payload_bytes),
        "one_way_delay_ns": one_way,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    send = commands.add_parser("send")
    multi = commands.add_parser("send-streams")
    receive = commands.add_parser("receive")
    for endpoint in (send, multi, receive):
        endpoint.add_argument("--port", type=int, required=True)
        endpoint.add_argument("--run-id", required=True)
        endpoint.add_argument("--packets", type=int, required=True)
        endpoint.add_argument("--payload-bytes", type=int, required=True)
    for sender in (send, multi):
        sender.add_argument("--destination", required=True)
        sender.add_argument("--source", required=sender is multi)
        sender.add_argument("--payload-bps", type=int, required=True)
    for endpoint in (multi, receive):
        endpoint.add_argument("--streams", type=int, required=endpoint is multi)
        endpoint.add_argument("--source-port-base", type=int, required=endpoint is multi)
    multi.add_argument("--warmup", type=int, required=True)
    multi.add_argument("--measurement", type=int, required=True)
    receive.add_argument("--bind", default="0.0.0.0")
    receive.add_argument("--timeout", type=float, required=True)
    commands.add_parser("clock")
    summary = commands.add_parser("summarize")
    summary.add_argument("sender", type=Path)
    summary.add_argument("receiver", type=Path)
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "send":
            result = send_trial(**args)
        elif command == "send-streams":
            result = send_streams(**args)
        elif command == "receive":
            result = receive_trial(
                **args, on_ready=lambda ip, port: print(f"ready {ip}:{port}", file=sys.stderr, flush=True)
            )
        elif command == "clock":
            result = clock_identity()
        else:
            result = summarize_trial(
                json.loads(args["sender"].read_text()), json.loads(args["receiver"].read_text())
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
